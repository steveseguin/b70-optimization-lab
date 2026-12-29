// Standalone Windows Xe-LPG test. Compile with the Xe-LPG worker's flags and
// -fsycl-device-code-split=per_kernel, then check_xe_lpg_images.py --qwen4-expert.
// Pass the UD-Q4_K_XL first GGUF shard. The default tests one trunk layer per
// quantization pair. Use --all or --layer N to select others. No generation,
// shared expert or residual is included in this routed-expert operator check.
#include "../src/models/xe_lpg_qwen4_expert.hpp"
#include "gguf.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

namespace {
using namespace b70;
namespace lpg = b70::xe_lpg_qwen4;

constexpr int E = lpg::embedding, F = lpg::expert_width, N = lpg::expert_count, K = lpg::active_experts;
constexpr int rows = 5;  // odd batch, includes a zero row to force a 256-way router tie
constexpr int guard = 16;
constexpr float sentinel = -1234567.f;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
struct Buffer {
    sycl::queue& q;
    T* data;
    Buffer(sycl::queue& q, size_t count) : q(q), data(sycl::malloc_device<T>(count, q)) {
        if (!data) throw std::bad_alloc();
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(data, q); }
    void upload(const T* src, size_t n) { q.memcpy(data, src, n * sizeof(T)).wait_and_throw(); }
    std::vector<T> read(size_t n) const {
        std::vector<T> values(n);
        q.memcpy(values.data(), data, n * sizeof(T)).wait_and_throw();
        return values;
    }
};

struct Layer {
    const TensorInfo& router;
    const TensorInfo& gate;
    const TensorInfo& up;
    const TensorInfo& down;
    Layer(const GGUFFile& gg, const std::string& p)
        : router(gg.require(p + "ffn_gate_inp.weight")), gate(gg.require(p + "ffn_gate_exps.weight")),
          up(gg.require(p + "ffn_up_exps.weight")), down(gg.require(p + "ffn_down_exps.weight")) {
        require(router.type == GGML_F32 && gate.type == up.type && lpg::supports(gate.type, down.type),
                "Unexpected router or expert quantization in " + p);
        auto check = [](const TensorInfo& t, int cols, int count, int experts) {
            require(t.host_ptr && t.n_dims == (experts == 1 ? 2u : 3u) &&
                    t.ne[0] == uint64_t(cols) && t.ne[1] == uint64_t(count) && t.ne[2] == uint64_t(experts) &&
                    t.nbytes == ggml_row_bytes(t.type, cols) * count * experts,
                    "Wrong shape or byte count for " + t.name);
        };
        check(router, E, N, 1);
        check(gate, E, F, N);
        check(up, E, F, N);
        check(down, F, E, N);
    }
};

// Independent scalar dots on CPU dequantized raw rows. Accumulate in double so
// CPU reduction error is small compared to SIMD16 subgroup rounding.
float dot(const TensorInfo& t, int row, const float* x) {
    std::array<float, E> w;
    const int cols = static_cast<int>(t.ne[0]);
    dequant_row(t.type, t.host_ptr + size_t(row) * ggml_row_bytes(t.type, cols), w.data(), cols);
    double sum = 0;
    for (int i = 0; i < cols; ++i) sum += double(w[i]) * x[i];
    return static_cast<float>(sum);
}

struct Result {
    std::vector<float> logits, wts, act, out;
    std::vector<int32_t> ids;
    Result() : logits(rows*N), wts(rows*K), act(rows*K*F), out(rows*E), ids(rows*K) {}
};

Result reference(const Layer& w, const std::vector<float>& x) {
    Result r;
    for (int m = 0; m < rows; ++m) {
        const float* in = x.data() + m * E;
        for (int i = 0; i < N; ++i) r.logits[m*N+i] = dot(w.router, i, in);
        moe_route_cpu_ref(r.logits.data()+m*N, N, K, false, true, nullptr, r.ids.data()+m*K, r.wts.data()+m*K);
        for (int j = m*K; j < (m+1)*K; ++j) {
            const int id = r.ids[j];
            float* act = r.act.data() + j * F;
            for (int i = 0; i < F; ++i) {
                const float g = dot(w.gate, id*F+i, in);
                const float u = dot(w.up, id*F+i, in);
                act[i] = (g / (1.f + std::exp(-g))) * u;
            }
            for (int i = 0; i < E; ++i)
                r.out[m*E+i] += r.wts[j] * dot(w.down, id*E+i, act);
        }
    }
    return r;
}

struct Device {
    sycl::queue& q;
    Buffer<uint8_t> router, gate, up, down;
    Buffer<float> x, logits, wts, act, out;
    Buffer<int32_t> ids;

    Device(sycl::queue& q, const Layer& w, const std::vector<float>& inputs)
        : q(q), router(q,w.router.nbytes), gate(q,w.gate.nbytes), up(q,w.up.nbytes), down(q,w.down.nbytes),
          x(q,rows*E), logits(q,rows*N), wts(q,rows*K), act(q,rows*K*F+guard), out(q,rows*E+guard), ids(q,rows*K) {
        router.upload(w.router.host_ptr, w.router.nbytes);
        gate.upload(w.gate.host_ptr, w.gate.nbytes);
        up.upload(w.up.host_ptr, w.up.nbytes);
        down.upload(w.down.host_ptr, w.down.nbytes);
        x.upload(inputs.data(), inputs.size());
    }

    Result run(const Layer& w, int batch, const uint8_t* fused = nullptr) {
        std::vector<float> fill(rows*K*F+guard, sentinel);
        act.upload(fill.data(), rows*K*F+guard);
        out.upload(fill.data(), rows*E+guard);
        for (int off = 0; off < rows; off += batch) {
            const int m = std::min(rows - off, batch);
            launch_gemm_typed<GGML_F32, 8>(q, router.data, x.data+off*E, logits.data+off*N, N, E, m);
            launch_moe_route(q, logits.data+off*N, m, N, K, false, true, nullptr, ids.data+off*K, wts.data+off*K);
            lpg::launch_ffn(q, w.gate.type, w.down.type, fused ? fused : gate.data, fused ? nullptr : up.data,
                            down.data, x.data+off*E, ids.data+off*K, wts.data+off*K, act.data+off*K*F,
                            out.data+off*E, m, K, F, E);
        }
        Result r;
        r.logits = logits.read(rows*N);
        r.ids = ids.read(rows*K);
        r.wts = wts.read(rows*K);
        r.act = act.read(rows*K*F+guard);
        r.out = out.read(rows*E+guard);
        for (auto* v : {&r.act, &r.out}) {
            for (auto i = v->end()-guard; i != v->end(); ++i) require(*i == sentinel, "Output guard overwritten");
            v->resize(v->size()-guard);
        }
        return r;
    }
};

void exact(const Result& a, const Result& b, const std::string& label) {
    require(a.ids == b.ids, label + " route IDs");
    auto check = [&](const auto& x, const auto& y, const char* name) {
        require(x.size() == y.size() && !std::memcmp(x.data(), y.data(), x.size()*sizeof(float)), label + name);
    };
    check(a.logits, b.logits, " logits");
    check(a.wts, b.wts, " weights");
    check(a.act, b.act, " SwiGLU");
    check(a.out, b.out, " output");
}

// FP64 scalar dots and SIMD16 use different summation trees. Test numeric
// agreement against the CPU and bitwise invariance between GPU dispatches.
float compare(const std::vector<float>& ref, const std::vector<float>& got, const char* label, float atol) {
    require(ref.size() == got.size(), "Comparison shape mismatch");
    float worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float diff = std::abs(ref[i] - got[i]);
        if (!std::isfinite(diff) || diff > atol + 2e-5f * std::abs(ref[i])) {
            std::fprintf(stderr, "%s[%zu] cpu=%.10g gpu=%.10g\n", label, i, ref[i], got[i]);
            throw std::runtime_error("CPU reference mismatch");
        }
        worst = std::max(worst, diff);
    }
    return worst;
}

void check_layer(sycl::queue& q, const Layer& w, int layer, const std::vector<float>& x) {
    const size_t bank = w.gate.nbytes;
    const size_t model_bytes = w.router.nbytes + w.down.nbytes + 2*bank;
    std::printf("layer=%d gate_up=%u down=%u weights=%zu\n", layer, w.gate.type, w.down.type, model_bytes);
    Device d(q, w, x);
    const Result ref = reference(w, x);
    const Result got = d.run(w, rows);
    for (int i = 0; i < rows*K; ++i) {
        if (ref.ids[i] != got.ids[i]) {
            std::fprintf(stderr, "route[%d] cpu=%d gpu=%d\n", i, ref.ids[i], got.ids[i]);
            throw std::runtime_error("Expert ID mismatch");
        }
    }
    std::printf("ids=");
    for (int id : got.ids) std::printf(" %d", id);
    std::printf("\nmax_abs logits=%.9g weights=%.9g act=%.9g output=%.9g\n",
                compare(ref.logits, got.logits, "logits", 3e-6f),
                compare(ref.wts, got.wts, "weights", 5e-7f),
                compare(ref.act, got.act, "SwiGLU", 5e-6f),
                compare(ref.out, got.out, "output", 5e-6f));
    exact(got, d.run(w, 1), "Single-row vs batch");
    // Exercise W_up=nullptr on a real interleaved expert bank. Build the
    // batched copy on host to avoid a separate device repacking kernel.
    std::vector<uint8_t> fused(2*bank);
    const size_t stride = bank / N;
    for (int i = 0; i < N; ++i) {
        std::memcpy(fused.data()+2*i*stride, w.gate.host_ptr+i*stride, stride);
        std::memcpy(fused.data()+(2*i+1)*stride, w.up.host_ptr+i*stride, stride);
    }
    Buffer<uint8_t> packed(q, fused.size());
    packed.upload(fused.data(), fused.size());
    exact(got, d.run(w, 3, packed.data), "Fused vs separate");
    std::printf("PASS layer=%d routes=%d act=%d output=%d bitwise=serial,fused3+2\n",
                layer, rows*K, rows*K*F, rows*E);
}

// Four RMS-normalized token rows give deterministic nonzero input from this
// GGUF. These operator probes are not hidden states from a full forward pass.
std::vector<float> probe_inputs(const GGUFFile& gg) {
    const auto& emb = gg.require("token_embd.weight");
    constexpr int tokens[rows-1] = {17, 101, 2001, 42001};
    const size_t stride = ggml_row_bytes(emb.type, E);
    require(emb.n_dims == 2 && emb.ne[0] == E && emb.ne[1] > tokens[rows-2] &&
            emb.nbytes == stride*emb.ne[1] && emb.host_ptr, "Unexpected embedding tensor");
    std::vector<float> x(rows*E);
    for (int i = 0; i < rows-1; ++i) {
        float* row = x.data() + i*E;
        dequant_row(emb.type, emb.host_ptr+tokens[i]*stride, row, E);
        double sum = 0;
        for (int j = 0; j < E; ++j) sum += double(row[j])*row[j];
        require(std::isfinite(sum) && sum > 0, "Nonfinite or empty embedding");
        const float scale = static_cast<float>(1.0/std::sqrt(sum/E + 1e-6));
        for (int j = 0; j < E; ++j) row[j] *= scale;
    }
    return x;
}
} // namespace

int main(int argc, char** argv) try {
    using namespace b70;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    constexpr const char* usage = "test_xe_lpg_qwen4_expert first-shard.gguf [--all | --layer 0..39]";
    bool all = argc == 3 && !std::strcmp(argv[2], "--all");
    int requested = -1;
    if (argc == 4 && !std::strcmp(argv[2], "--layer")) {
        const char* end = argv[3] + std::strlen(argv[3]);
        const auto r = std::from_chars(argv[3], end, requested);
        require(r.ec == std::errc{} && r.ptr == end && requested >= 0 && requested < 40, usage);
    } else require(argc == 2 || all, usage);

    GGUFFile gg(argv[1], GGUFFile::SingleFileOnly{});
    require(gg.meta_s.at("general.architecture") == "qwen4exp" &&
            gg.meta_i.at("qwen4exp.expert_used_count") == K &&
            gg.meta_i.at("qwen4exp.block_count") == 41 && gg.meta_i.at("qwen4exp.nextn_predict_layers") == 1,
            "Expected Qwen4-35B-A3B with 40 trunk layers and 8 active experts");
    const auto x = probe_inputs(gg);
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list errors) {
        for (const auto& error : errors) std::rethrow_exception(error);
    }, sycl::property::queue::in_order{});
    std::printf("device=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::set<std::pair<uint32_t, uint32_t>> seen;
    int checked = 0;
    for (int layer = 0; layer < 40; ++layer) {
        if (requested >= 0 && layer != requested) continue;
        const Layer w(gg, "blk." + std::to_string(layer) + ".");
        if (!seen.emplace(w.gate.type, w.down.type).second && !all) continue;
        check_layer(q, w, layer, x);
        ++checked;
    }
    require(checked > 0 && (!all || checked == 40), "Missing layer coverage");
    std::printf("PASS Xe-LPG Qwen4 routed experts layers=%d pairs=%zu\n", checked, seen.size());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
