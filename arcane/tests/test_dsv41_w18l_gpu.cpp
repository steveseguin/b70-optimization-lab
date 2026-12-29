// Wave-18L Track A. Standalone SYCL AOT test, ONEAPI_DEVICE_SELECTOR=level_zero:5.
// One device context, six in-order queues. No checkpoint or EP transport required.
#include "../src/models/deepseek41_graph.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using namespace b70;
namespace graph = dsv41_graph_detail;
namespace attn = dsv41_attn;
namespace dense = dense_kquant_iq4xs_dpas;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    Buffer(sycl::queue& queue, size_t n) : q(queue), p(n ? sycl::malloc_device<T>(n, q) : nullptr) {
        if (n && !p) throw std::bad_alloc();
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (p) {
            q.wait();
            sycl::free(p, q);
        }
    }
};

// Independent GGUF CPU reference over every output channel, before any layout conversion.
double cosine_raw(uint32_t type, const uint8_t* raw, int K, int N, const float* x, const float* y) {
    std::vector<float> row(K);
    const size_t stride = ggml_row_bytes(type, K);
    double xx = 0, xy = 0, yy = 0;
    for (int i = 0; i < N; ++i) {
        dequant_row(type, raw + size_t(i) * stride, row.data(), K);
        double ref = 0;
        for (int j = 0; j < K; ++j) ref += double(row[j]) * x[j];
        xx += ref * ref;
        xy += ref * y[i];
        yy += double(y[i]) * y[i];
    }
    return xy / std::sqrt(xx * yy);
}

void test_shape(sycl::queue& q, uint32_t type, int K, int N, int groups = 1) {
    constexpr int M = 128;
    const bool q8 = type == GGML_Q8_0;
    const size_t unit = size_t(N) * ggml_row_bytes(type, K);
    std::vector<uint8_t> raw(unit * groups), back(raw.size());
    std::vector<float> x(size_t(M) * K), serial(size_t(M) * N), batch(serial.size());
    uint32_t seed = 0x41b70u + K + N;
    auto next = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    for (auto& byte : raw) byte = uint8_t(next());
    // Keep signed quant values and Q6_K subscales random, with finite varying FP16 block scales.
    for (size_t i = q8 ? 0 : 208; i < raw.size(); i += q8 ? 34 : 210) {
        const uint16_t scale = uint16_t((q8 ? 0x1800 : 0x0800) + next() % 2048);
        std::memcpy(raw.data() + i, &scale, sizeof(scale));
    }
    for (float& v : x) v = float(int(next() % 20001) - 10000) / 10000.0f;

    Buffer<uint8_t> weights(q, raw.size()), tmp(q, q8 ? unit : 0);
    Buffer<float> input(q, x.size()), output(q, batch.size());
    q.memcpy(weights.p, raw.data(), raw.size());
    q.memcpy(input.p, x.data(), x.size() * sizeof(float));
    VerifyScope verify(true);
    double worst = 1.0;
    for (int g = 0; g < groups; ++g) {
        auto* w = weights.p + size_t(g) * unit;
        if (q8) {
            launch_repack_q8_0_to_planar(q, w, tmp.p, N, K);
            q.memcpy(w, tmp.p, unit);
        } else {
            check(dense::repack_dense_to_xmx_gpu_inplace(q, type, w, N, K), "Q6_K repack");
        }
        auto run = [&](int width, std::vector<float>& result) {
            // Repeat the last full M=5 launch on rows 123..127 to cover the remainder.
            q.memset(output.p, 0xff, result.size() * sizeof(float));
            for (int off = 0; off < M; off += width) {
                const size_t first = size_t(std::min(off, M - width));
                auto* in = input.p + first * K;
                auto* out = output.p + first * N;
                const bool ok = q8
                    ? q8p_dpas::launch_q8p_dpas_m8(q, GGML_Q8_0_P, w, in, out, N, K, width, nullptr, false, N, ::b70::prof_emit)
                    : dense::launch_dense_dpas_m8(q, type, w, in, out, N, K, width, nullptr, false, nullptr, N,
                                                  ::b70::kernel_plan::dense_dpas_plan(width), ::b70::prof_emit);
                check(ok, "DPAS launch declined");
            }
            q.memcpy(result.data(), output.p, result.size() * sizeof(float)).wait_and_throw();
            for (float v : result) check(std::isfinite(v), "non-finite or unwritten output");
        };
        run(1, serial);
        for (int width : {5, M}) {
            run(width, batch);
            check(std::memcmp(batch.data(), serial.data(), batch.size() * sizeof(float)) == 0, "M-invariance");
        }
        const double cosine = cosine_raw(type, raw.data() + size_t(g) * unit, K, N, x.data(), serial.data());
        check(cosine > 0.99999, "DPAS vs GGUF cosine");
        worst = std::min(worst, cosine);
        if (q8) {
            graph::launch_unrepack_planar_to_q8_0(q, w, tmp.p, N, K);
            q.memcpy(w, tmp.p, unit);
        } else {
            check(dense::unrepack_dense_from_xmx_gpu_inplace(q, type, w, N, K), "Q6_K unpack");
        }
    }
    q.memcpy(back.data(), weights.p, back.size()).wait_and_throw();
    check(std::memcmp(raw.data(), back.data(), raw.size()) == 0, "weight round-trip");
    std::printf("%s %dx[%d -> %d] round-trip %zu B, M=1/5/128 0-ULP, min cosine %.9f\n",
                q8 ? "Q8_0" : "Q6_K", groups, K, N, raw.size(), worst);
}

struct CopyFailure {};

struct Mock {
    static constexpr int rows = 4096;
    static constexpr int ranks = graph::kRanks;
    static constexpr size_t row_bytes = attn::kCompRowHalfs * sizeof(sycl::half);
    static constexpr size_t pending_bytes = attn::kHeadDim * sizeof(float);
    std::vector<sycl::queue> queues;
    std::array<attn::RawWindowCache, ranks> windows{};
    std::array<attn::RawWindowCache, 3> rings{};
    // Rank 0 has a paired source, rank 3 owns source 20, ranks 4 and 5 hold its mirrors.
    std::array<attn::CompressedSourceCache, ranks> sources{};
    hc_glue::GraphHostCache hc;
    bool attached, fast = false, state_valid = true;
    int cur_pos = 0, fail_rank = -1, resets = 0;
    size_t cleared = 0, copied = 0;

    Mock(sycl::queue& q, bool draft) : attached(draft) {
        for (int i = 0; i < ranks; ++i) {
            queues.emplace_back(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
            check(queues.back().is_in_order(), "unordered rank queue");
        }
        hc.cache.configure(true, size_t{64} << 20, 1);
    }
    void init() {
        for (int r = 0; r < ranks; ++r) {
            windows[r].init(queues[r]);
            if (r == 0 || r >= 3) {
                const int ratio = r == 0 ? 2 : 1;
                sources[r].init(queues[r], ratio, ratio * rows);
                check(sources[r].max_rows == rows, "source capacity");
            }
        }
        if (attached) for (auto& ring : rings) ring.init(queues[5]);
        wait();
    }
    ~Mock() {
        for (auto& ring : rings) ring.free(queues[5]);
        for (int r = 0; r < ranks; ++r) {
            windows[r].free(queues[r]);
            sources[r].free(queues[r]);
        }
    }
    void wait() { for (auto& q : queues) q.wait_and_throw(); }
    int hc_wide_slots() const { return 1; }
    int hc_max_ctx() const { return rows; }
    int hc_ranks() const { return ranks; }
    int current_pos() const { return cur_pos; }
    bool sampling_active() const { return false; }
    bool json_active() const { return false; }
    void set_prefill_future_tokens(int) {}
    int32_t forward_chunk(const int32_t*, int, bool) { throw std::runtime_error("unexpected cache miss"); }
    HostCacheKey hc_key() const {
        HostCacheKey k{};
        k.has_df2 = attached;
        return k;
    }
    sycl::queue& hc_queue(int r) { return queues[r]; }

    // pos < 0 enumerates all allocated bytes, including dead rows and both pending buffers.
    template <class Fn>
    size_t hc_visit(int r, int pos, Fn&& fn) {
        size_t off = 0;
        auto emit = [&](void* p, size_t bytes) {
            if (bytes) fn(p, off, bytes, false);
            off += bytes;
        };
        emit(windows[r].ring_f16, windows[r].vram_bytes);
        const auto& src = sources[r];
        if (src.rows_f16) {
            emit(src.rows_f16, size_t(pos < 0 ? rows : pos / src.ratio) * row_bytes);
            if (src.ratio == 2 && (pos < 0 || pos % 2)) {
                emit(src.pending_kv, pending_bytes);
                emit(src.pending_gate, pending_bytes);
            }
        }
        if (attached && r == 5) for (auto& ring : rings) emit(ring.ring_f16, ring.vram_bytes);
        return off;
    }
    void hc_copy(int r, bool to_dev, void* dev, uint8_t* host, size_t bytes, bool vmm) {
        if (to_dev) check(!state_valid, "valid during partial restore");
        const bool inject = to_dev && r == fail_rank;
        hc_glue::copy_slice(queues[r], to_dev, dev, host, inject ? bytes / 2 : bytes, vmm, nullptr, 0);
        if (inject) throw CopyFailure{};
        if (to_dev) copied += bytes;
    }
    void reset() {
        ++resets;
        state_valid = false;
        hc.invalidate();
        wait();
        for (int r = 0; r < ranks; ++r) {
            windows[r].reset(queues[r]);
            if (sources[r].rows_f16) sources[r].reset(queues[r]);
        }
        if (attached) for (auto& ring : rings) ring.reset(queues[5]);
        wait();
        cur_pos = 0;
        state_valid = true;
        hc.on_reset();
    }
    void reset_for_restore(int pos) {
        copied = cleared = 0;
        if (!fast) {
            reset();
            state_valid = false;
            return;
        }
        state_valid = false;
        hc.invalidate();
        wait();
        for (int r = 0; r < ranks; ++r) {
            auto& src = sources[r];
            if (src.rows_f16) cleared += graph::clear_restore_tail(queues[r], src, pos, src.ratio);
        }
        wait();
        cur_pos = 0;
    }
    void hc_before_restore(int pos) { reset_for_restore(pos); }
    void hc_after_restore(int pos) {
        check(!state_valid, "early restore commit");
        cur_pos = pos;
        state_valid = true;
        hc.on_reset();
    }

    void fill(uint8_t pattern) {
        for (int r = 0; r < ranks; ++r) {
            hc_visit(r, -1, [&](void* p, size_t, size_t n, bool) {
                queues[r].memset(p, pattern++, n);
            });
        }
        wait();
    }
    std::vector<uint8_t> read_all() {
        std::vector<uint8_t> out;
        for (int r = 0; r < ranks; ++r) {
            hc_visit(r, -1, [&](void* p, size_t, size_t n, bool) {
                const size_t off = out.size();
                out.resize(off + n);
                queues[r].memcpy(out.data() + off, p, n).wait_and_throw();
            });
        }
        return out;
    }
};

void test_restore(sycl::queue& q, bool attached) {
    Mock g(q, attached);
    g.init();
    for (int pos : {2049, 1, 127, 128, 129, 2047, 2048, 4096}) {
        std::vector<int32_t> tokens(pos, pos);
        g.fill(0x21);
        g.cur_pos = pos;
        g.hc.hist = tokens;
        check(hc_glue::save_snapshot(g, 42), "save failed");
        auto restore = [&](bool fast, int fail_rank = -1) {
            g.fast = fast;
            g.fail_rank = fail_rank;
            g.cur_pos = 0;
            g.fill(fast ? 0xa5 : 0xc1);
            const int pred = hc_glue::prefill(g, tokens.data(), tokens.size(), 256, 256);
            check(pred == 42 && g.cur_pos == pos && g.state_valid && g.hc.hist == tokens &&
                  g.hc.last.restored == tokens.size() && !g.hc.last.evaluated, "restore commit");
        };
        restore(false);
        const auto reference = g.read_all();
        restore(true);
        const auto got = g.read_all();
        check(g.cleared + g.copied == got.size(), "reset and copy must partition all bytes");
        check(got.size() == reference.size() && !std::memcmp(got.data(), reference.data(), got.size()),
              "selective reset mismatch");
        for (int rank : {0, 5}) {
            const int before = g.resets;
            try {
                restore(true, rank);
                throw std::runtime_error("missing copy exception");
            } catch (const CopyFailure&) {
                check(g.resets == before + 1 && g.cur_pos == 0 && g.state_valid && g.hc.hist_ok && g.hc.hist.empty(),
                      "fallback reset state");
                const auto empty = g.read_all();
                check(std::all_of(empty.begin(), empty.end(), [](uint8_t b) { return b == 0; }),
                      "fallback reset left poisoned bytes");
            }
        }
        std::printf("restore dspark=%d pos=%d matched %zu B, rank 0/5 partial copy recovery PASS\n",
                    int(attached), pos, got.size());
    }
    bool rejected = false;
    try {
        graph::clear_restore_tail(g.queues[5], g.sources[5], Mock::rows + 1, 1);
    } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "oversize mirror prefix accepted");
}
} // namespace

int main() try {
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    check(selector && !std::strcmp(selector, "level_zero:5"), "set ONEAPI_DEVICE_SELECTOR=level_zero:5");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    check(q.is_in_order(), "unordered queue");
    const auto dev = q.get_device();
    std::printf("Card 5 %s BDF %s\n", dev.get_info<sycl::info::device::name>().c_str(),
                l0_device_pci_bdf(dev).c_str());
    test_shape(q, GGML_Q8_0, 15360, 5120);
    test_shape(q, GGML_Q8_0, 5120, 1536);
    test_shape(q, GGML_Q8_0, 5120, 1280);
    test_shape(q, GGML_Q8_0, 1280, 32768);
    test_shape(q, GGML_Q8_0, 5120, 512);
    test_shape(q, GGML_Q8_0, 4096, 1024, 8);
    test_shape(q, GGML_Q8_0, 8192, 5120);
    test_shape(q, GGML_Q8_0, 5120, 2304);
    test_shape(q, GGML_Q8_0, 2304, 5120);
    test_shape(q, GGML_Q6_K, 5120, 1024);
    for (bool attached : {false, true}) test_restore(q, attached);
    std::puts("Wave-18L PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Wave-18L FAIL: %s\n", e.what());
    return 1;
}
