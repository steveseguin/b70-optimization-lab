// models/minimax_h3_te_tu.cpp — disjoint SYCL translation unit for the MiniMax-H3 INT8 ConvRot text encoder (Wave-59B).
//
// All GPU kernel instantiations live in this TU (6 custom SPMD kernels + shared video ops GEMM/RMSNorm/RoPE instantiations,
// strictly under the 30-kernel budget). Links standalone into libminimax_h3_te_tu.so; tests include minimax_h3_te.hpp and
// call the non-inline launchers / MiniMaxH3TextEncoder methods so the test TU compiles 0 kernels of its own. Env read: cached B70_PROF only.

#include "minimax_h3_te.hpp"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace b70::minimax_h3 {

namespace {

namespace ltx = b70::ltx25;
namespace vid = h3_vid_ops;

bool h3_te_dev_prof_on() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("B70_PROF");
        if (!v || !*v) return false;
        std::string s(v);
        for (char& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        return s == "1" || s == "true" || s == "yes" || s == "on";
    }();
    return on;
}

std::atomic<double>& h3_te_dev_ms_accum() {
    static std::atomic<double> total{0.0};
    return total;
}

// RAII file descriptor with strict pread-only reads; tensor payloads are never read through an mmap pointer.
class PreadFile {
public:
    explicit PreadFile(const std::string& path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) throw std::runtime_error("minimax_h3 TE pread: cannot open " + path + ": " + std::strerror(errno));
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("minimax_h3 TE pread: not a regular non-empty file: " + path);
        }
        size_ = static_cast<uint64_t>(st.st_size);
    }
    ~PreadFile() {
        if (fd_ >= 0) ::close(fd_);
    }
    PreadFile(const PreadFile&) = delete;
    PreadFile& operator=(const PreadFile&) = delete;

    void read(uint64_t offset, void* dst, size_t n) const {
        if (offset > size_ || static_cast<uint64_t>(n) > size_ - offset)
            throw std::out_of_range("minimax_h3 TE pread: read outside file: " + path_);
        auto* p = static_cast<std::byte*>(dst);
        size_t done = 0;
        while (done < n) {
            const ssize_t got = ::pread(fd_, p + done, n - done, static_cast<off_t>(offset + done));
            if (got < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("minimax_h3 TE pread: pread failed on " + path_ + ": " + std::strerror(errno));
            }
            if (got == 0) throw std::runtime_error("minimax_h3 TE pread: unexpected EOF on " + path_);
            done += static_cast<size_t>(got);
        }
    }

    void drop_pages(uint64_t offset, size_t n) const noexcept {
        const uint64_t page = 4096;
        const uint64_t first = offset / page * page;
        uint64_t end = (offset + n) / page * page;
        if (offset + n >= size_) end = size_;
        if (end > first)
            (void)::posix_fadvise(fd_, static_cast<off_t>(first), static_cast<off_t>(end - first), POSIX_FADV_DONTNEED);
    }

private:
    int fd_ = -1;
    std::string path_;
    uint64_t size_ = 0;
};

void expect_tensor(const ltx::StTensor* t, ltx::StDtype dtype, std::initializer_list<int64_t> shape) {
    if (!t) throw std::runtime_error("minimax_h3 TE checkpoint is missing a required tensor");
    if (t->dtype != dtype)
        throw std::runtime_error(t->name + ": expected dtype " + ltx::dtype_name(dtype) + " got " + ltx::dtype_name(t->dtype));
    if (t->shape.size() != shape.size()) throw std::runtime_error(t->name + ": rank mismatch");
    size_t i = 0;
    for (const int64_t d : shape) {
        if (t->shape[i] != d)
            throw std::runtime_error(t->name + ": dimension " + std::to_string(i) + " mismatch, expected " + std::to_string(d));
        ++i;
    }
}

struct TeLayerTensorRefs {
    const ltx::StTensor* norms[4] = {};       // input_layernorm, post_attention_layernorm, q_norm, k_norm
    const ltx::StTensor* w[7] = {};           // q, k, v, o, gate, up, down
    const ltx::StTensor* scale[7] = {};
    const ltx::StTensor* quant[7] = {};
};

struct TeSchemaRefs {
    const ltx::StTensor* embed = nullptr;
    std::vector<TeLayerTensorRefs> layers;
};

constexpr const char* kLinearSuffixes[7] = {
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
};

void check_comfy_quant(PreadFile& pf, const ltx::StTensor& t, int convrot_group) {
    if (t.dtype != ltx::StDtype::U8 || t.shape.size() != 1 || t.bytes == 0 || t.bytes > 1024)
        throw std::runtime_error(t.name + ": comfy_quant must be a 1-D U8 metadata tensor <= 1024 bytes");
    std::string text(static_cast<size_t>(t.bytes), '\0');
    pf.read(t.offset, text.data(), text.size());
    while (!text.empty() && text.back() == '\0') text.pop_back();
    const ltx::JsonVal meta = ltx::parse_json(text);
    if (meta.kind != ltx::JsonVal::Kind::Object) throw std::runtime_error(t.name + ": comfy_quant is not a JSON object");
    const ltx::JsonVal* fmt = meta.find("format");
    if (!fmt || fmt->kind != ltx::JsonVal::Kind::String || fmt->s != "int8_tensorwise")
        throw std::runtime_error(t.name + ": comfy_quant format must be \"int8_tensorwise\"");
    const ltx::JsonVal* convrot = meta.find("convrot");
    const ltx::JsonVal* group = meta.find("convrot_groupsize");
    if (!convrot || convrot->kind != ltx::JsonVal::Kind::Bool || !convrot->b)
        throw std::runtime_error(t.name + ": comfy_quant convrot must be true");
    if (!group || group->kind != ltx::JsonVal::Kind::Int || group->i != convrot_group)
        throw std::runtime_error(t.name + ": comfy_quant convrot_groupsize must be " + std::to_string(convrot_group));
}

// Binds only model.embed_tokens.weight and model.layers.{0..cfg.layers-1}.*; visual.* and any final norm / lm_head are
// never looked up or read.
TeSchemaRefs bind_te_schema(const ltx::SingleSafetensorsFile& file, const minimax_h3_te_config& cfg, PreadFile& pf) {
    validate_minimax_h3_te_config(cfg);
    TeSchemaRefs r;
    r.embed = file.find("model.embed_tokens.weight");
    expect_tensor(r.embed, ltx::StDtype::BF16, {cfg.vocab, cfg.hidden});

    r.layers.resize(static_cast<size_t>(cfg.layers));
    const auto shapes = detail::te_linear_shapes(cfg);
    for (int li = 0; li < cfg.layers; ++li) {
        const std::string lp = "model.layers." + std::to_string(li) + ".";
        TeLayerTensorRefs& lr = r.layers[static_cast<size_t>(li)];
        lr.norms[0] = file.find(lp + "input_layernorm.weight");
        lr.norms[1] = file.find(lp + "post_attention_layernorm.weight");
        lr.norms[2] = file.find(lp + "self_attn.q_norm.weight");
        lr.norms[3] = file.find(lp + "self_attn.k_norm.weight");
        expect_tensor(lr.norms[0], ltx::StDtype::BF16, {cfg.hidden});
        expect_tensor(lr.norms[1], ltx::StDtype::BF16, {cfg.hidden});
        expect_tensor(lr.norms[2], ltx::StDtype::BF16, {cfg.head_dim});
        expect_tensor(lr.norms[3], ltx::StDtype::BF16, {cfg.head_dim});
        for (int k = 0; k < 7; ++k) {
            const std::string base = lp + kLinearSuffixes[k];
            lr.w[k] = file.find(base + ".weight");
            lr.scale[k] = file.find(base + ".weight_scale");
            lr.quant[k] = file.find(base + ".comfy_quant");
            expect_tensor(lr.w[k], ltx::StDtype::I8, {shapes[k].n, shapes[k].k});
            expect_tensor(lr.scale[k], ltx::StDtype::F32, {shapes[k].n, 1});
            if (!lr.quant[k]) throw std::runtime_error(base + ".comfy_quant: missing tensor");
            check_comfy_quant(pf, *lr.quant[k], cfg.convrot_group);
        }
    }
    return r;
}

void read_tensor_pread(PreadFile& pf, const ltx::StTensor& t, void* dst) {
    auto* out = static_cast<std::byte*>(dst);
    for (uint64_t off = 0; off < t.bytes;) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kTeUploadChunk, t.bytes - off));
        pf.read(t.offset + off, out + off, n);
        pf.drop_pages(t.offset + off, n);
        off += n;
    }
}

#ifndef B70_SHARED_HOST_ONLY
void validate_nonneg_finite_f32_chunk(const std::byte* data, size_t bytes, const std::string& name) {
    if (bytes % sizeof(float) != 0)
        throw std::runtime_error(name + ": F32 scale tensor byte count is not a multiple of 4");
    const size_t count = bytes / sizeof(float);
    for (size_t i = 0; i < count; ++i) {
        float v = 0.0f;
        std::memcpy(&v, data + i * sizeof(float), sizeof(float));
        if (!std::isfinite(v) || v < 0.0f)
            throw std::runtime_error(name + ": non-finite or negative weight_scale");
    }
}

void upload_tensor_pread(sycl::queue& q, PreadFile& pf, std::byte* stage, size_t stage_cap, const ltx::StTensor& t,
                         void* dst, const std::shared_ptr<ltx::AsyncErrorLatch>& latch,
                         bool check_f32_scales = false) {
    if (stage_cap < kTeUploadChunk || !stage)
        throw std::runtime_error("minimax_h3 TE upload: staging buffer smaller than 16 MiB");
    if (check_f32_scales && t.bytes % sizeof(float) != 0)
        throw std::runtime_error(t.name + ": invalid F32 scale byte length");
    auto* dev_bytes = static_cast<std::byte*>(dst);
    for (uint64_t off = 0; off < t.bytes;) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kTeUploadChunk, t.bytes - off));
        pf.read(t.offset + off, stage, n);
        if (check_f32_scales) validate_nonneg_finite_f32_chunk(stage, n, t.name);
        q.memcpy(dev_bytes + off, stage, n);
        q.wait_and_throw();    // staging buffer cannot be refilled before the DMA read of it completes
        if (latch) latch->throw_if_failed("TE weight upload");
        pf.drop_pages(t.offset + off, n);
        off += n;
    }
}
#endif

} // namespace

minimax_h3_te_weights load_minimax_h3_te_cpu_weights(const ltx::SingleSafetensorsFile& file,
                                                    const minimax_h3_te_config& cfg) {
    PreadFile pf(file.path());
    const TeSchemaRefs refs = bind_te_schema(file, cfg, pf);
    uint64_t host_bytes = refs.embed->bytes;
    for (const TeLayerTensorRefs& lr : refs.layers) {
        for (int i = 0; i < 4; ++i) host_bytes = detail::te_checked_add(host_bytes, lr.norms[i]->bytes);
        for (int k = 0; k < 7; ++k) {
            host_bytes = detail::te_checked_add(host_bytes, lr.w[k]->bytes);
            host_bytes = detail::te_checked_add(host_bytes, lr.scale[k]->bytes);
        }
    }
    if (host_bytes > (uint64_t{2} << 30))
        throw std::invalid_argument("minimax_h3 TE: CPU weight load exceeds 2 GiB host cap (use a synthetic config)");

    minimax_h3_te_weights out;
    out.embed_tokens.resize(refs.embed->elems);
    read_tensor_pread(pf, *refs.embed, out.embed_tokens.data());
    out.layers.resize(refs.layers.size());
    for (size_t li = 0; li < refs.layers.size(); ++li) {
        const TeLayerTensorRefs& lr = refs.layers[li];
        TeLayerWeights& lw = out.layers[li];
        auto copy_norm = [&](const ltx::StTensor* src, std::vector<uint16_t>& dst) {
            dst.resize(src->elems);
            read_tensor_pread(pf, *src, dst.data());
        };
        copy_norm(lr.norms[0], lw.input_layernorm);
        copy_norm(lr.norms[1], lw.post_attention_layernorm);
        copy_norm(lr.norms[2], lw.q_norm);
        copy_norm(lr.norms[3], lw.k_norm);
        TeInt8Linear* dst_l[7] = {&lw.q_proj, &lw.k_proj, &lw.v_proj, &lw.o_proj, &lw.gate_proj, &lw.up_proj, &lw.down_proj};
        for (int k = 0; k < 7; ++k) {
            dst_l[k]->out_features = static_cast<int>(lr.w[k]->shape[0]);
            dst_l[k]->in_features = static_cast<int>(lr.w[k]->shape[1]);
            dst_l[k]->weight.resize(lr.w[k]->elems);
            dst_l[k]->scale.resize(lr.scale[k]->elems);
            read_tensor_pread(pf, *lr.w[k], dst_l[k]->weight.data());
            read_tensor_pread(pf, *lr.scale[k], dst_l[k]->scale.data());
        }
    }
    validate_minimax_h3_te_weights(cfg, out);
    return out;
}

#ifndef B70_SHARED_HOST_ONLY

sycl::queue make_minimax_h3_te_queue(const sycl::device& dev,
                                     const std::shared_ptr<b70::ltx25::AsyncErrorLatch>& latch) {
    if (!latch)
        throw std::invalid_argument("make_minimax_h3_te_queue: non-null AsyncErrorLatch is required");
    const sycl::async_handler ah = ltx::make_ltx25_async_handler(latch);
    const sycl::context ctx({dev}, ah);
    const sycl::property_list props = h3_te_dev_prof_on()
        ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
        : sycl::property_list{sycl::property::queue::in_order{}};
    return sycl::queue(ctx, dev, ah, props);
}

namespace {

void check_in_order(const sycl::queue& q) {
    if (!q.is_in_order()) throw std::invalid_argument("minimax_h3 TE kernels require an in-order SYCL queue");
}

size_t padded_64(size_t total) {
    if (total == 0 || total > std::numeric_limits<size_t>::max() - 64) throw std::overflow_error("grid size overflow");
    return (total + 63) / 64 * 64;
}

void check_buf(const void* p, size_t bytes, const void* out, size_t out_bytes, bool allow_equal, const char* what) {
    if (!p || !out || bytes == 0 || out_bytes == 0) throw std::invalid_argument(std::string(what) + ": null or empty buffer");
    if (vid::detail::ranges_overlap(p, bytes, out, out_bytes) && !(allow_equal && p == out))
        throw std::invalid_argument(std::string(what) + ": buffers overlap");
}

} // namespace

void launch_minimax_h3_fwht4(sycl::queue& q, const uint16_t* x, uint16_t* out, int rows, int cols) {
    check_in_order(q);
    if (rows <= 0 || cols <= 0 || cols % kTeConvRotGroup != 0)
        throw std::invalid_argument("launch_minimax_h3_fwht4: rows must be positive and cols a positive multiple of 256");
    const size_t elems = detail::te_checked_mul(static_cast<uint64_t>(rows), static_cast<uint64_t>(cols));
    const size_t bytes = detail::te_checked_mul(elems, sizeof(uint16_t));
    check_buf(x, bytes, out, bytes, true, "fwht4");
    const size_t groups = elems / kTeConvRotGroup;
    q.submit([&](sycl::handler& h) {
        const sycl::local_accessor<float, 1> smem(sycl::range<1>(512), h);
        h.parallel_for(sycl::nd_range<1>(groups * size_t{64}, size_t{64}),
                       gpu::Fwht4Stage256Kernel{{}, x, out, smem});
    });
}

void launch_minimax_h3_dequant_i8(sycl::queue& q, const int8_t* w, const float* scale, uint16_t* out, int rows, int cols) {
    check_in_order(q);
    if (rows <= 0 || cols <= 0) throw std::invalid_argument("launch_minimax_h3_dequant_i8: rows and cols must be positive");
    const size_t total = detail::te_checked_mul(static_cast<uint64_t>(rows), static_cast<uint64_t>(cols));
    check_buf(w, total, out, total * sizeof(uint16_t), false, "dequant w");
    check_buf(scale, static_cast<size_t>(rows) * sizeof(float), out, total * sizeof(uint16_t), false, "dequant scale");
    const size_t grid = padded_64(total);
    q.parallel_for(sycl::nd_range<1>(grid, size_t{64}),
                   gpu::DequantI8ScaleToBf16Kernel{{}, w, scale, out, total, static_cast<size_t>(cols)});
}

void launch_minimax_h3_embed(sycl::queue& q, const uint16_t* table, const int64_t* ids, uint16_t* out, int tokens,
                             int hidden, int vocab) {
    check_in_order(q);
    if (tokens <= 0 || hidden <= 0 || vocab <= 0)
        throw std::invalid_argument("launch_minimax_h3_embed: tokens, hidden and vocab must be positive");
    const size_t total = detail::te_checked_mul(static_cast<uint64_t>(tokens), static_cast<uint64_t>(hidden));
    check_buf(table, detail::te_checked_mul(static_cast<uint64_t>(vocab) * static_cast<uint64_t>(hidden), sizeof(uint16_t)),
              out, total * sizeof(uint16_t), false, "embed table");
    check_buf(ids, static_cast<size_t>(tokens) * sizeof(int64_t), out, total * sizeof(uint16_t), false, "embed ids");
    q.parallel_for(sycl::nd_range<1>(padded_64(total), size_t{64}),
                   gpu::EmbedLookupBf16Kernel{{}, table, ids, out, total, static_cast<size_t>(hidden),
                                              static_cast<int64_t>(vocab)});
}

void launch_minimax_h3_causal_gqa_attn(sycl::queue& q, const uint16_t* qv, const uint16_t* k, const uint16_t* v,
                                       uint16_t* out, int tokens, int heads, int kv_heads) {
    check_in_order(q);
    if (tokens <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0)
        throw std::invalid_argument("launch_minimax_h3_causal_gqa_attn: kv_heads must divide heads and dims be positive");
    const size_t q_bytes = detail::te_checked_mul(
        detail::te_checked_mul(detail::te_checked_mul(tokens, heads), size_t{128}), sizeof(uint16_t));
    const size_t k_bytes = detail::te_checked_mul(
        detail::te_checked_mul(detail::te_checked_mul(tokens, kv_heads), size_t{128}), sizeof(uint16_t));
    check_buf(qv, q_bytes, out, q_bytes, false, "attn q");
    check_buf(k, k_bytes, out, q_bytes, false, "attn k");
    check_buf(v, k_bytes, out, q_bytes, false, "attn v");
    q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(tokens), static_cast<size_t>(heads) * size_t{64}}, {size_t{1}, size_t{64}}),
                   gpu::CausalGqaAttn128Kernel{{}, qv, k, v, out, heads, kv_heads, heads / kv_heads,
                                               0.08838834764831845f});
}

void launch_minimax_h3_swiglu(sycl::queue& q, const uint16_t* gate, const uint16_t* up, uint16_t* out, size_t total) {
    check_in_order(q);
    if (total == 0) throw std::invalid_argument("launch_minimax_h3_swiglu: total must be positive");
    const size_t bytes = detail::te_checked_mul(total, sizeof(uint16_t));
    check_buf(gate, bytes, out, bytes, true, "swiglu gate");
    check_buf(up, bytes, out, bytes, true, "swiglu up");
    q.parallel_for(sycl::nd_range<1>(padded_64(total), size_t{64}),
                   gpu::TeSwiGluMulKernel{{}, gate, up, out, total});
}

void launch_minimax_h3_add_residual(sycl::queue& q, uint16_t* x, const uint16_t* y, size_t total) {
    check_in_order(q);
    if (total == 0) throw std::invalid_argument("launch_minimax_h3_add_residual: total must be positive");
    const size_t bytes = detail::te_checked_mul(total, sizeof(uint16_t));
    check_buf(x, bytes, y, bytes, true, "residual");
    q.parallel_for(sycl::nd_range<1>(padded_64(total), size_t{64}),
                   gpu::AddResidualBf16Kernel{{}, x, y, total});
}

struct MiniMaxH3TextEncoder::Impl {
    // Member order is teardown order in reverse: drain (last declared) runs FIRST, then all USM allocations are freed,
    // then post_free (first declared) sleeps 20 ms after the final free so no copy engine command outlives teardown.
    ltx::PostFreeDrain post_free;
    sycl::queue q;
    minimax_h3_te_config cfg;
    int max_tokens = 0;
    minimax_h3_te_vram_plan plan;
    std::shared_ptr<ltx::AsyncErrorLatch> latch;

    std::unique_ptr<ltx::DevAlloc<uint16_t>> embed;
    struct LayerDev {
        std::unique_ptr<ltx::DevAlloc<std::byte>> w_slab;
        std::unique_ptr<ltx::DevAlloc<float>> scale_slab;
        std::unique_ptr<ltx::DevAlloc<uint16_t>> norm_slab;
        uint16_t* norms[4] = {};
        int8_t* w[7] = {};
        float* scale[7] = {};
    };
    std::vector<LayerDev> layers;
    std::unique_ptr<ltx::DevAlloc<uint16_t>> w_deq;

    std::unique_ptr<ltx::DevAlloc<uint16_t>> x, h_norm, h_rot, q_buf, k_buf, v_buf, attn_out, attn_rot, proj_out,
        gate_buf, up_buf, swiglu_buf, swiglu_rot;
    std::unique_ptr<ltx::DevAlloc<float>> cos_q, sin_q, cos_k, sin_k;
    std::unique_ptr<ltx::DevAlloc<int64_t>> ids_dev;

    ltx::QueueDrain drain;

    Impl(const sycl::queue& q_, const minimax_h3_te_config& c, int max_t, const minimax_h3_te_vram_plan& p,
         std::shared_ptr<ltx::AsyncErrorLatch> l)
        : q(q_), cfg(c), max_tokens(max_t), plan(p), latch(std::move(l)), drain(q_) {
        post_free.armed = true;
        embed = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(cfg.vocab) * size_t(cfg.hidden));

        const auto shapes = detail::te_linear_shapes(cfg);
        uint64_t one_i8 = 0, one_sc = 0;
        for (const auto s : shapes) {
            one_i8 += detail::te_checked_mul(static_cast<uint64_t>(s.n), static_cast<uint64_t>(s.k));
            one_sc += static_cast<uint64_t>(s.n);
        }
        layers.resize(static_cast<size_t>(cfg.layers));
        for (LayerDev& ld : layers) {
            ld.w_slab = std::make_unique<ltx::DevAlloc<std::byte>>(q, static_cast<size_t>(one_i8));
            ld.scale_slab = std::make_unique<ltx::DevAlloc<float>>(q, static_cast<size_t>(one_sc));
            ld.norm_slab = std::make_unique<ltx::DevAlloc<uint16_t>>(
                q, static_cast<size_t>(2 * cfg.hidden + 2 * cfg.head_dim));
            size_t woff = 0, soff = 0;
            for (int i = 0; i < 7; ++i) {
                ld.w[i] = reinterpret_cast<int8_t*>(ld.w_slab->get()) + woff;
                ld.scale[i] = ld.scale_slab->get() + soff;
                woff += static_cast<size_t>(shapes[i].n) * shapes[i].k;
                soff += static_cast<size_t>(shapes[i].n);
            }
            ld.norms[0] = ld.norm_slab->get();
            ld.norms[1] = ld.norm_slab->get() + cfg.hidden;
            ld.norms[2] = ld.norm_slab->get() + 2 * cfg.hidden;
            ld.norms[3] = ld.norm_slab->get() + 2 * cfg.hidden + cfg.head_dim;
        }

        w_deq = std::make_unique<ltx::DevAlloc<uint16_t>>(q, static_cast<size_t>(plan.dequant_bytes / sizeof(uint16_t)));
        const int q_dim = cfg.heads * cfg.head_dim, kv_dim = cfg.kv_heads * cfg.head_dim, mt = max_tokens;
        x = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * cfg.hidden);
        h_norm = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * cfg.hidden);
        h_rot = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * cfg.hidden);
        proj_out = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * cfg.hidden);
        q_buf = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * q_dim);
        attn_out = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * q_dim);
        attn_rot = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * q_dim);
        k_buf = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * kv_dim);
        v_buf = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * kv_dim);
        gate_buf = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * cfg.ffn);
        up_buf = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * cfg.ffn);
        swiglu_buf = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * cfg.ffn);
        swiglu_rot = std::make_unique<ltx::DevAlloc<uint16_t>>(q, size_t(mt) * cfg.ffn);
        cos_q = std::make_unique<ltx::DevAlloc<float>>(q, size_t(mt) * cfg.heads * size_t(cfg.head_dim / 2));
        sin_q = std::make_unique<ltx::DevAlloc<float>>(q, size_t(mt) * cfg.heads * size_t(cfg.head_dim / 2));
        cos_k = std::make_unique<ltx::DevAlloc<float>>(q, size_t(mt) * cfg.kv_heads * size_t(cfg.head_dim / 2));
        sin_k = std::make_unique<ltx::DevAlloc<float>>(q, size_t(mt) * cfg.kv_heads * size_t(cfg.head_dim / 2));
        ids_dev = std::make_unique<ltx::DevAlloc<int64_t>>(q, static_cast<size_t>(mt));
    }

    void convrot(const uint16_t* x_rot, const int8_t* w, const float* scale, uint16_t* out, int m, int n, int k) {
        launch_minimax_h3_dequant_i8(q, w, scale, w_deq->get(), n, k);
        (void)vid::launch_bf16_xmx_gemm(q, x_rot,
                                        vid::Bf16Weights{w_deq->get(), vid::WeightLayout::RowMajor},
                                        nullptr, out, m, n, k, vid::Activation::None);
    }

    void forward_device(const int64_t* ids_host, int tokens, uint16_t* dev_out) {
        if (tokens < 1 || tokens > max_tokens)
            throw std::invalid_argument("MiniMaxH3TextEncoder::forward_device: tokens outside [1, max_tokens]");
        if (!ids_host || !dev_out) throw std::invalid_argument("MiniMaxH3TextEncoder::forward_device: null buffer");
        for (int t = 0; t < tokens; ++t)
            if (ids_host[t] < 0 || ids_host[t] >= cfg.vocab)
                throw std::out_of_range("MiniMaxH3TextEncoder::forward_device: token id outside [0, vocab)");
        latch->throw_if_failed("before TE forward");

        {
            ltx::ScopedHostStage<int64_t> ids_stage(static_cast<size_t>(tokens), {&q});
            std::memcpy(ids_stage.data(), ids_host, static_cast<size_t>(tokens) * sizeof(int64_t));
            q.memcpy(ids_dev->get(), ids_stage.data(), static_cast<size_t>(tokens) * sizeof(int64_t)).wait_and_throw();
        }
        latch->throw_if_failed("TE token id copy");
        std::vector<float> cq, sq, ck, sk;
        detail::build_te_rope_tables(cfg, tokens, cq, sq, ck, sk);
        {
            const size_t max_rope = std::max(std::max(cq.size(), sq.size()), std::max(ck.size(), sk.size()));
            ltx::ScopedHostStage<float> rope_stage(max_rope, {&q});
            const auto upload_rope = [&](float* dst, const std::vector<float>& src) {
                std::memcpy(rope_stage.data(), src.data(), src.size() * sizeof(float));
                q.memcpy(dst, rope_stage.data(), src.size() * sizeof(float)).wait_and_throw();
            };
            upload_rope(cos_q->get(), cq);
            upload_rope(sin_q->get(), sq);
            upload_rope(cos_k->get(), ck);
            upload_rope(sin_k->get(), sk);
        }
        latch->throw_if_failed("TE RoPE table copy");

        const int q_dim = cfg.heads * cfg.head_dim, kv_dim = cfg.kv_heads * cfg.head_dim;
        const size_t x_elems = static_cast<size_t>(tokens) * cfg.hidden;
        launch_minimax_h3_embed(q, embed->get(), ids_dev->get(), x->get(), tokens, cfg.hidden, cfg.vocab);

        for (int li = 0; li < cfg.layers; ++li) {
            const LayerDev& ld = layers[static_cast<size_t>(li)];
            vid::launch_rms_norm<uint16_t>(q, x->get(), ld.norms[0], h_norm->get(), tokens, cfg.hidden, cfg.rms_eps);
            launch_minimax_h3_fwht4(q, h_norm->get(), h_rot->get(), tokens, cfg.hidden);
            convrot(h_rot->get(), ld.w[0], ld.scale[0], q_buf->get(), tokens, q_dim, cfg.hidden);
            convrot(h_rot->get(), ld.w[1], ld.scale[1], k_buf->get(), tokens, kv_dim, cfg.hidden);
            convrot(h_rot->get(), ld.w[2], ld.scale[2], v_buf->get(), tokens, kv_dim, cfg.hidden);

            vid::launch_rms_norm<uint16_t>(q, q_buf->get(), ld.norms[2], q_buf->get(), tokens * cfg.heads, cfg.head_dim,
                                           cfg.rms_eps);
            vid::launch_rms_norm<uint16_t>(q, k_buf->get(), ld.norms[3], k_buf->get(), tokens * cfg.kv_heads, cfg.head_dim,
                                           cfg.rms_eps);
            vid::launch_rope_split_half<uint16_t, float>(q, q_buf->get(), cos_q->get(), sin_q->get(), tokens, cfg.heads,
                                                        cfg.head_dim);
            vid::launch_rope_split_half<uint16_t, float>(q, k_buf->get(), cos_k->get(), sin_k->get(), tokens, cfg.kv_heads,
                                                        cfg.head_dim);

            launch_minimax_h3_causal_gqa_attn(q, q_buf->get(), k_buf->get(), v_buf->get(), attn_out->get(), tokens,
                                              cfg.heads, cfg.kv_heads);
            launch_minimax_h3_fwht4(q, attn_out->get(), attn_rot->get(), tokens, q_dim);
            convrot(attn_rot->get(), ld.w[3], ld.scale[3], proj_out->get(), tokens, cfg.hidden, q_dim);
            launch_minimax_h3_add_residual(q, x->get(), proj_out->get(), x_elems);

            vid::launch_rms_norm<uint16_t>(q, x->get(), ld.norms[1], h_norm->get(), tokens, cfg.hidden, cfg.rms_eps);
            launch_minimax_h3_fwht4(q, h_norm->get(), h_rot->get(), tokens, cfg.hidden);
            convrot(h_rot->get(), ld.w[4], ld.scale[4], gate_buf->get(), tokens, cfg.ffn, cfg.hidden);
            convrot(h_rot->get(), ld.w[5], ld.scale[5], up_buf->get(), tokens, cfg.ffn, cfg.hidden);
            launch_minimax_h3_swiglu(q, gate_buf->get(), up_buf->get(), swiglu_buf->get(), static_cast<size_t>(tokens) * cfg.ffn);
            launch_minimax_h3_fwht4(q, swiglu_buf->get(), swiglu_rot->get(), tokens, cfg.ffn);
            convrot(swiglu_rot->get(), ld.w[6], ld.scale[6], proj_out->get(), tokens, cfg.hidden, cfg.ffn);
            launch_minimax_h3_add_residual(q, x->get(), proj_out->get(), x_elems);
        }
        if (dev_out != x->get()) {
            const size_t out_bytes = detail::te_checked_mul(x_elems, sizeof(uint16_t));
            if (vid::detail::ranges_overlap(dev_out, out_bytes, x->get(), out_bytes))
                throw std::invalid_argument("MiniMaxH3TextEncoder::forward_device: dev_out partially overlaps internal buffer");
            q.memcpy(dev_out, x->get(), out_bytes);
        }
    }
};

MiniMaxH3TextEncoder::MiniMaxH3TextEncoder(const sycl::queue& q, const ltx::SingleSafetensorsFile& file,
                                           const minimax_h3_te_config& cfg, int max_tokens,
                                           uint64_t vram_reserve_bytes, std::shared_ptr<ltx::AsyncErrorLatch> latch) {
    check_in_order(q);
    if (max_tokens < 1 || max_tokens > 65536)
        throw std::invalid_argument("MiniMaxH3TextEncoder: max_tokens must be in [1, 65536]");
    if (!latch)
        throw std::invalid_argument("MiniMaxH3TextEncoder: non-null AsyncErrorLatch matching the queue is required");
    std::shared_ptr<ltx::AsyncErrorLatch> l = std::move(latch);

    PreadFile pf(file.path());
    const TeSchemaRefs refs = bind_te_schema(file, cfg, pf);    // schema + comfy_quant before touching VRAM
    const minimax_h3_te_vram_plan plan = minimax_h3_te_plan_vram(cfg, max_tokens);
    ltx::require_free_vram(q, plan.total_bytes(), vram_reserve_bytes);    // VRAM preflight before any USM allocation

    try {
        impl_ = std::make_unique<Impl>(q, cfg, max_tokens, plan, l);
        sycl::queue& iq = impl_->q;
        ltx::ScopedHostStage<std::byte> stage(kTeUploadChunk, {&iq});
        upload_tensor_pread(iq, pf, stage.data(), stage.size(), *refs.embed, impl_->embed->get(), l);
        for (size_t li = 0; li < refs.layers.size(); ++li) {
            const TeLayerTensorRefs& lr = refs.layers[li];
            Impl::LayerDev& ld = impl_->layers[li];
            for (int n = 0; n < 4; ++n)
                upload_tensor_pread(iq, pf, stage.data(), stage.size(), *lr.norms[n], ld.norms[n], l);
            for (int k = 0; k < 7; ++k) {
                upload_tensor_pread(iq, pf, stage.data(), stage.size(), *lr.w[k], ld.w[k], l);
                upload_tensor_pread(iq, pf, stage.data(), stage.size(), *lr.scale[k], ld.scale[k], l, true);
            }
            l->throw_if_failed("TE layer upload");
        }
        iq.wait_and_throw();
        l->throw_if_failed("TE load complete");
    } catch (...) {
        impl_.reset();    // partial allocations drain/free/quarantine before propagating
        throw;
    }
}

MiniMaxH3TextEncoder::~MiniMaxH3TextEncoder() = default;

double minimax_h3_te_dev_prof_snapshot_ms() {
    return h3_te_dev_ms_accum().load(std::memory_order_relaxed);
}

const minimax_h3_te_config& MiniMaxH3TextEncoder::config() const noexcept {
    static const minimax_h3_te_config kDefaultConfig{};
    return impl_ ? impl_->cfg : kDefaultConfig;
}
uint64_t MiniMaxH3TextEncoder::planned_vram_bytes() const noexcept { return impl_ ? impl_->plan.total_bytes() : 0; }
bool MiniMaxH3TextEncoder::loaded() const noexcept { return impl_ != nullptr; }

std::vector<uint16_t> MiniMaxH3TextEncoder::forward(const std::vector<int64_t>& token_ids) {
    if (!impl_) throw std::runtime_error("MiniMaxH3TextEncoder::forward: encoder has been unloaded");
    if (token_ids.empty() || token_ids.size() > static_cast<size_t>(impl_->max_tokens))
        throw std::invalid_argument("MiniMaxH3TextEncoder::forward: token_ids length outside [1, max_tokens]");
    const int tokens = static_cast<int>(token_ids.size());
    const bool prof_on = h3_te_dev_prof_on() && impl_->q.has_property<sycl::property::queue::enable_profiling>();
    std::optional<sycl::event> te_b0, te_b1;
    if (prof_on) te_b0 = impl_->q.ext_oneapi_submit_barrier();
    forward_device(token_ids.data(), tokens, impl_->x->get());
    const size_t out_elems = token_ids.size() * static_cast<size_t>(impl_->cfg.hidden);
    std::vector<uint16_t> out(out_elems);
    {
        ltx::ScopedHostStage<uint16_t> out_stage(out_elems, {&impl_->q});
        if (prof_on) {
            impl_->q.memcpy(out_stage.data(), impl_->x->get(), out_elems * sizeof(uint16_t));
            te_b1 = impl_->q.ext_oneapi_submit_barrier();
            te_b1->wait_and_throw();
            std::memcpy(out.data(), out_stage.data(), out_elems * sizeof(uint16_t));
            try {
                const uint64_t ta = te_b0->get_profiling_info<sycl::info::event_profiling::command_start>();
                const uint64_t tb = te_b1->get_profiling_info<sycl::info::event_profiling::command_end>();
                if (tb >= ta) h3_te_dev_ms_accum().fetch_add(static_cast<double>(tb - ta) * 1e-6, std::memory_order_relaxed);
            } catch (...) {}
        } else {
            impl_->q.memcpy(out_stage.data(), impl_->x->get(), out_elems * sizeof(uint16_t)).wait_and_throw();
            std::memcpy(out.data(), out_stage.data(), out_elems * sizeof(uint16_t));
        }
    }
    impl_->latch->throw_if_failed("TE forward output copy");
    return out;
}

void MiniMaxH3TextEncoder::forward_device(const int64_t* token_ids_host, int tokens, uint16_t* dev_out) {
    if (!impl_) throw std::runtime_error("MiniMaxH3TextEncoder::forward_device: encoder has been unloaded");
    impl_->forward_device(token_ids_host, tokens, dev_out);
}

void MiniMaxH3TextEncoder::unload() {
    if (!impl_) return;
    // Member destructors handle drain-first, DevAlloc quarantine-on-drain-failure and PostFreeDrain after final free.
    impl_.reset();
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::minimax_h3
