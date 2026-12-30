// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// models/minimax_h3_audio_vae_tu.cpp — compiles the MiniMax-H3 FP32 audio VAE decoder (kernels, runner and load).
// Independent of every other model TU.
//
// Kernels: 8 (limit: fewer than 16). Strict FP32, environment read: cached B70_PROF gate only, no per-thread arrays (zero priv/tb/spills).
//   1. Conv1dKernel           dilated, padded, strided Conv1d (weights [C_out, C_in, k], optional bias)
//   2. ConvTranspose1dKernel  strided, padded, output_padding ConvTranspose1d (weights [C_in, C_out, k], optional bias)
//   3. UpSample1dKernel       anti-aliased Kaiser-sinc transposed depthwise upsampler (replicate pad folded into index math)
//   4. DownSample1dKernel     anti-aliased Kaiser-sinc depthwise downsampler with replicate padding
//   5. SnakeBetaKernel        x + inv_beta[c] * sin(alpha_e[c] * x)^2
//   6. AddScaledKernel        out = a * sa + b * sb (elementwise, in-place safe)
//   7. ClampKernel            clamp(x, lo, hi) (in-place safe)
//   8. LatentDenormKernel     x * std[c] + mean[c] (in-place safe)

#include "minimax_h3_audio_vae.hpp"
#include "minimax_h3_types.hpp"

#ifndef B70_SHARED_HOST_ONLY

#include <atomic>
#include <cstdlib>
#include <optional>
#include <cstring>

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace b70::minimax_h3 {

namespace {

bool h3_avae_prof_on() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("B70_PROF");
        if (!v || !*v) return false;
        std::string s(v);
        for (char& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        return s == "1" || s == "true" || s == "yes" || s == "on";
    }();
    return on;
}

struct H3AvaeAccum {
    std::atomic<uint64_t> decodes{0};
    std::atomic<double> dev_total{0.0};
};

H3AvaeAccum& h3_avae_accum() {
    static H3AvaeAccum a;
    return a;
}

} // namespace

void minimax_h3_audio_vae_dev_prof_add(double ms) {
    if (!h3_avae_prof_on() || ms <= 0.0) return;
    h3_avae_accum().dev_total.fetch_add(ms, std::memory_order_relaxed);
    h3_avae_accum().decodes.fetch_add(1, std::memory_order_relaxed);
}

MinimaxH3AudioVaeDevProf minimax_h3_audio_vae_dev_prof_snapshot() {
    H3AvaeAccum& a = h3_avae_accum();
    MinimaxH3AudioVaeDevProf out;
    out.decodes = a.decodes.load(std::memory_order_relaxed);
    out.dev_ms_total = a.dev_total.load(std::memory_order_relaxed);
    return out;
}

namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace syclix = sycl::ext::intel::experimental;

struct Spmd128 {
    auto get(syclex::properties_tag) const { return syclex::properties{syclix::grf_size<128>}; }
};

struct Conv1dKernel : Spmd128 {
    const float* x;
    const float* w;
    const float* bias;
    float* out;
    int b_sz, c_in, c_out, l_in, l_out, k, stride, dilation, pad;

    void operator()(sycl::nd_item<1> it) const {
        const size_t lid = it.get_local_id(0), g = it.get_group(0);
        const int t_blocks = (l_out + 63) / 64;
        const int tb = static_cast<int>(g % static_cast<size_t>(t_blocks));
        const int co = static_cast<int>((g / static_cast<size_t>(t_blocks)) % static_cast<size_t>(c_out));
        const int b = static_cast<int>(g / (static_cast<size_t>(t_blocks) * static_cast<size_t>(c_out)));
        const int t = tb * 64 + static_cast<int>(lid);
        if (t >= l_out) return;

        const size_t in_batch = static_cast<size_t>(b) * c_in * l_in;
        const size_t w_row = static_cast<size_t>(co) * c_in * k;
        float acc = 0.0f;
        for (int ci = 0; ci < c_in; ++ci) {
            const float* xp = x + in_batch + static_cast<size_t>(ci) * l_in;
            const float* wp = w + w_row + static_cast<size_t>(ci) * k;
            for (int kk = 0; kk < k; ++kk) {
                const int ti = t * stride + kk * dilation - pad;
                if (ti >= 0 && ti < l_in) acc += xp[ti] * wp[kk];
            }
        }
        if (bias) acc += bias[co];
        out[(static_cast<size_t>(b) * c_out + co) * l_out + t] = acc;
    }
};

struct ConvTranspose1dKernel : Spmd128 {
    const float* x;
    const float* w; // [C_in, C_out, k]
    const float* bias;
    float* out;
    int b_sz, c_in, c_out, l_in, l_out, k, stride, dilation, pad;

    void operator()(sycl::nd_item<1> it) const {
        const size_t lid = it.get_local_id(0), g = it.get_group(0);
        const int t_blocks = (l_out + 63) / 64;
        const int tb = static_cast<int>(g % static_cast<size_t>(t_blocks));
        const int co = static_cast<int>((g / static_cast<size_t>(t_blocks)) % static_cast<size_t>(c_out));
        const int b = static_cast<int>(g / (static_cast<size_t>(t_blocks) * static_cast<size_t>(c_out)));
        const int t = tb * 64 + static_cast<int>(lid);
        if (t >= l_out) return;

        const size_t in_batch = static_cast<size_t>(b) * c_in * l_in;
        float acc = 0.0f;
        for (int ci = 0; ci < c_in; ++ci) {
            const float* xp = x + in_batch + static_cast<size_t>(ci) * l_in;
            const size_t w_base = (static_cast<size_t>(ci) * c_out + co) * k;
            for (int kk = 0; kk < k; ++kk) {
                const int num = t + pad - kk * dilation;
                if (num < 0 || num % stride != 0) continue;
                const int ti = num / stride;
                if (ti < l_in) acc += xp[ti] * w[w_base + kk];
            }
        }
        if (bias) acc += bias[co];
        out[(static_cast<size_t>(b) * c_out + co) * l_out + t] = acc;
    }
};

// Direct evaluation of `ratio * conv_transpose1d(replicate_pad(x), filter)[pad_left : ...]`:
// for t_y = t_out + pad_left, contributions come from tp = (t_y - kk)/ratio in [0, l_pad) with (t_y - kk) >= 0 and divisible.
struct UpSample1dKernel : Spmd128 {
    const float* x;
    const float* filter;
    float* out;
    int rows, l_in, l_out, ratio, k, pad, pad_left, l_pad;

    void operator()(sycl::nd_item<2> it) const {
        const size_t r = it.get_global_id(0), t_out = it.get_global_id(1);
        if (t_out >= static_cast<size_t>(l_out)) return;
        const float* xr = x + r * static_cast<size_t>(l_in);
        const int ty = static_cast<int>(t_out) + pad_left;
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) {
            const int num = ty - kk;
            if (num < 0 || num % ratio != 0) continue;
            const int tp = num / ratio;
            if (tp >= l_pad) continue;
            const int ti = sycl::clamp(tp - pad, 0, l_in - 1);
            acc += xr[ti] * filter[kk];
        }
        out[r * static_cast<size_t>(l_out) + t_out] = static_cast<float>(ratio) * acc;
    }
};

struct DownSample1dKernel : Spmd128 {
    const float* x;
    const float* filter;
    float* out;
    int rows, l_in, l_out, ratio, k, pad_left;

    void operator()(sycl::nd_item<2> it) const {
        const size_t r = it.get_global_id(0), t_out = it.get_global_id(1);
        if (t_out >= static_cast<size_t>(l_out)) return;
        const float* xr = x + r * static_cast<size_t>(l_in);
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) {
            const int ti = sycl::clamp(static_cast<int>(t_out) * ratio + kk - pad_left, 0, l_in - 1);
            acc += xr[ti] * filter[kk];
        }
        out[r * static_cast<size_t>(l_out) + t_out] = acc;
    }
};

struct SnakeBetaKernel : Spmd128 {
    const float* x;
    const float* alpha_e;
    const float* inv_beta;
    float* out;
    int rows, channels, l;

    void operator()(sycl::nd_item<2> it) const {
        const size_t r = it.get_global_id(0), t = it.get_global_id(1);
        if (t >= static_cast<size_t>(l)) return;
        const int c = static_cast<int>(r % static_cast<size_t>(channels));
        const float v = x[r * static_cast<size_t>(l) + t];
        const float s = sycl::sin(alpha_e[c] * v);
        out[r * static_cast<size_t>(l) + t] = v + inv_beta[c] * s * s;
    }
};

struct AddScaledKernel : Spmd128 {
    const float* a;
    const float* b;
    float* out;
    float sa, sb;
    size_t n;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const float va = sa == 0.0f ? 0.0f : a[i] * sa;
        const float vb = sb == 0.0f ? 0.0f : b[i] * sb;
        out[i] = va + vb;
    }
};

struct ClampKernel : Spmd128 {
    const float* x;
    float* out;
    float lo, hi;
    size_t n;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const float v = x[i];
        out[i] = sycl::min(sycl::max(v, lo), hi);
    }
};

struct LatentDenormKernel : Spmd128 {
    const float* x;
    const float* mean;
    const float* std_;
    float* out;
    int rows, channels, l;

    void operator()(sycl::nd_item<2> it) const {
        const size_t r = it.get_global_id(0), t = it.get_global_id(1);
        if (t >= static_cast<size_t>(l)) return;
        const int c = static_cast<int>(r % static_cast<size_t>(channels));
        const size_t idx = r * static_cast<size_t>(l) + t;
        out[idx] = x[idx] * std_[c] + mean[c];
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Launch helpers (in-order queue, no wait; caller waits and checks latch)
// ---------------------------------------------------------------------------------------------------------------------
size_t grid_1d(size_t work, size_t wg) { return (work + wg - 1) / wg * wg; }

void run_conv1d(sycl::queue& q, const float* x, const float* w, const float* bias, float* out, int b_sz, int c_in, int c_out, int l_in,
                int l_out, int k, int stride, int dilation, int pad) {
    const size_t t_blocks = static_cast<size_t>((l_out + 63) / 64);
    const size_t groups = static_cast<size_t>(b_sz) * c_out * t_blocks;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(groups * 64, 64),
                       Conv1dKernel{{}, x, w, bias, out, b_sz, c_in, c_out, l_in, l_out, k, stride, dilation, pad});
    });
}

void run_conv_transpose1d(sycl::queue& q, const float* x, const float* w, const float* bias, float* out, int b_sz, int c_in, int c_out,
                          int l_in, int l_out, int k, int stride, int dilation, int pad) {
    const size_t t_blocks = static_cast<size_t>((l_out + 63) / 64);
    const size_t groups = static_cast<size_t>(b_sz) * c_out * t_blocks;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(groups * 64, 64),
                       ConvTranspose1dKernel{{}, x, w, bias, out, b_sz, c_in, c_out, l_in, l_out, k, stride, dilation, pad});
    });
}

void run_upsample1d(sycl::queue& q, const float* x, const float* filter, float* out, int rows, int l_in, int ratio, int k) {
    const int pad = k / ratio - 1;
    const int pad_left = pad * ratio + (k - ratio) / 2;
    const int pad_right = pad * ratio + (k - ratio + 1) / 2;
    const int l_pad = l_in + 2 * pad;
    const int l_out = MiniMaxH3AudioVaeConfig::conv_transpose_out_length(l_pad, ratio, k, 1, 0, 0) - pad_left - pad_right;
    const size_t gx = grid_1d(static_cast<size_t>(l_out), 64);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(rows), gx}, {1, 64}),
                       UpSample1dKernel{{}, x, filter, out, rows, l_in, l_out, ratio, k, pad, pad_left, l_pad});
    });
}

void run_downsample1d(sycl::queue& q, const float* x, const float* filter, float* out, int rows, int l_in, int l_out, int ratio, int k) {
    const int pad_left = k / 2 - (k % 2 == 0 ? 1 : 0);
    const size_t gx = grid_1d(static_cast<size_t>(l_out), 64);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(rows), gx}, {1, 64}),
                       DownSample1dKernel{{}, x, filter, out, rows, l_in, l_out, ratio, k, pad_left});
    });
}

void run_snake_beta(sycl::queue& q, const float* x, const float* alpha_e, const float* inv_beta, float* out, int rows, int channels, int l) {
    const size_t gx = grid_1d(static_cast<size_t>(l), 64);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(rows), gx}, {1, 64}),
                       SnakeBetaKernel{{}, x, alpha_e, inv_beta, out, rows, channels, l});
    });
}

void run_add_scaled(sycl::queue& q, const float* a, const float* b, float* out, float sa, float sb, size_t n) {
    const size_t wg = 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(grid_1d(n, wg), wg), AddScaledKernel{{}, a, b, out, sa, sb, n});
    });
}

void run_clamp(sycl::queue& q, const float* x, float* out, float lo, float hi, size_t n) {
    const size_t wg = 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(grid_1d(n, wg), wg), ClampKernel{{}, x, out, lo, hi, n});
    });
}

void run_latent_denorm(sycl::queue& q, const float* x, const float* mean, const float* std_, float* out, int batch, int channels, int l) {
    const int rows = batch * channels;
    const size_t gx = grid_1d(static_cast<size_t>(l), 64);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(rows), gx}, {1, 64}),
                       LatentDenormKernel{{}, x, mean, std_, out, rows, channels, l});
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// Weight slab layout and device pointer tables
// ---------------------------------------------------------------------------------------------------------------------
struct ResBlockOff {
    std::vector<size_t> c1w, c1b, c2w, c2b; // ndil each
    std::vector<size_t> ae, ib, upf, dnf;   // 2*ndil each
};
struct AudioWeightsOff {
    size_t dec_in_w = 0, dec_in_b = 0, pre_w = 0, pre_b = 0;
    std::vector<size_t> up_w, up_b;
    std::vector<ResBlockOff> rb;
    size_t post_ae = 0, post_ib = 0, post_upf = 0, post_dnf = 0, conv_post_w = 0;
};

struct ResBlockDev {
    std::vector<const float*> c1w, c1b, c2w, c2b;
    std::vector<const float*> ae, ib, upf, dnf;
};
struct AudioWeightsDev {
    const float *dec_in_w, *dec_in_b, *pre_w, *pre_b;
    std::vector<const float*> up_w, up_b;
    std::vector<ResBlockDev> rb;
    const float *post_ae, *post_ib, *post_upf, *post_dnf, *conv_post_w;
};

AudioWeightsOff plan_audio_offsets(const MiniMaxH3AudioVaeConfig& cfg, size_t& total_floats) {
    AudioWeightsOff o;
    uint64_t cur = 0;
    auto take = [&](uint64_t n) -> size_t {
        const size_t off = static_cast<size_t>(cur);
        cur += n;
        return off;
    };
    const int LD = cfg.latent_dim, LC = cfg.latent_channels, D0 = cfg.decoder_dim, KA = cfg.activation_kernel_size;
    o.dec_in_w = take(static_cast<uint64_t>(LD) * LC);
    o.dec_in_b = take(LD);
    o.pre_w = take(static_cast<uint64_t>(D0) * LD * 7);
    o.pre_b = take(D0);
    o.up_w.resize(static_cast<size_t>(cfg.num_stages()));
    o.up_b.resize(static_cast<size_t>(cfg.num_stages()));
    for (int i = 0; i < cfg.num_stages(); ++i) {
        const int cin = cfg.stage_in_channels(i), cout = cfg.stage_out_channels(i), k = cfg.decoder_kernel_sizes[static_cast<size_t>(i)];
        o.up_w[static_cast<size_t>(i)] = take(static_cast<uint64_t>(cin) * cout * k);
        o.up_b[static_cast<size_t>(i)] = take(cout);
    }
    o.rb.resize(static_cast<size_t>(cfg.num_stages() * cfg.num_kernels()));
    for (int i = 0; i < cfg.num_stages(); ++i)
        for (int j = 0; j < cfg.num_kernels(); ++j) {
            ResBlockOff& r = o.rb[static_cast<size_t>(i * cfg.num_kernels() + j)];
            const int C = cfg.stage_out_channels(i), rk = cfg.resblock_kernel_sizes[static_cast<size_t>(j)];
            const size_t ndil = cfg.resblock_dilation_sizes[static_cast<size_t>(j)].size();
            for (size_t d = 0; d < ndil; ++d) {
                r.c1w.push_back(take(static_cast<uint64_t>(C) * C * rk));
                r.c1b.push_back(take(C));
                r.c2w.push_back(take(static_cast<uint64_t>(C) * C * rk));
                r.c2b.push_back(take(C));
            }
            for (size_t a = 0; a < 2 * ndil; ++a) {
                r.ae.push_back(take(C));
                r.ib.push_back(take(C));
                r.upf.push_back(take(KA));
                r.dnf.push_back(take(KA));
            }
        }
    const int CL = cfg.last_channels();
    o.post_ae = take(CL);
    o.post_ib = take(CL);
    o.post_upf = take(KA);
    o.post_dnf = take(KA);
    o.conv_post_w = take(static_cast<uint64_t>(CL) * 7);
    total_floats = static_cast<size_t>(cur);
    return o;
}

AudioWeightsDev resolve_audio_weights(const float* base, const AudioWeightsOff& o) {
    AudioWeightsDev d;
    auto at = [&](size_t off) { return base + off; };
    d.dec_in_w = at(o.dec_in_w);
    d.dec_in_b = at(o.dec_in_b);
    d.pre_w = at(o.pre_w);
    d.pre_b = at(o.pre_b);
    d.up_w.resize(o.up_w.size());
    d.up_b.resize(o.up_b.size());
    for (size_t i = 0; i < o.up_w.size(); ++i) {
        d.up_w[i] = at(o.up_w[i]);
        d.up_b[i] = at(o.up_b[i]);
    }
    d.rb.resize(o.rb.size());
    for (size_t i = 0; i < o.rb.size(); ++i) {
        const ResBlockOff& s = o.rb[i];
        ResBlockDev& t = d.rb[i];
        auto fill = [&](std::vector<const float*>& dst, const std::vector<size_t>& src) {
            dst.resize(src.size());
            for (size_t k = 0; k < src.size(); ++k) dst[k] = at(src[k]);
        };
        fill(t.c1w, s.c1w);
        fill(t.c1b, s.c1b);
        fill(t.c2w, s.c2w);
        fill(t.c2b, s.c2b);
        fill(t.ae, s.ae);
        fill(t.ib, s.ib);
        fill(t.upf, s.upf);
        fill(t.dnf, s.dnf);
    }
    d.post_ae = at(o.post_ae);
    d.post_ib = at(o.post_ib);
    d.post_upf = at(o.post_upf);
    d.post_dnf = at(o.post_dnf);
    d.conv_post_w = at(o.conv_post_w);
    return d;
}

// Exact max element counts for all scratch buffers at the configured limits.
void plan_audio_scratch(const MiniMaxH3AudioVaeConfig& cfg, int max_t_a, int max_batch, uint64_t& s_buf, uint64_t& s_up) {
    uint64_t max_l = static_cast<uint64_t>(max_batch) * cfg.latent_dim * max_t_a; // dec_in_proj output
    max_l = std::max(max_l, static_cast<uint64_t>(max_batch) * cfg.decoder_dim * max_t_a); // conv_pre output
    uint64_t max_u = 0;
    auto track_act = [&](uint64_t l_elems, int l_len) {
        max_l = std::max(max_l, l_elems);
        const int r = cfg.activation_ratio, k = cfg.activation_kernel_size;
        const int pad = k / r - 1;
        const int pad_left = pad * r + (k - r) / 2, pad_right = pad * r + (k - r + 1) / 2;
        const int yt_l = MiniMaxH3AudioVaeConfig::conv_transpose_out_length(l_len + 2 * pad, r, k, 1, 0, 0);
        const int u_len = yt_l - pad_left - pad_right;
        max_u = std::max(max_u, l_elems / static_cast<uint64_t>(l_len) * static_cast<uint64_t>(u_len));
    };
    int cur_l = max_t_a;
    for (int i = 0; i < cfg.num_stages(); ++i) {
        cur_l = cfg.upsample_out_length(i, cur_l);
        const uint64_t elems = static_cast<uint64_t>(max_batch) * cfg.stage_out_channels(i) * cur_l;
        track_act(elems, cur_l);
    }
    track_act(static_cast<uint64_t>(max_batch) * cfg.last_channels() * cur_l, cur_l);
    s_buf = max_l;
    s_up = std::max<uint64_t>(max_u, 1);
}

class Loader {
public:
    Loader(sycl::queue& q, const MiniMaxH3AudioPreadReader& reader, size_t chunk, std::shared_ptr<ltx25::AsyncErrorLatch> latch)
        : q_(q), reader_(reader), chunk_(chunk), latch_(std::move(latch)), sv_(chunk / 4, {&q}), sw_(chunk / 4, {&q}) {}

    void raw_to_dev(const ltx25::StTensor& t, float* dst) {
        for (uint64_t off = 0; off < t.bytes;) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(chunk_, t.bytes - off));
            reader_.read(t, off, sv_.data(), n);
            q_.memcpy(reinterpret_cast<std::byte*>(dst) + off, sv_.data(), n);
            q_.wait_and_throw();
            latch_->throw_if_failed("audio VAE weight upload");
            off += n;
        }
    }

    // Streams weight_v rows via pread in <=16 MiB chunks, normalizes on host in FP32, uploads W = v * (g/norm) to slab.
    void weight_norm_to_dev(const ltx25::StTensor& tv, const ltx25::StTensor& tg, float* dst, size_t rows, size_t per_row) {
        const uint64_t g_bytes = audio_vae_detail::checked_mul_u64(rows, sizeof(float), "weight_norm gain");
        const uint64_t v_elems = audio_vae_detail::checked_mul_u64(rows, per_row, "weight_norm v");
        audio_vae_detail::check_runtime(tv.elems == v_elems && tg.elems == rows && tg.bytes == g_bytes &&
                                            per_row <= chunk_ / sizeof(float),
                                        "weight_norm tensor geometry mismatch");
        std::vector<float> g(rows);
        reader_.read(tg, 0, g.data(), static_cast<size_t>(tg.bytes));
        const size_t rows_per_chunk = std::max<size_t>(1, (chunk_ / sizeof(float)) / per_row);
        for (size_t r0 = 0; r0 < rows; r0 += rows_per_chunk) {
            const size_t nrows = std::min(rows_per_chunk, rows - r0);
            const size_t n_elems = nrows * per_row;
            reader_.read(tv, static_cast<uint64_t>(r0) * per_row * sizeof(float), sv_.data(), n_elems * sizeof(float));
            weight_norm_rows(sv_.data(), g.data() + r0, nrows, per_row, sw_.data());
            q_.memcpy(dst + static_cast<size_t>(r0) * per_row, sw_.data(), n_elems * sizeof(float));
            q_.wait_and_throw();
            latch_->throw_if_failed("audio VAE weight_norm upload");
        }
    }

    void snake_params_to_dev(const ltx25::StTensor& ta, const ltx25::StTensor& tb, float* ae_dst, float* ib_dst, int channels) {
        audio_vae_detail::check_runtime(channels > 0, "SnakeBeta channels must be positive");
        const uint64_t ch_bytes = audio_vae_detail::checked_mul_u64(static_cast<uint64_t>(channels), sizeof(float), "SnakeBeta bytes");
        audio_vae_detail::check_runtime(ta.bytes == ch_bytes && tb.bytes == ch_bytes, "SnakeBeta tensor byte size mismatch");
        std::vector<float> a(static_cast<size_t>(channels)), b(static_cast<size_t>(channels));
        std::vector<float> ae(static_cast<size_t>(channels)), ib(static_cast<size_t>(channels));
        reader_.read(ta, 0, a.data(), static_cast<size_t>(ta.bytes));
        reader_.read(tb, 0, b.data(), static_cast<size_t>(tb.bytes));
        for (int c = 0; c < channels; ++c) {
            ae[static_cast<size_t>(c)] = std::exp(a[static_cast<size_t>(c)]);
            const float be = std::exp(b[static_cast<size_t>(c)]);
            ib[static_cast<size_t>(c)] = 1.0f / (be + 1e-9f);
        }
        const size_t cap_floats = chunk_ / sizeof(float);
        for (size_t off = 0; off < static_cast<size_t>(channels);) {
            const size_t n = std::min(cap_floats, static_cast<size_t>(channels) - off);
            std::memcpy(sv_.data(), ae.data() + off, n * sizeof(float));
            q_.memcpy(ae_dst + off, sv_.data(), n * sizeof(float));
            std::memcpy(sw_.data(), ib.data() + off, n * sizeof(float));
            q_.memcpy(ib_dst + off, sw_.data(), n * sizeof(float));
            q_.wait_and_throw();
            latch_->throw_if_failed("audio VAE SnakeBeta upload");
            off += n;
        }
    }

private:
    sycl::queue& q_;
    const MiniMaxH3AudioPreadReader& reader_;
    size_t chunk_;
    std::shared_ptr<ltx25::AsyncErrorLatch> latch_;
    ltx25::ScopedHostStage<float> sv_, sw_; // destroyed before anything else in Loader; drain queue on scope exit
};

} // namespace

struct MiniMaxH3AudioVaeRunner::Impl {
    sycl::queue q;
    ltx25::PostFreeDrain post_free_;

    ltx25::DevAlloc<float> weights;
    AudioWeightsDev w{};
    ltx25::DevAlloc<float> s0, s1, s2, s3, s4, s5, up_buf, lat_dev, mean_dev, std_dev, out_dev;
    ltx25::QueueDrain drain_{q};

    explicit Impl(const sycl::queue& queue) : q(queue) {}
};

MiniMaxH3AudioVaeRunner::MiniMaxH3AudioVaeRunner(const sycl::queue& queue, const std::string& safetensors_path,
                                                 const MiniMaxH3AudioVaeConfig& config, int max_audio_frames, int max_batch,
                                                 const MiniMaxH3AudioVaeOptions& options)
    : q_(queue), latch_(options.async_latch), cfg_(config), max_audio_frames_(max_audio_frames), max_batch_(max_batch) {
    cfg_.validate();
    audio_vae_detail::check(q_.is_in_order(), "MiniMax-H3 audio VAE queue must be in-order");
    audio_vae_detail::check(latch_ != nullptr, "MiniMax-H3 audio VAE requires a non-null AsyncErrorLatch matching the queue handler");
    audio_vae_detail::check(options.upload_chunk >= 64 && options.upload_chunk <= ltx25::kLtx25UploadChunk &&
                                options.upload_chunk % 64 == 0,
                            "upload_chunk must be a multiple of 64 up to 16 MiB");
    audio_vae_detail::check(max_audio_frames > 0 && max_audio_frames <= (1 << 24) && max_batch > 0 && max_batch <= 1024,
                            "max_audio_frames and max_batch must be positive and bounded");

    ltx25::SingleSafetensorsFile file(safetensors_path); // header mapping only; payload never read through it
    std::vector<const ltx25::StTensor*> ordered;
    bind_minimax_h3_audio_vae_decoder(file, cfg_, ordered);
    std::map<std::string, const ltx25::StTensor*> by_name;
    for (const ltx25::StTensor* t : ordered) by_name.emplace(t->name, t);

    size_t weight_floats = 0;
    const AudioWeightsOff woff = plan_audio_offsets(cfg_, weight_floats);
    uint64_t s_buf = 0, s_up = 0;
    plan_audio_scratch(cfg_, max_audio_frames, max_batch, s_buf, s_up);
    const int n_max = cfg_.total_output_length(max_audio_frames);
    const uint64_t lat_elems = audio_vae_detail::checked_mul_u64(
        audio_vae_detail::checked_mul_u64(static_cast<uint64_t>(max_batch), static_cast<uint64_t>(cfg_.latent_channels), "audio lat"),
        static_cast<uint64_t>(max_audio_frames), "audio lat");
    const uint64_t out_elems = audio_vae_detail::checked_mul_u64(
        static_cast<uint64_t>(max_batch), static_cast<uint64_t>(n_max), "audio out");
    const uint64_t s6 = audio_vae_detail::checked_mul_u64(6, s_buf, "audio scratch");
    uint64_t scratch_floats = s6;
    auto add_u64 = [](uint64_t a, uint64_t b) {
        audio_vae_detail::check(b <= std::numeric_limits<uint64_t>::max() - a, "overflow in audio scratch");
        return a + b;
    };
    scratch_floats = add_u64(scratch_floats, s_up);
    scratch_floats = add_u64(scratch_floats, lat_elems);
    scratch_floats = add_u64(scratch_floats, static_cast<uint64_t>(2) * static_cast<uint64_t>(cfg_.latent_channels));
    scratch_floats = add_u64(scratch_floats, out_elems);
    device_bytes_ = add_u64(
        add_u64(audio_vae_detail::checked_mul_u64(weight_floats, 4, "audio weights"),
                audio_vae_detail::checked_mul_u64(scratch_floats, 4, "audio scratch")),
        options.upload_chunk);
    ltx25::require_free_vram(q_, device_bytes_, options.vram_reserve_bytes);

    impl_ = std::make_unique<Impl>(q_);
    impl_->post_free_.armed = true;
    impl_->weights = ltx25::DevAlloc<float>(q_, weight_floats);
    impl_->w = resolve_audio_weights(impl_->weights.get(), woff);
    impl_->s0 = ltx25::DevAlloc<float>(q_, static_cast<size_t>(s_buf));
    impl_->s1 = ltx25::DevAlloc<float>(q_, static_cast<size_t>(s_buf));
    impl_->s2 = ltx25::DevAlloc<float>(q_, static_cast<size_t>(s_buf));
    impl_->s3 = ltx25::DevAlloc<float>(q_, static_cast<size_t>(s_buf));
    impl_->s4 = ltx25::DevAlloc<float>(q_, static_cast<size_t>(s_buf));
    impl_->s5 = ltx25::DevAlloc<float>(q_, static_cast<size_t>(s_buf));
    impl_->up_buf = ltx25::DevAlloc<float>(q_, static_cast<size_t>(s_up));
    impl_->lat_dev = ltx25::DevAlloc<float>(q_, static_cast<size_t>(lat_elems));
    impl_->mean_dev = ltx25::DevAlloc<float>(q_, static_cast<size_t>(cfg_.latent_channels));
    impl_->std_dev = ltx25::DevAlloc<float>(q_, static_cast<size_t>(cfg_.latent_channels));
    impl_->out_dev = ltx25::DevAlloc<float>(q_, static_cast<size_t>(out_elems));

    {
        MiniMaxH3AudioPreadReader reader(safetensors_path);
        Loader loader(q_, reader, options.upload_chunk, latch_);
        ltx25::ScopedHostStage<float> stat_stage(static_cast<size_t>(2 * cfg_.latent_channels), {&q_});
        std::memcpy(stat_stage.data(), cfg_.latents_mean.data(), cfg_.latents_mean.size() * sizeof(float));
        std::memcpy(stat_stage.data() + cfg_.latent_channels, cfg_.latents_std.data(), cfg_.latents_std.size() * sizeof(float));
        q_.memcpy(impl_->mean_dev.get(), stat_stage.data(), cfg_.latents_mean.size() * sizeof(float));
        q_.memcpy(impl_->std_dev.get(), stat_stage.data() + cfg_.latent_channels, cfg_.latents_std.size() * sizeof(float));
        q_.wait_and_throw();
        latch_->throw_if_failed("audio VAE stats upload");

        const auto req = [&](const std::string& n) -> const ltx25::StTensor& {
            const auto it = by_name.find(n);
            audio_vae_detail::check_runtime(it != by_name.end(), "unbound tensor " + n);
            return *it->second;
        };
        loader.raw_to_dev(req("dec_in_proj.weight"), impl_->weights.get() + woff.dec_in_w);
        loader.raw_to_dev(req("dec_in_proj.bias"), impl_->weights.get() + woff.dec_in_b);
        loader.weight_norm_to_dev(req("decoder.conv_pre.weight_v"), req("decoder.conv_pre.weight_g"),
                                  impl_->weights.get() + woff.pre_w, cfg_.decoder_dim,
                                  static_cast<size_t>(cfg_.latent_dim) * 7);
        loader.raw_to_dev(req("decoder.conv_pre.bias"), impl_->weights.get() + woff.pre_b);

        for (int i = 0; i < cfg_.num_stages(); ++i) {
            const std::string up = "decoder.ups." + std::to_string(i) + ".0.";
            loader.weight_norm_to_dev(req(up + "weight_v"), req(up + "weight_g"),
                                      impl_->weights.get() + woff.up_w[static_cast<size_t>(i)],
                                      static_cast<size_t>(cfg_.stage_in_channels(i)),
                                      static_cast<size_t>(cfg_.stage_out_channels(i)) * cfg_.decoder_kernel_sizes[static_cast<size_t>(i)]);
            loader.raw_to_dev(req(up + "bias"), impl_->weights.get() + woff.up_b[static_cast<size_t>(i)]);

            for (int j = 0; j < cfg_.num_kernels(); ++j) {
                const size_t ridx = static_cast<size_t>(i * cfg_.num_kernels() + j);
                const std::string rb = "decoder.resblocks." + std::to_string(ridx) + ".";
                const size_t ndil = cfg_.resblock_dilation_sizes[static_cast<size_t>(j)].size();
                const size_t per_c = static_cast<size_t>(cfg_.stage_out_channels(i)) * cfg_.resblock_kernel_sizes[static_cast<size_t>(j)];
                const int C = cfg_.stage_out_channels(i);
                for (size_t d = 0; d < ndil; ++d) {
                    const std::string c1 = rb + "convs1." + std::to_string(d) + ".";
                    loader.weight_norm_to_dev(req(c1 + "weight_v"), req(c1 + "weight_g"), impl_->weights.get() + woff.rb[ridx].c1w[d], C, per_c);
                    loader.raw_to_dev(req(c1 + "bias"), impl_->weights.get() + woff.rb[ridx].c1b[d]);
                    const std::string c2 = rb + "convs2." + std::to_string(d) + ".";
                    loader.weight_norm_to_dev(req(c2 + "weight_v"), req(c2 + "weight_g"), impl_->weights.get() + woff.rb[ridx].c2w[d], C, per_c);
                    loader.raw_to_dev(req(c2 + "bias"), impl_->weights.get() + woff.rb[ridx].c2b[d]);
                }
                for (size_t a = 0; a < 2 * ndil; ++a) {
                    const std::string ap = rb + "activations." + std::to_string(a) + ".";
                    loader.snake_params_to_dev(req(ap + "act.alpha"), req(ap + "act.beta"),
                                               impl_->weights.get() + woff.rb[ridx].ae[a], impl_->weights.get() + woff.rb[ridx].ib[a], C);
                    loader.raw_to_dev(req(ap + "upsample.filter"), impl_->weights.get() + woff.rb[ridx].upf[a]);
                    loader.raw_to_dev(req(ap + "downsample.lowpass.filter"), impl_->weights.get() + woff.rb[ridx].dnf[a]);
                }
            }
        }
        const int CL = cfg_.last_channels();
        loader.snake_params_to_dev(req("decoder.activation_post.act.alpha"), req("decoder.activation_post.act.beta"),
                                   impl_->weights.get() + woff.post_ae, impl_->weights.get() + woff.post_ib, CL);
        loader.raw_to_dev(req("decoder.activation_post.upsample.filter"), impl_->weights.get() + woff.post_upf);
        loader.raw_to_dev(req("decoder.activation_post.downsample.lowpass.filter"), impl_->weights.get() + woff.post_dnf);
        loader.weight_norm_to_dev(req("decoder.conv_post.weight_v"), req("decoder.conv_post.weight_g"),
                                  impl_->weights.get() + woff.conv_post_w, 1, static_cast<size_t>(CL) * 7);
        q_.wait_and_throw();
        latch_->throw_if_failed("audio VAE load complete");
    }
}

MiniMaxH3AudioVaeRunner::~MiniMaxH3AudioVaeRunner() = default;

void MiniMaxH3AudioVaeRunner::check_async(const char* where) const {
    if (latch_) latch_->throw_if_failed(where);
}

AudioTensor MiniMaxH3AudioVaeRunner::decode(const float* latents, int batch, int t_a, bool input_denormalized) {
    audio_vae_detail::check(!quarantined_, "audio VAE runner was quarantined");
    audio_vae_detail::check(latents != nullptr && batch > 0 && t_a > 0 && batch <= max_batch_ && t_a <= max_audio_frames_,
                            "audio decode shape exceeds limits or is invalid");
    audio_vae_detail::check(latch_ != nullptr, "audio VAE latch missing");
    check_async("audio VAE decode entry");

    const ltx25::QueueDrain drain(q_);
    const bool dev_prof_on = h3_avae_prof_on() && q_.has_property<sycl::property::queue::enable_profiling>();
    std::optional<sycl::event> dev_b0, dev_b1;
    const int LC = cfg_.latent_channels, LD = cfg_.latent_dim, D0 = cfg_.decoder_dim, KA = cfg_.activation_kernel_size;
    const size_t lat_n = static_cast<size_t>(batch) * static_cast<size_t>(LC) * static_cast<size_t>(t_a);
    const int n_out = cfg_.total_output_length(t_a);
    AudioTensor out(batch, 1, n_out);
    // Owned until the queue is confirmed idle, on exception paths too.
    ltx25::ScopedHostStage<float> lat_stage(lat_n, {&q_}), out_stage(out.data.size(), {&q_});
    std::copy_n(latents, lat_n, lat_stage.data());

    try {
        q_.memcpy(impl_->lat_dev.get(), lat_stage.data(), lat_n * sizeof(float));
        if (dev_prof_on) dev_b0 = q_.ext_oneapi_submit_barrier();    // start after H2D and host staging copy
        if (!input_denormalized)
            run_latent_denorm(q_, impl_->lat_dev.get(), impl_->mean_dev.get(), impl_->std_dev.get(), impl_->lat_dev.get(), batch, LC, t_a);

        auto run_activation = [&](const float* in, float* out_buf, int C, int l, const float* ae, const float* ib, const float* uf,
                                  const float* df) {
            run_upsample1d(q_, in, uf, impl_->up_buf.get(), batch * C, l, cfg_.activation_ratio, KA);
            // Compute exact upsampled length (equals l * ratio for standard configs).
            const int r = cfg_.activation_ratio;
            const int pad = KA / r - 1, pad_left = pad * r + (KA - r) / 2, pad_right = pad * r + (KA - r + 1) / 2;
            const int u_len = MiniMaxH3AudioVaeConfig::conv_transpose_out_length(l + 2 * pad, r, KA, 1, 0, 0) - pad_left - pad_right;
            run_snake_beta(q_, impl_->up_buf.get(), ae, ib, impl_->up_buf.get(), batch * C, C, u_len);
            run_downsample1d(q_, impl_->up_buf.get(), df, out_buf, batch * C, u_len, l, r, KA);
        };

        run_conv1d(q_, impl_->lat_dev.get(), impl_->w.dec_in_w, impl_->w.dec_in_b, impl_->s1.get(), batch, LC, LD, t_a, t_a, 1, 1, 1, 0);
        run_conv1d(q_, impl_->s1.get(), impl_->w.pre_w, impl_->w.pre_b, impl_->s0.get(), batch, LD, D0, t_a, t_a, 7, 1, 1, 3);

        const float* cur = impl_->s0.get();
        int cur_l = t_a;
        for (int i = 0; i < cfg_.num_stages(); ++i) {
            const int cout = cfg_.stage_out_channels(i), r = cfg_.decoder_rates[static_cast<size_t>(i)],
                      k = cfg_.decoder_kernel_sizes[static_cast<size_t>(i)];
            const int l_next = cfg_.upsample_out_length(i, cur_l);
            run_conv_transpose1d(q_, cur, impl_->w.up_w[static_cast<size_t>(i)], impl_->w.up_b[static_cast<size_t>(i)], impl_->s2.get(),
                                 batch, cfg_.stage_in_channels(i), cout, cur_l, l_next, k, r, 1, (k - r) / 2);
            const size_t stage_bytes = static_cast<size_t>(batch) * static_cast<size_t>(cout) * static_cast<size_t>(l_next) * sizeof(float);
            for (int j = 0; j < cfg_.num_kernels(); ++j) {
                const ResBlockDev& rb = impl_->w.rb[static_cast<size_t>(i * cfg_.num_kernels() + j)];
                const int rk = cfg_.resblock_kernel_sizes[static_cast<size_t>(j)];
                const size_t ndil = cfg_.resblock_dilation_sizes[static_cast<size_t>(j)].size();
                q_.memcpy(impl_->s4.get(), impl_->s2.get(), stage_bytes);
                for (size_t p = 0; p < ndil; ++p) {
                    run_activation(impl_->s4.get(), impl_->s5.get(), cout, l_next, rb.ae[2 * p], rb.ib[2 * p], rb.upf[2 * p],
                                   rb.dnf[2 * p]);
                    run_conv1d(q_, impl_->s5.get(), rb.c1w[p], rb.c1b[p], impl_->s1.get(), batch, cout, cout, l_next, l_next, rk, 1,
                               cfg_.resblock_dilation_sizes[static_cast<size_t>(j)][p],
                               (rk * cfg_.resblock_dilation_sizes[static_cast<size_t>(j)][p] -
                                cfg_.resblock_dilation_sizes[static_cast<size_t>(j)][p]) /
                                   2);
                    run_activation(impl_->s1.get(), impl_->s5.get(), cout, l_next, rb.ae[2 * p + 1], rb.ib[2 * p + 1], rb.upf[2 * p + 1],
                                   rb.dnf[2 * p + 1]);
                    run_conv1d(q_, impl_->s5.get(), rb.c2w[p], rb.c2b[p], impl_->s1.get(), batch, cout, cout, l_next, l_next, rk, 1, 1,
                               (rk - 1) / 2);
                    run_add_scaled(q_, impl_->s4.get(), impl_->s1.get(), impl_->s4.get(), 1.0f, 1.0f, stage_bytes / sizeof(float));
                }
                if (j == 0)
                    q_.memcpy(impl_->s3.get(), impl_->s4.get(), stage_bytes);
                else
                    run_add_scaled(q_, impl_->s3.get(), impl_->s4.get(), impl_->s3.get(), 1.0f, 1.0f, stage_bytes / sizeof(float));
            }
            run_add_scaled(q_, impl_->s3.get(), impl_->s3.get(), impl_->s3.get(), 1.0f / static_cast<float>(cfg_.num_kernels()), 0.0f,
                           stage_bytes / sizeof(float));
            cur = impl_->s3.get();
            cur_l = l_next;
        }

        run_activation(cur, impl_->s5.get(), cfg_.last_channels(), cur_l, impl_->w.post_ae, impl_->w.post_ib, impl_->w.post_upf,
                       impl_->w.post_dnf);
        audio_vae_detail::check(n_out == cur_l, "final audio length chain mismatch");
        run_conv1d(q_, impl_->s5.get(), impl_->w.conv_post_w, nullptr, impl_->out_dev.get(), batch, cfg_.last_channels(), 1, cur_l, n_out, 7,
                   1, 1, 3);
        run_clamp(q_, impl_->out_dev.get(), impl_->out_dev.get(), -1.0f, 1.0f, static_cast<size_t>(batch) * static_cast<size_t>(n_out));

        q_.memcpy(out_stage.data(), impl_->out_dev.get(), out.data.size() * sizeof(float));
        if (dev_prof_on) dev_b1 = q_.ext_oneapi_submit_barrier();    // end after final D2H is queued on the queue
        q_.wait_and_throw();
        check_async("audio VAE decode");
        if (dev_prof_on) {
            double ms = 0.0;
            try {
                const uint64_t ta = dev_b0->get_profiling_info<sycl::info::event_profiling::command_start>();
                const uint64_t tb = dev_b1->get_profiling_info<sycl::info::event_profiling::command_end>();
                if (tb >= ta) ms = static_cast<double>(tb - ta) * 1e-6;
            } catch (...) {}
            minimax_h3_audio_vae_dev_prof_add(ms);
        }
    } catch (...) {
        quarantined_ = true;
        throw;
    }
    std::copy_n(out_stage.data(), out.data.size(), out.data.data());
    return out;
}

sycl::queue make_minimax_h3_audio_vae_queue(const sycl::device& device, const std::shared_ptr<ltx25::AsyncErrorLatch>& latch) {
    audio_vae_detail::check(latch != nullptr, "audio VAE queue needs a non-null AsyncErrorLatch");
    const sycl::async_handler handler = ltx25::make_ltx25_async_handler(latch);
    const sycl::context context(device, handler);
    const sycl::property_list props = h3_avae_prof_on()
        ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
        : sycl::property_list{sycl::property::queue::in_order{}};
    return sycl::queue(context, device, handler, props);
}

std::unique_ptr<MiniMaxH3AudioVaeRunner> make_minimax_h3_audio_vae_runner(const sycl::queue& queue,
                                                                         const std::string& safetensors_path,
                                                                         const MiniMaxH3AudioVaeConfig& config, int max_audio_frames,
                                                                         int max_batch, const MiniMaxH3AudioVaeOptions& options) {
    return std::make_unique<MiniMaxH3AudioVaeRunner>(queue, safetensors_path, config, max_audio_frames, max_batch, options);
}

} // namespace b70::minimax_h3

#endif // B70_SHARED_HOST_ONLY
