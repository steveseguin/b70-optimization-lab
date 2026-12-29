#pragma once

// Qwen3.5-family decode, short verify and accepted-prefix replay. One work-group
// owns a V head's recurrent matrix. Q/K heads are replicated on each TP rank.
#include "ggml_types.hpp"
#include "prof_hook.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cmath>
#include <limits>

namespace b70::qwen35_gdn {

struct Args {
    int S{}, hk{}, hv{}, hv_total{}, hv_offset{};
    float eps{};
    const float *qkv{}, *conv_w{}, *z{}, *norm{};
    float *conv_state{}, *ssm_state{}, *out{};
    uint32_t* qk_arrive{};
    size_t qk_arrive_count{};

    // Forward uses raw projection outputs, replay uses saved g and beta.
    const float *alpha{}, *beta{}, *dt_bias{}, *ssm_a{};
    float *save_g{}, *save_beta{};

    // Optional inline raw Q8_0 projections of x (one distinct matrix per gate).
    const uint8_t *w_alpha{}, *w_beta{};
    const float* x{};
    int width{};

    // Fused verify reads the committed state and writes its alternate buffers.
    // A null input selects the corresponding in-place state.
    const float *conv_state_in{}, *ssm_state_in{};
};

inline bool eligible(const sycl::queue& q, int S, int hk, int hv, int hv_total, int hv_offset, int M) {
    return q.is_in_order() && S == 128 && hk > 0 && hv > 0 && hv_total >= hv && hv_total % hk == 0 &&
           hv_offset >= 0 && hv_offset <= hv_total - hv && M >= 1 && M <= 5 &&
           (2LL * hk + hv) * S <= std::numeric_limits<int>::max();
}

// Exactly the 16-subgroup small-N path in launch_gemv_kpar, for M <= 5.
inline bool can_project(uint32_t alpha_type, uint32_t beta_type, int hv, int width) {
    return alpha_type == GGML_Q8_0 && beta_type == GGML_Q8_0 && hv > 0 && hv <= 128 &&
           width >= 512 && width % 32 == 0;
}

template<int M, bool Replay>
struct Qwen35GdnFusedKernel {
    static constexpr int S = 128;
    static constexpr int SG = 16;
    static constexpr int WG = 1024;

    struct Local {
        float q[M][S], k[M][S], v[M][S];
        float output[Replay ? 1 : M][Replay ? 1 : S];
        float partial[2][Replay ? 1 : M][Replay ? 1 : SG];
        float decay[M], beta[M];
        uint32_t last;
    };
    Args a;
    float q_scale;
    sycl::local_accessor<Local, 1> shared;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }

    // The unfused head kernels accumulate eight squares per lane in ascending
    // column order, then perform exactly one SIMD16 reduction.
    static float sum_squares(sycl::sub_group sg, const float* row, int lane) {
        float sum = 0.0f;
        for (int i = lane; i < S; i += SG) sum += row[i] * row[i];
        return sycl::reduce_over_group(sg, sum, sycl::plus<float>());
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tid = sg_id * SG + lane;
        const int h = static_cast<int>(it.get_group(0));
        const int key = static_cast<int>((static_cast<unsigned>(a.hv_offset) + h) % a.hk);
        const int conv_dim = (2 * a.hk + a.hv) * S;
        const int qk_channel = ((tid < S ? 0 : a.hk) + key) * S + tid % S;
        const float* conv_src = a.conv_state_in ? a.conv_state_in : a.conv_state;

        // V sharding can leave some replicated Q/K heads without a local V
        // reader. Their history is still part of snapshots and prefix restores.
        if (h >= a.hv) {
            if (tid < 2 * S) {
                const float* st_src = conv_src + size_t(qk_channel) * 3;
                float s0 = st_src[0], s1 = st_src[1], s2 = st_src[2];
                for (int m = 0; m < M; ++m) {
                    s0 = s1;
                    s1 = s2;
                    s2 = a.qkv[size_t(m) * conv_dim + qk_channel];
                }
                float* st_dst = a.conv_state + size_t(qk_channel) * 3;
                st_dst[0] = s0; st_dst[1] = s1; st_dst[2] = s2;
            }
            return;
        }

        auto& s = shared[0];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        if (tid < 3 * S) {
            const int c = tid < 2 * S ? qk_channel : (2 * a.hk + h) * S + tid % S;
            const float* st_src = conv_src + size_t(c) * 3;
            const float* w = a.conv_w + size_t(c) * 4;
            s0 = st_src[0]; s1 = st_src[1]; s2 = st_src[2];
            for (int m = 0; m < M; ++m) {
                const float cur = a.qkv[size_t(m) * conv_dim + c];
                const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + cur * w[3];
                const float act = y / (1.0f + sycl::exp(-y));
                if (tid < S) {
                    if constexpr (!Replay) s.q[m][tid] = act;
                } else if (tid < 2 * S) {
                    s.k[m][tid - S] = act;
                } else {
                    s.v[m][tid - 2 * S] = act;
                }
                s0 = s1; s1 = s2; s2 = cur;
            }
            if (tid >= 2 * S) {
                float* st_dst = a.conv_state + size_t(c) * 3;
                st_dst[0] = s0; st_dst[1] = s1; st_dst[2] = s2;
            }
        } else if constexpr (!Replay) {
            if (a.w_alpha && sg_id < 56) {
                // SG 24..39 and 40..55 use the baseline's strided block
                // ownership, MAC helper, and two-stage SIMD16 reductions.
                const int proj = (sg_id - 24) / SG;
                const int part = (sg_id - 24) % SG;
                const int blocks = a.width / 32;
                const auto* row = (proj == 0 ? a.w_alpha : a.w_beta) + size_t(h) * blocks * 34;
                float acc[M]{};
                // gemv_kpar_accum_row_q8_0: 34-byte blocks, with the scale
                // applied after the two products have been added.
                for (int b = part; b < blocks; b += SG) {
                    const uint8_t* block = row + size_t(b) * 34;
                    const float d = f16_bits_to_f32(rd_u16(block));
                    const auto* qs = reinterpret_cast<const int8_t*>(block + 2);
                    for (int m = 0; m < M; ++m) {
                        const float* x = a.x + size_t(m) * a.width + b * 32 + lane;
                        acc[m] = mac(acc[m], d, float(qs[lane]) * x[0] + float(qs[lane + SG]) * x[SG]);
                    }
                }
                for (int m = 0; m < M; ++m) {
                    const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                    if (lane == 0) s.partial[proj][m][part] = sum;
                }
            }
        }

        // Elect the last reader only after every lane has consumed the old
        // Q/K taps. The acquire/release chain and both global fences order the
        // elected group's stores after those reads across all reader groups.
        it.barrier(sycl::access::fence_space::global_and_local);
        const int readers = 1 + (a.hv - 1 - h % a.hk) / a.hk;
        using Counter = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel,
            sycl::memory_scope::device, sycl::access::address_space::global_space>;
        if (tid == 0) {
            s.last = readers == 1 || Counter(a.qk_arrive[key]).fetch_add(1u) == uint32_t(readers - 1);
        }

        if (sg_id < 2 * M) {
            const int m = sg_id % M;
            if (!Replay || sg_id >= M) {
                float* row = sg_id < M ? s.q[m] : s.k[m];
                const float inv = sycl::rsqrt(sum_squares(sg, row, lane) + a.eps);
                for (int i = lane; i < S; i += SG) row[i] *= inv;
            }
        }
        if (sg_id >= 2 * M && sg_id < 3 * M) {
            const int m = sg_id - 2 * M;
            const size_t idx = size_t(m) * a.hv + h;
            float g, beta;
            if constexpr (Replay) {
                g = a.alpha[idx];
                beta = a.beta[idx];
            } else {
                float alpha_raw, beta_raw;
                if (a.w_alpha) {
                    alpha_raw = sycl::reduce_over_group(sg, s.partial[0][m][lane], sycl::plus<float>()) + 0.0f;
                    beta_raw = sycl::reduce_over_group(sg, s.partial[1][m][lane], sycl::plus<float>()) + 0.0f;
                } else {
                    alpha_raw = a.alpha[idx];
                    beta_raw = a.beta[idx];
                }
                const float biased = alpha_raw + a.dt_bias[h];
                g = ((biased > 20.0f) ? biased : sycl::log1p(sycl::exp(biased))) * a.ssm_a[h];
                beta = 1.0f / (1.0f + sycl::exp(-beta_raw));
                if (lane == 0 && a.save_g) { a.save_g[idx] = g; a.save_beta[idx] = beta; }
            }
            if (lane == 0) { s.decay[m] = sycl::exp(g); s.beta[m] = beta; }
        }

        it.barrier(sycl::access::fence_space::global_and_local);
        if (tid < 2 * S && s.last) {
            float* st = a.conv_state + size_t(qk_channel) * 3;
            st[0] = s0; st[1] = s1; st[2] = s2;
            if (tid == 0 && readers > 1)
                Counter(a.qk_arrive[key]).store(0u, sycl::memory_order::relaxed);
        }
        const float* ssm_src = a.ssm_state_in ? a.ssm_state_in : a.ssm_state;
        for (int j = sg_id; j < S; j += WG / SG) {
            const size_t offset = (size_t(h) * S + j) * S;
            const float* row_src = ssm_src + offset;
            float state[S / SG];
            for (int p = 0; p < S / SG; ++p) state[p] = row_src[lane + p * SG];
            for (int m = 0; m < M; ++m) {
                float dot_k = 0.0f;
                for (int p = 0; p < S / SG; ++p) {
                    state[p] *= s.decay[m];
                    dot_k += state[p] * s.k[m][lane + p * SG];
                }
                const float pred = sycl::reduce_over_group(sg, dot_k, sycl::plus<float>());
                const float delta = (s.v[m][j] - pred) * s.beta[m];
                float dot_q = 0.0f;
                for (int p = 0; p < S / SG; ++p) {
                    state[p] += delta * s.k[m][lane + p * SG];
                    if constexpr (!Replay) dot_q += state[p] * s.q[m][lane + p * SG];
                }
                if constexpr (!Replay) {
                    const float o = sycl::reduce_over_group(sg, dot_q, sycl::plus<float>()) * q_scale;
                    if (lane == 0) s.output[m][j] = o;
                }
            }
            float* row_dst = a.ssm_state + offset;
            for (int p = 0; p < S / SG; ++p) row_dst[lane + p * SG] = state[p];
        }
        if constexpr (!Replay) {
            it.barrier(sycl::access::fence_space::local_space);
            if (sg_id < M) {
                const float* row = s.output[sg_id];
                const float inv = sycl::rsqrt(sum_squares(sg, row, lane) / float(S) + a.eps);
                const size_t base = (size_t(sg_id) * a.hv + h) * S;
                for (int i = lane; i < S; i += SG) {
                    const float z = a.z[base + i];
                    a.out[base + i] = row[i] * inv * a.norm[i] * (z / (1.0f + sycl::exp(-z)));
                }
            }
        }
    }
};

template<int M, bool Replay>
inline void submit(sycl::queue& q, const Args& a, ProfEmitFn emit = nullptr) {
    using Kernel = Qwen35GdnFusedKernel<M, Replay>;
    const size_t groups = static_cast<size_t>(std::max(a.hk, a.hv));
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(a.S));
    const sycl::event ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<typename Kernel::Local, 1> shared(1, h);
        h.parallel_for(sycl::nd_range<1>(groups * Kernel::WG, Kernel::WG), Kernel{a, q_scale, shared});
    });
    (void)(emit ? emit(ev) : ev);
}

inline void launch(sycl::queue& q, const Args& a, int M, bool replay, ProfEmitFn emit = nullptr) {
    if (!eligible(q, a.S, a.hk, a.hv, a.hv_total, a.hv_offset, M) ||
        !a.qkv || !a.conv_w || !a.conv_state || !a.ssm_state || !a.qk_arrive || a.qk_arrive_count < size_t(a.hk))
        throw std::invalid_argument("Qwen35 fused GDN requires an in-order queue, valid head geometry and state");
    if (!replay && (!a.out || !a.z || !a.norm || !a.dt_bias || !a.ssm_a || bool(a.save_g) != bool(a.save_beta)))
        throw std::invalid_argument("Qwen35 fused GDN missing gate or output buffer");
    if (!replay && (a.w_alpha || a.w_beta)) {
        if (!a.w_alpha || !a.w_beta || !a.x || !can_project(GGML_Q8_0, GGML_Q8_0, a.hv, a.width))
            throw std::invalid_argument("Qwen35 fused GDN invalid Q8_0 projection");
    } else if (!a.alpha || !a.beta) {
        throw std::invalid_argument("Qwen35 fused GDN requires both gate inputs");
    }
    auto run = [&]<int Rows>() {
        if (replay) submit<Rows, true>(q, a, emit);
        else        submit<Rows, false>(q, a, emit);
    };
    switch (M) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 5: run.template operator()<5>(); break;
    }
}

} // namespace b70::qwen35_gdn
