// Track 1 GQA split-K NaN-merge GPU regression test (Card 0, decoupled).
//
// Includes ONLY kernels/attention/xe2_gqa_splitk.hpp plus standard/SYCL headers
// (no umbrella headers such as xe2_gemv.hpp / dispatch_m.hpp / device.hpp).
//
// Build command (from repo root):
// icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -fno-fast-math -ffp-contract=off -Iarcane/include -Iarcane/include/runtime -Iarcane/include/kernels/attention arcane/tests/test_gqa_splitk_nan_merge_gpu.cpp -o /tmp/w_bugfix_q35/test_gqa_splitk_nan_merge_gpu
//
// Run on Card 0 (default sycl::gpu_selector_v picks the first GPU; you can also
// pin ONEAPI_DEVICE_SELECTOR=level_zero:0).
//
// IMPORTANT: This test expects the FIXED fail-closed GqaSplitKMergeKernel
// (xe2_gqa_splitk.hpp lines 340-357, 360, 369, 378). Against unfixed HEAD, merge skips splits with
// `!(ms_e > 0.0f)`, which silently drops splits whose K-derived sum_e became NaN
// even after max_s recovered to finite. Against unfixed HEAD this test catches
// that NaN-skip bug and fails loudly (non-zero exit + FAIL lines).

#include "kernels/attention/xe2_gqa_splitk.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kHeads = 8;       // query heads (multiple of NSG=8)
constexpr int kKvHeads = 4;     // GQA = n_heads / n_kv_heads = 2
constexpr int kGqaRatio = kHeads / kKvHeads;
constexpr float kEmptyMsM = -1e38f;
constexpr float kEmptyMsE = 0.0f;

struct Stats {
    size_t checks = 0;
    size_t failures = 0;
    static constexpr size_t kMaxPrinted = 50;

    void expect(bool ok, const std::string& msg) {
        ++checks;
        if (!ok) {
            if (failures < kMaxPrinted) std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
            ++failures;
        }
    }
};

sycl::half half_nan() { return sycl::half(std::numeric_limits<float>::quiet_NaN()); }
sycl::half half_pinf() { return sycl::half(std::numeric_limits<float>::infinity()); }
sycl::half half_ninf() { return sycl::half(-std::numeric_limits<float>::infinity()); }

sycl::half special_half(size_t i) {
    switch (i % 3) {
        case 0:  return half_nan();
        case 1:  return half_pinf();
        default: return half_ninf();
    }
}

float special_float(size_t i) {
    switch (i % 3) {
        case 0:  return std::numeric_limits<float>::quiet_NaN();
        case 1:  return std::numeric_limits<float>::infinity();
        default: return -std::numeric_limits<float>::infinity();
    }
}

template <typename T>
struct DevBuf {
    sycl::queue& q;
    T* p;

    DevBuf(sycl::queue& queue, size_t count) : q(queue), p(nullptr) {
        p = sycl::aligned_alloc_device<T>(64, std::max<size_t>(size_t(1), count), q);
        if (!p) throw std::bad_alloc();
    }
    DevBuf(sycl::queue& queue, const std::vector<T>& host) : DevBuf(queue, host.size()) {
        if (!host.empty()) {
            q.memcpy(p, host.data(), host.size() * sizeof(T)).wait_and_throw();
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (p) {
            q.wait();
            sycl::free(p, q);
        }
    }
};

template <typename T>
std::vector<T> read_device(sycl::queue& q, const T* p, size_t count) {
    std::vector<T> host(count);
    if (count > 0) q.memcpy(host.data(), p, count * sizeof(T)).wait_and_throw();
    return host;
}

// HD-templated buffer container so storage matches the exact head dimension.
template <int HD>
struct KvData {
    int M;
    int pos0;
    int seq_cap;
    float scale;

    std::vector<float> q;
    std::vector<sycl::half> kf16, vf16;
    std::vector<int8_t> kq8, vq8;
    std::vector<sycl::half> ksc, vsc;

    KvData(int m_rows, int pos0_in, int seq_cap_in, uint32_t seed)
        : M(m_rows), pos0(pos0_in), seq_cap(seq_cap_in),
          scale(1.0f / std::sqrt(static_cast<float>(HD))) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        q.resize(size_t(M) * kHeads * HD);
        for (auto& x : q) x = dist(rng);

        const size_t kv_elems = size_t(seq_cap) * kKvHeads * HD;
        const size_t sc_elems = size_t(seq_cap) * kKvHeads * (HD / 32);
        kf16.resize(kv_elems);
        vf16.resize(kv_elems);
        kq8.resize(kv_elems);
        vq8.resize(kv_elems);
        ksc.resize(sc_elems);
        vsc.resize(sc_elems);
        for (size_t i = 0; i < kv_elems; ++i) {
            kf16[i] = sycl::half(dist(rng));
            vf16[i] = sycl::half(dist(rng));
            kq8[i] = static_cast<int8_t>(static_cast<int>(rng() % 61u) - 30);
            vq8[i] = static_cast<int8_t>(static_cast<int>(rng() % 61u) - 30);
        }
        for (size_t i = 0; i < sc_elems; ++i) {
            ksc[i] = sycl::half(0.04f);
            vsc[i] = sycl::half(0.04f);
        }
    }

    void poison_k_at_key(int t, bool q8) {
        if (!q8) {
            for (int kvh = 0; kvh < kKvHeads; ++kvh)
                for (int d = 0; d < HD; ++d)
                    kf16[(size_t(t) * kKvHeads + kvh) * HD + d] = half_nan();
        } else {
            const int hd_blks = HD / 32;
            for (int kvh = 0; kvh < kKvHeads; ++kvh)
                for (int b = 0; b < hd_blks; ++b)
                    ksc[size_t(t) * kKvHeads * hd_blks + kvh * hd_blks + b] = half_nan();
        }
    }

    void poison_v_at_key(int t, bool q8) {
        if (!q8) {
            for (int kvh = 0; kvh < kKvHeads; ++kvh)
                for (int d = 0; d < HD; ++d)
                    vf16[(size_t(t) * kKvHeads + kvh) * HD + d] = half_nan();
        } else {
            const int hd_blks = HD / 32;
            for (int kvh = 0; kvh < kKvHeads; ++kvh)
                for (int b = 0; b < hd_blks; ++b)
                    vsc[size_t(t) * kKvHeads * hd_blks + kvh * hd_blks + b] = half_nan();
        }
    }

    void poison_future_kv(int first_future_t) {
        const int hd_blks = HD / 32;
        for (int t = first_future_t; t < seq_cap; ++t) {
            for (int kvh = 0; kvh < kKvHeads; ++kvh) {
                for (int d = 0; d < HD; ++d) {
                    const size_t idx = (size_t(t) * kKvHeads + kvh) * HD + d;
                    kf16[idx] = special_half(idx);
                    vf16[idx] = special_half(idx + 1);
                    kq8[idx] = (d % 2 == 0) ? int8_t(127) : int8_t(-128);
                    vq8[idx] = (d % 2 == 0) ? int8_t(-128) : int8_t(127);
                }
                for (int b = 0; b < hd_blks; ++b) {
                    const size_t sidx = size_t(t) * kKvHeads * hd_blks + kvh * hd_blks + b;
                    ksc[sidx] = special_half(sidx);
                    vsc[sidx] = special_half(sidx + 2);
                }
            }
        }
    }
};

template <bool Q8_KV, int HD>
struct SplitKRunResult {
    std::vector<float> out;
    std::vector<float> part_ms;
    std::vector<float> part_o;
};

template <bool Q8_KV, int HD>
SplitKRunResult<Q8_KV, HD> run_part_and_merge(
    sycl::queue& q, const KvData<HD>& kv, int n_splits, bool keep_scratch = true) {
    constexpr int NSG = b70::detail::kGqaSplitkNsg; // 8
    constexpr int SG = 16;
    const int M = kv.M;
    const int head_groups = (kHeads + NSG - 1) / NSG;
    const int gqa_ratio = kGqaRatio;
    const int swa_window = 0;

    const size_t out_floats = size_t(M) * kHeads * HD;
    const size_t part_o_floats = out_floats * size_t(n_splits);
    const size_t part_ms_floats = size_t(M) * kHeads * size_t(n_splits) * 2;

    DevBuf<float> d_q(q, kv.q);
    DevBuf<sycl::half> d_kf(q, Q8_KV ? 0 : kv.kf16.size());
    DevBuf<sycl::half> d_vf(q, Q8_KV ? 0 : kv.vf16.size());
    DevBuf<int8_t> d_kq(q, Q8_KV ? kv.kq8.size() : 0);
    DevBuf<int8_t> d_vq(q, Q8_KV ? kv.vq8.size() : 0);
    DevBuf<sycl::half> d_ksc(q, Q8_KV ? kv.ksc.size() : 0);
    DevBuf<sycl::half> d_vsc(q, Q8_KV ? kv.vsc.size() : 0);

    if constexpr (!Q8_KV) {
        q.memcpy(d_kf.p, kv.kf16.data(), kv.kf16.size() * sizeof(sycl::half)).wait_and_throw();
        q.memcpy(d_vf.p, kv.vf16.data(), kv.vf16.size() * sizeof(sycl::half)).wait_and_throw();
    } else {
        q.memcpy(d_kq.p, kv.kq8.data(), kv.kq8.size() * sizeof(int8_t)).wait_and_throw();
        q.memcpy(d_vq.p, kv.vq8.data(), kv.vq8.size() * sizeof(int8_t)).wait_and_throw();
        q.memcpy(d_ksc.p, kv.ksc.data(), kv.ksc.size() * sizeof(sycl::half)).wait_and_throw();
        q.memcpy(d_vsc.p, kv.vsc.data(), kv.vsc.size() * sizeof(sycl::half)).wait_and_throw();
    }

    DevBuf<float> d_part_o(q, part_o_floats);
    DevBuf<float> d_part_ms(q, part_ms_floats);
    DevBuf<float> d_out(q, out_floats);

    // Poison output with a non-finite sentinel before launch so a kernel that
    // fails to write some lane cannot masquerade as a clean finite result.
    std::vector<float> out_init(out_floats, std::numeric_limits<float>::infinity());
    q.memcpy(d_out.p, out_init.data(), out_floats * sizeof(float)).wait_and_throw();

    q.parallel_for(
        sycl::nd_range<1>(size_t(M) * size_t(head_groups) * size_t(n_splits) * NSG * SG, NSG * SG),
        b70::detail::GqaSplitKPartKernel<Q8_KV, HD>{
            d_q.p,
            Q8_KV ? nullptr : d_kf.p,
            Q8_KV ? nullptr : d_vf.p,
            Q8_KV ? d_kq.p : nullptr,
            Q8_KV ? d_ksc.p : nullptr,
            Q8_KV ? d_vq.p : nullptr,
            Q8_KV ? d_vsc.p : nullptr,
            d_part_o.p, d_part_ms.p,
            M, kv.pos0, kHeads, kKvHeads, gqa_ratio, n_splits, swa_window, kv.scale});

    q.parallel_for(
        sycl::nd_range<1>(size_t(M) * size_t(head_groups) * NSG * SG, NSG * SG),
        b70::detail::GqaSplitKMergeKernel<HD>{d_part_o.p, d_part_ms.p, d_out.p, kHeads, n_splits});

    q.wait_and_throw();

    SplitKRunResult<Q8_KV, HD> res;
    res.out = read_device(q, d_out.p, out_floats);
    if (keep_scratch) {
        res.part_ms = read_device(q, d_part_ms.p, part_ms_floats);
        res.part_o = read_device(q, d_part_o.p, part_o_floats);
    }
    return res;
}

template <int HD>
std::vector<float> run_merge_only(sycl::queue& q, const std::vector<float>& part_o,
                                  const std::vector<float>& part_ms,
                                  int M, int n_heads, int n_splits) {
    constexpr int NSG = b70::detail::kGqaSplitkNsg;
    constexpr int SG = 16;
    const int head_groups = (n_heads + NSG - 1) / NSG;
    const size_t out_floats = size_t(M) * size_t(n_heads) * HD;
    DevBuf<float> d_part_o(q, part_o);
    DevBuf<float> d_part_ms(q, part_ms);
    DevBuf<float> d_out(q, out_floats);
    // Prefill output with +Inf sentinel so unwritten lanes cannot pass finite checks.
    std::vector<float> out_init(out_floats, std::numeric_limits<float>::infinity());
    q.memcpy(d_out.p, out_init.data(), out_floats * sizeof(float)).wait_and_throw();
    q.parallel_for(
        sycl::nd_range<1>(size_t(M) * size_t(head_groups) * NSG * SG, NSG * SG),
        b70::detail::GqaSplitKMergeKernel<HD>{d_part_o.p, d_part_ms.p, d_out.p, n_heads, n_splits});
    q.wait_and_throw();
    return read_device(q, d_out.p, out_floats);
}

size_t part_ms_index(int m, int h, int s, int n_splits) {
    return (size_t(m) * kHeads + size_t(h)) * size_t(n_splits) + size_t(s);
}

// Compute the active key index inside a specific split for a row whose total
// active length is `row_len` (`start = 0`). Picks the FIRST key of that split
// so subsequent finite keys recover max_s.
bool split_key_pos(int row_len, int n_heads, int hd, int which, int& sp_out, int& t_out) {
    const int row_splits = b70::detail::gqa_splitk_row_splits(row_len, n_heads, hd);
    if (row_splits <= 0) return false;
    const int row_block = (row_len + row_splits - 1) / row_splits;
    int sp = 0;
    if (which == 1) sp = row_splits / 2;          // middle split
    if (which == 2) sp = row_splits - 1;          // last active split
    const int t = (sp == 0) ? 0 : sp * row_block; // key 0 is t=0 (start of split 0)
    if (t < 0 || t >= row_len) return false;
    // Ensure at least one finite key follows inside the same split.
    const int split_end = std::min(row_len, (sp + 1) * row_block);
    if (t + 1 >= split_end) return false;
    sp_out = sp;
    t_out = t;
    return true;
}

template <bool Q8_KV, int HD>
void run_cases_for_config(sycl::queue& q, Stats& st) {
    const std::string tag = std::string("HD=") + std::to_string(HD) +
                            " Q8_KV=" + (Q8_KV ? "1" : "0");
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // ---------------------------------------------------------------------
    // (a) NaN in K at key 0, middle split, last split (followed by finite keys
    //     so max_s recovers to finite while sum_e stays NaN). Merge must NOT
    //     drop the NaN split: every output element of the affected head is NaN.
    //     Inject into all KV heads so all GQA=2 query heads are affected.
    // ---------------------------------------------------------------------
    {
        constexpr int M = 1;
        constexpr int pos0 = 1023; // row_len = 1024 for m = 0
        constexpr int n_splits = 32;
        const int row_len = pos0 + 1;
        const int row_splits = b70::detail::gqa_splitk_row_splits(row_len, kHeads, HD);
        st.expect(row_splits > 1 && row_splits < n_splits, tag + ": bad row_splits for (a)");

        const char* names[3] = {"key0", "middle_split", "last_split"};
        for (int which = 0; which < 3; ++which) {
            int sp_target = 0, t_inj = 0;
            st.expect(split_key_pos(row_len, kHeads, HD, which, sp_target, t_inj),
                      tag + ": split_key_pos failed");
            KvData<HD> kv(M, pos0, pos0 + M + 512, 1000u + uint32_t(which) * 17u + uint32_t(HD));
            kv.poison_k_at_key(t_inj, Q8_KV);
            const auto res = run_part_and_merge<Q8_KV, HD>(q, kv, n_splits);

            for (int h = 0; h < kHeads; ++h) {
                const size_t pi = part_ms_index(0, h, sp_target, n_splits);
                const float ms_m = res.part_ms[pi * 2];
                const float ms_e = res.part_ms[pi * 2 + 1];
                st.expect(std::isnan(ms_e),
                          tag + " (a) " + names[which] + ": expected sum_e NaN in target split (h=" +
                              std::to_string(h) + ")");
                st.expect(std::isfinite(ms_m),
                          tag + " (a) " + names[which] + ": expected max_s to recover finite (h=" +
                              std::to_string(h) + ")");
            }
            // Confirm empty splits from the part kernel are sentinels {-1e38, 0}.
            const size_t empty_pi = part_ms_index(0, 0, row_splits + 2, n_splits);
            st.expect(res.part_ms[empty_pi * 2] == kEmptyMsM &&
                          res.part_ms[empty_pi * 2 + 1] == kEmptyMsE,
                      tag + " (a): expected empty-split sentinel in part_ms");

            for (int h = 0; h < kHeads; ++h) {
                for (int d = 0; d < HD; ++d) {
                    const size_t oi = (size_t(0) * kHeads + size_t(h)) * HD + d;
                    st.expect(std::isnan(res.out[oi]),
                              tag + " (a) " + names[which] + " K@t=" + std::to_string(t_inj) +
                                  ": out must be NaN but finite/other at h=" + std::to_string(h) +
                                  " d=" + std::to_string(d));
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // (b) NaN in V at key 0, middle split, and last split. ms stays finite and
    //     positive for that split while its partial output accumulator has NaN.
    // ---------------------------------------------------------------------
    {
        constexpr int M = 1;
        constexpr int pos0 = 1023;
        constexpr int n_splits = 32;
        const int row_len = pos0 + 1;

        const char* names[3] = {"key0", "middle_split", "last_split"};
        for (int which = 0; which < 3; ++which) {
            int sp_target = 0, t_inj = 0;
            st.expect(split_key_pos(row_len, kHeads, HD, which, sp_target, t_inj),
                      tag + ": split_key_pos failed for (b)");
            KvData<HD> kv(M, pos0, pos0 + M + 512, 2000u + uint32_t(which) * 19u + uint32_t(HD));
            kv.poison_v_at_key(t_inj, Q8_KV);
            const auto res = run_part_and_merge<Q8_KV, HD>(q, kv, n_splits);

            for (int h = 0; h < kHeads; ++h) {
                const size_t pi = part_ms_index(0, h, sp_target, n_splits);
                const float ms_m = res.part_ms[pi * 2];
                const float ms_e = res.part_ms[pi * 2 + 1];
                st.expect(std::isfinite(ms_m) && std::isfinite(ms_e) && ms_e > 0.0f,
                          tag + " (b) " + names[which] + ": ms expected finite positive");
            }
            for (int d = 0; d < HD; ++d) {
                const size_t po0 = part_ms_index(0, 0, sp_target, n_splits) * HD + d;
                st.expect(std::isnan(res.part_o[po0]),
                          tag + " (b): expected NaN in target split part_o");
            }

            for (int h = 0; h < kHeads; ++h) {
                for (int d = 0; d < HD; ++d) {
                    const size_t oi = (size_t(0) * kHeads + size_t(h)) * HD + d;
                    st.expect(std::isnan(res.out[oi]),
                              tag + " (b) " + names[which] + " V@t=" + std::to_string(t_inj) +
                                  ": out must be NaN at h=" + std::to_string(h) +
                                  " d=" + std::to_string(d));
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // (c) NaN injected in Q for ONE head only: that head's output must be all
    //     NaN and every other head MUST remain 100% finite.
    // ---------------------------------------------------------------------
    for (int h_bad : {0, 3, 7}) {
        constexpr int M = 1;
        constexpr int pos0 = 1023;
        constexpr int n_splits = 32;
        KvData<HD> kv(M, pos0, pos0 + M + 512, 3000u + uint32_t(h_bad) + uint32_t(HD));
        // Poison just one Q element; subgroup dot reduction spreads NaN score.
        kv.q[size_t(h_bad) * HD + 0] = qnan;
        const auto res = run_part_and_merge<Q8_KV, HD>(q, kv, n_splits);

        const int row_splits = b70::detail::gqa_splitk_row_splits(pos0 + 1, kHeads, HD);
        for (int s = 0; s < row_splits; ++s) {
            const size_t pi = part_ms_index(0, h_bad, s, n_splits);
            st.expect(std::isnan(res.part_ms[pi * 2 + 1]),
                      tag + " (c): expected poisoned head sum_e NaN in active split");
        }
        for (int h = 0; h < kHeads; ++h) {
            for (int d = 0; d < HD; ++d) {
                const size_t oi = size_t(h) * HD + d;
                if (h == h_bad) {
                    st.expect(std::isnan(res.out[oi]),
                              tag + " (c): poisoned Q head must be all NaN");
                } else {
                    st.expect(std::isfinite(res.out[oi]),
                              tag + " (c): unpoisoned head must stay finite (h_bad=" +
                                  std::to_string(h_bad) + " other h=" + std::to_string(h) + ")");
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // (d) Direct GqaSplitKMergeKernel<HD> test: part_ms with ms_m=NaN or ms_e=NaN
    //     alongside valid finite splits and empty sentinels {-1e38f, 0.0f}.
    //     EVERY output element of the affected head MUST be std::isnan.
    // ---------------------------------------------------------------------
    {
        constexpr int M = 2;
        constexpr int n_splits = 8;
        const size_t part_o_floats = size_t(M) * kHeads * n_splits * HD;
        std::vector<float> base_part_o(part_o_floats);
        for (size_t i = 0; i < part_o_floats; ++i) {
            base_part_o[i] = 0.125f * static_cast<float>(int(i % 61u) - 30);
        }
        std::vector<float> base_ms(size_t(M) * kHeads * n_splits * 2);
        const float finite_m[4] = {-2.0f, -0.5f, 1.0f, 0.25f};
        const float finite_e[4] = {4.0f, 8.0f, 2.0f, 6.0f};
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < kHeads; ++h) {
                for (int s = 0; s < n_splits; ++s) {
                    const size_t idx = (size_t(m) * kHeads + size_t(h)) * n_splits + s;
                    if (s < 4) {
                        base_ms[idx * 2] = finite_m[s] + 0.03f * float(h);
                        base_ms[idx * 2 + 1] = finite_e[s];
                    } else {
                        base_ms[idx * 2] = kEmptyMsM;
                        base_ms[idx * 2 + 1] = kEmptyMsE;
                    }
                }
            }
        }

        for (int h_bad : {2, 5}) {
            for (int mode = 0; mode < 3; ++mode) { // 0: ms_m=NaN(active), 1: ms_e=NaN, 2: ms_m=NaN on empty(se=0)
                std::vector<float> ms = base_ms;
                for (int m = 0; m < M; ++m) {
                    const size_t idx = (size_t(m) * kHeads + size_t(h_bad)) * n_splits +
                                       (mode == 0 ? 1 : (mode == 1 ? 2 : 5));
                    if (mode == 0 || mode == 2) ms[idx * 2] = qnan;
                    else ms[idx * 2 + 1] = qnan;
                }
                const auto out = run_merge_only<HD>(q, base_part_o, ms, M, kHeads, n_splits);
                for (int m = 0; m < M; ++m) {
                    for (int h = 0; h < kHeads; ++h) {
                        for (int d = 0; d < HD; ++d) {
                            const size_t oi = (size_t(m) * kHeads + size_t(h)) * HD + d;
                            if (h == h_bad) {
                                st.expect(std::isnan(out[oi]),
                                          tag + " (d): affected head output must be all NaN (mode=" +
                                              std::to_string(mode) + " h_bad=" + std::to_string(h_bad) +
                                              " d=" + std::to_string(d) + ")");
                            } else {
                                st.expect(std::isfinite(out[oi]),
                                          tag + " (d): unaffected head output must stay finite");
                            }
                        }
                    }
                }
            }
        }

        // (d2) All-empty splits must produce all-zero finite output (overwriting +Inf sentinel).
        {
            std::vector<float> empty_ms(size_t(M) * kHeads * n_splits * 2);
            for (size_t i = 0; i < size_t(M) * kHeads * n_splits; ++i) {
                empty_ms[i * 2] = kEmptyMsM;
                empty_ms[i * 2 + 1] = kEmptyMsE;
            }
            const auto out_empty = run_merge_only<HD>(q, base_part_o, empty_ms, M, kHeads, n_splits);
            bool all_zero = true;
            for (float v : out_empty) if (!(v == 0.0f && std::isfinite(v))) all_zero = false;
            st.expect(all_zero, tag + " (d2): all-empty splits must write exact 0.0f to every lane");
        }

        // -----------------------------------------------------------------
        // (e2) Direct merge control: finite splits + empty sentinels, with
        //      NaN/+-Inf poisoned part_o in the EMPTY sentinel slots. Output
        //      must be 100% finite, match independent FP64 host reference, and
        //      be bit-exact (memcmp == 0) vs clean part_o.
        // -----------------------------------------------------------------
        {
            std::vector<float> dirty_part_o = base_part_o;
            for (int m = 0; m < M; ++m) {
                for (int h = 0; h < kHeads; ++h) {
                    for (int s = 4; s < n_splits; ++s) {
                        const size_t base = (size_t(m) * kHeads + h) * size_t(n_splits) * HD +
                                            size_t(s) * HD;
                        for (int d = 0; d < HD; ++d) dirty_part_o[base + d] = special_float(size_t(d));
                    }
                }
            }
            const auto clean_out = run_merge_only<HD>(q, base_part_o, base_ms, M, kHeads, n_splits);
            const auto dirty_out = run_merge_only<HD>(q, dirty_part_o, base_ms, M, kHeads, n_splits);
            bool all_finite = true;
            for (float v : dirty_out) {
                if (!std::isfinite(v)) { all_finite = false; break; }
            }
            st.expect(all_finite, tag + " (e2): sentinel control output must be 100% finite");
            // Independent CPU FP64 reference so unwritten lanes cannot pass via identical memcmp.
            double max_err = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int h = 0; h < kHeads; ++h) {
                    const size_t hidx = size_t(m) * kHeads + size_t(h);
                    double gmax = -1e300;
                    for (int s = 0; s < 4; ++s)
                        gmax = std::max(gmax, double(base_ms[(hidx * n_splits + s) * 2]));
                    double gsum = 0.0;
                    for (int s = 0; s < 4; ++s)
                        gsum += double(base_ms[(hidx * n_splits + s) * 2 + 1]) *
                                std::exp(double(base_ms[(hidx * n_splits + s) * 2]) - gmax);
                    for (int d = 0; d < HD; ++d) {
                        double acc = 0.0;
                        for (int s = 0; s < 4; ++s)
                            acc += double(base_part_o[(hidx * n_splits + s) * HD + d]) *
                                   std::exp(double(base_ms[(hidx * n_splits + s) * 2]) - gmax);
                        max_err = std::max(max_err, std::abs(double(clean_out[hidx * HD + d]) - acc / gsum));
                    }
                }
            }
            st.expect(max_err < 1e-5, tag + " (e2): matches independent FP64 host reference");
            st.expect(std::memcmp(clean_out.data(), dirty_out.data(),
                                  clean_out.size() * sizeof(float)) == 0,
                      tag + " (e2): sentinel control output must be bit-exact memcmp==0");
        }
    }

    // ---------------------------------------------------------------------
    // (e) Full Part+Merge control: valid finite active splits + empty sentinel
    //     splits produced by the part kernel + poisoned future KV
    //     (t >= pos0 + M set to NaN / +-Inf). Must be 100% finite and bit-exact
    //     (memcmp == 0) vs an independent unpoisoned run.
    // ---------------------------------------------------------------------
    {
        constexpr int M = 4;
        constexpr int pos0 = 1023;
        constexpr int seq_cap = 1536; // 509 poisoned future keys in [1027, 1536)
        constexpr int n_splits = 32;

        KvData<HD> clean_kv(M, pos0, seq_cap, 4000u + uint32_t(HD) + (Q8_KV ? 99u : 0u));
        const auto clean = run_part_and_merge<Q8_KV, HD>(q, clean_kv, n_splits, true);

        bool clean_finite = true;
        for (float v : clean.out) {
            if (!std::isfinite(v)) { clean_finite = false; break; }
        }
        st.expect(clean_finite, tag + " (e): clean control output must be 100% finite");

        const int max_row_len = pos0 + M; // largest row_len = end for m = M-1
        const int max_row_splits = b70::detail::gqa_splitk_row_splits(max_row_len, kHeads, HD);
        st.expect(max_row_splits > 0 && max_row_splits < n_splits, tag + " (e): bad row_splits");
        bool sentinel_seen = false;
        for (int h = 0; h < kHeads; ++h) {
            const size_t pi = part_ms_index(0, h, max_row_splits, n_splits);
            if (clean.part_ms[pi * 2] == kEmptyMsM && clean.part_ms[pi * 2 + 1] == kEmptyMsE)
                sentinel_seen = true;
        }
        st.expect(sentinel_seen, tag + " (e): expected empty sentinel splits in part_ms");

        KvData<HD> dirty_kv = clean_kv;
        dirty_kv.poison_future_kv(pos0 + M); // poison t >= pos0 + M only
        const auto dirty = run_part_and_merge<Q8_KV, HD>(q, dirty_kv, n_splits, false);

        bool dirty_finite = true;
        for (float v : dirty.out) {
            if (!std::isfinite(v)) { dirty_finite = false; break; }
        }
        st.expect(dirty_finite, tag + " (e): future-KV-poisoned output must be 100% finite");
        st.expect(dirty.out.size() == clean.out.size() &&
                      std::memcmp(clean.out.data(), dirty.out.data(),
                                  clean.out.size() * sizeof(float)) == 0,
                  tag + " (e): future-KV-poisoned output must be bit-exact memcmp==0");
    }
}

void run_valid_inf_and_expired_swa_cases(sycl::queue& q, Stats& st) {
    // (f) Explicit valid +/-Inf K score poison + expired-SWA-boundary immunity via production launcher.
    constexpr int H = 16, KVH = 4, HD = 256, P = 512, SWA = 128;
    constexpr size_t CAP = 8u * 1024u * 1024u / sizeof(float);
    const size_t kv_n = size_t(P + 4) * KVH * HD;
    std::vector<sycl::half> hk(kv_n, sycl::half(0.05f)), hv(kv_n, sycl::half(0.25f));
    std::vector<float> hq(size_t(H) * HD, 0.0f);
    for (int h = 0; h < H; ++h) hq[h * HD] = 1.0f;

    DevBuf<sycl::half> dk(q, kv_n), dv(q, kv_n);
    DevBuf<float> dq(q, hq.size()), dscr(q, CAP), dout(q, size_t(H) * HD);
    const std::vector<float> inf_sent(size_t(H) * HD, std::numeric_limits<float>::infinity());
    auto run_f16 = [&](int swa) -> std::vector<float> {
        q.memcpy(dout.p, inf_sent.data(), inf_sent.size() * 4).wait_and_throw();
        const bool ok = b70::launch_gqa_splitk_if_applicable<false>(
            q, dq.p, dk.p, dv.p, nullptr, nullptr, nullptr, nullptr,
            dout.p, 1, P, H, KVH, HD, 1.0f, swa, dscr.p, CAP, true, nullptr, false, false);
        st.expect(ok, "(f): launch_gqa_splitk_if_applicable returned false");
        q.wait_and_throw();
        std::vector<float> out(size_t(H) * HD);
        q.memcpy(out.data(), dout.p, out.size() * 4).wait_and_throw();
        return out;
    };

    q.memcpy(dq.p, hq.data(), hq.size() * 4).wait_and_throw();
    q.memcpy(dv.p, hv.data(), kv_n * 2).wait_and_throw();

    // Clean baseline with SWA=128 (active window: [P+1-128, P+1) = [385, 513)).
    q.memcpy(dk.p, hk.data(), kv_n * 2).wait_and_throw();
    const auto clean_swa = run_f16(SWA);
    {
        bool clean_ok = true;
        for (float v : clean_swa) {
            if (!std::isfinite(v) || std::fabs(v - 0.25f) > 1e-5f) { clean_ok = false; break; }
        }
        st.expect(clean_ok, "(f) clean_swa must be 100% finite and equal constant V=0.25f");
    }

    // 1. Valid +Inf score at active key t=400 (kv head 0): V0 computes the exact mathematical
    //    softmax limit (weight 1.0 on t=400, 0.0 on finite peers) -> affected heads [0, 4) equal
    //    V[t=400] = 0.25f; unaffected heads [4, 16) stay 0.25f and 100% finite (zero NaN/Inf).
    //    Also verify with distinct V[t=400] = 0.75f to prove the +Inf key truly dominated!
    {
        auto hk_p = hk, hv_p = hv;
        hk_p[size_t(400) * KVH * HD] = sycl::half(std::numeric_limits<float>::infinity());
        for (int d = 0; d < HD; ++d) hv_p[size_t(400) * KVH * HD + d] = sycl::half(0.75f);
        q.memcpy(dk.p, hk_p.data(), kv_n * 2).wait_and_throw();
        q.memcpy(dv.p, hv_p.data(), kv_n * 2).wait_and_throw();
        const auto out = run_f16(0);
        for (int h = 0; h < H; ++h) {
            bool ok_h = true;
            const float expected = (h < 4) ? 0.75f : 0.25f;
            for (int d = 0; d < HD; ++d) {
                const float v = out[h * HD + d];
                if (!std::isfinite(v) || std::fabs(v - expected) > 1e-5f) { ok_h = false; break; }
            }
            st.expect(ok_h, "(f) valid +Inf K score exact softmax limit h=" + std::to_string(h));
        }
        q.memcpy(dv.p, hv.data(), kv_n * 2).wait_and_throw();
    }

    // 1b. Two valid +Inf keys at t=400 and t=100 (different splits!) -> exact average (0.75 + 0.50)/2 = 0.625f.
    {
        auto hk_p = hk, hv_p = hv;
        hk_p[size_t(100) * KVH * HD] = sycl::half(std::numeric_limits<float>::infinity());
        hk_p[size_t(400) * KVH * HD] = sycl::half(std::numeric_limits<float>::infinity());
        for (int d = 0; d < HD; ++d) {
            hv_p[size_t(100) * KVH * HD + d] = sycl::half(0.50f);
            hv_p[size_t(400) * KVH * HD + d] = sycl::half(0.75f);
        }
        q.memcpy(dk.p, hk_p.data(), kv_n * 2).wait_and_throw();
        q.memcpy(dv.p, hv_p.data(), kv_n * 2).wait_and_throw();
        const auto out = run_f16(0);
        for (int h = 0; h < H; ++h) {
            bool ok_h = true;
            const float expected = (h < 4) ? 0.625f : 0.25f;
            for (int d = 0; d < HD; ++d) {
                const float v = out[h * HD + d];
                if (!std::isfinite(v) || std::fabs(v - expected) > 1e-5f) { ok_h = false; break; }
            }
            st.expect(ok_h, "(f) two-split +Inf K score exact average h=" + std::to_string(h));
        }
        q.memcpy(dv.p, hv.data(), kv_n * 2).wait_and_throw();
    }

    // 2. Valid -Inf score at active key t=400 (with other finite keys present) -> stays 100% finite!
    {
        auto hk_n = hk;
        hk_n[size_t(400) * KVH * HD] = sycl::half(-std::numeric_limits<float>::infinity());
        q.memcpy(dk.p, hk_n.data(), kv_n * 2).wait_and_throw();
        const auto out = run_f16(0);
        for (int h = 0; h < H; ++h) {
            bool all_fin = true;
            for (int d = 0; d < HD; ++d) if (!std::isfinite(out[h * HD + d])) { all_fin = false; break; }
            st.expect(all_fin, "(f) valid -Inf K score with finite peers stays 100% finite h=" + std::to_string(h));
        }
    }

    // 3. Expired SWA boundary: poison K and V at t=384 (last expired key just before start=385!)
    //    with NaN/+Inf/-Inf -> MUST match clean_swa bit-exact (memcmp == 0)!
    {
        auto hk_e = hk, hv_e = hv;
        for (int d = 0; d < HD; ++d) {
            hk_e[size_t(384) * KVH * HD + d] = (d % 3 == 0) ? half_nan()
                : ((d % 3 == 1) ? sycl::half(std::numeric_limits<float>::infinity())
                                : sycl::half(-std::numeric_limits<float>::infinity()));
            hv_e[size_t(384) * KVH * HD + d] = half_nan();
        }
        q.memcpy(dk.p, hk_e.data(), kv_n * 2).wait_and_throw();
        q.memcpy(dv.p, hv_e.data(), kv_n * 2).wait_and_throw();
        const auto out = run_f16(SWA);
        st.expect(out.size() == clean_swa.size() &&
                      std::memcmp(out.data(), clean_swa.data(), out.size() * 4) == 0,
                  "(f) expired SWA boundary t=384 (NaN/+Inf/-Inf) is bit-exact immune");
    }
}

} // namespace

int main() {
    try {
        // Card 0: default GPU selector with an in-order queue (matching the
        // launcher's in-order stream requirement).
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::fprintf(stderr, "GQA split-K NaN merge test device: %s\n",
                     q.get_device().get_info<sycl::info::device::name>().c_str());

        Stats st;
        run_cases_for_config<false, 128>(q, st);
        run_cases_for_config<true,  128>(q, st);
        run_cases_for_config<false, 256>(q, st);
        run_cases_for_config<true,  256>(q, st);
        run_cases_for_config<false, 512>(q, st);
        run_cases_for_config<true,  512>(q, st);
        run_valid_inf_and_expired_swa_cases(q, st);

        if (st.failures != 0) {
            std::printf("GQA_SPLITK_NAN_MERGE_GPU FAIL checks=%zu failures=%zu\n",
                        st.checks, st.failures);
            return 1;
        }
        std::printf("GQA_SPLITK_NAN_MERGE_GPU PASS checks=%zu failures=0\n", st.checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "GQA_SPLITK_NAN_MERGE_GPU EXCEPTION: %s\n", e.what());
        std::printf("GQA_SPLITK_NAN_MERGE_GPU FAIL checks=0 failures=1\n");
        return 1;
    }
}
