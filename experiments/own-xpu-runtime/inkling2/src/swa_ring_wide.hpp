// swa_ring_wide.hpp: the kernels of the tight windowed-application ring (swa_ring_plan.hpp) for wide multi-slot serving
// (INK_WIDE_MULTI, Phase 1B). Nothing here is used by ink_run; engine.hpp, fused.hpp and attn_tiles.hpp are unchanged.
//  - stage_gather_swa / stage_commit_swa: a prompt step of one slot's windowed application runs the production prep and
//    attention kernels on the shared 2,048-position staging ring (PrepArgs Kc / Vc = the staging ring, vld 2,048, km
//    2,047): gather [read_lo(pos0), pos0) from the slot's tight ring before attn_prep, commit [pos0, E) back after the
//    attention (plan_swa_stage). The words move as their object representation (swa9::move_words: std::memcpy of 32 or
//    2 bytes): bit copies of every FP16 pattern. Buffer contract (swa_ring_plan.hpp; stage_copy checks alignment,
//    disjoint ranges and the in-order queue): separate 32-byte aligned allocations, one in-order queue.
//  - attn_prep_ring9: decode rows (or a one-token step) store into tight rings with attn_prep itself (its only use of a
//    row's position is the cache slot, so rows whose pos is the slot and km = all ones store at ring_slot_mod9).
//  - attn_win_fused_ring9: decode attention on tight rings, attn_win_fused_ad with Ring9Addr. attn_win_fused_ad is
//    fused.hpp's attn_win_fused with its four "x & km" cache addresses written "ad(x)" and nothing else changed (the
//    host test test_swa_ring rebuilds it from fused.hpp and compares the text), so with MaskAddr{km} it is
//    attn_win_fused and with Ring9Addr every value is the same as on the incumbent ring holding the same words.
//  The attention wrappers refuse positions above swa9::MAX_ATTN_POS: the inherited kernels' position arithmetic is
//  signed int (swa_ring_plan.hpp, integer range).
#pragma once
#include "fused.hpp"
#include "swa_ring_plan.hpp"
#include <cstdint>
#include <type_traits>

namespace ink::fz {

// the moves of swa9::copy_item for every item of a span, one launch (K rows and transposed-V groups of 16 halves). A
// ring of R positions is K [R][kd] and transposed V [kd][R] (vld = R): svld / dvld are the source's and the destination's
// R. Refused: shapes copy_item does not cover, an out-of-order queue (the staged step's four launches must run in order),
// ring bases that are not 32-byte aligned (move_words' whole moves), and destination rings that share a byte with each
// other or with a source ring (separate allocations; aliasing would let one work-item overwrite a word another reads)
template <class SA, class DA>
inline sycl::event stage_copy(sycl::queue &q, const sycl::half *Ks, const sycl::half *Vs, SA sa, int svld, sycl::half *Kd,
                              sycl::half *Vd, DA da, int dvld, swa9::Span s, int kd) {
    static_assert(sizeof(sycl::half) == 2 && std::is_trivially_copyable_v<sycl::half>, "stage_copy: 16-bit FP16 words");
    if (kd < swa9::VEC || kd % swa9::VEC || svld < swa9::VEC || svld % swa9::VEC || dvld < swa9::VEC || dvld % swa9::VEC || s.lo < 0 ||
        s.hi < s.lo)
        throw std::runtime_error("stage_copy: unsupported shape");
    if (!q.is_in_order()) throw std::runtime_error("stage_copy: needs an in-order queue (gather, prep, attention, commit in order)");
    if (!swa9::aligned32(Ks) || !swa9::aligned32(Vs) || !swa9::aligned32(Kd) || !swa9::aligned32(Vd))
        throw std::runtime_error("stage_copy: ring bases must be 32-byte aligned");
    if (!swa9::disjoint_rings(Ks, Vs, (size_t)svld * kd * sizeof(sycl::half), Kd, Vd, (size_t)dvld * kd * sizeof(sycl::half)))
        throw std::runtime_error("stage_copy: a destination ring overlaps a source ring or the other destination (separate allocations)");
    const swa9::CopyGeom g = swa9::copy_geom(s, kd);
    if (g.items() == 0) return sycl::event();
    return q.parallel_for(sycl::range<1>((size_t)g.items()), [=](sycl::id<1> id) {
        swa9::copy_item((long)id[0], g, sa, svld, da, dvld, [&](bool v, size_t so, size_t dof, int, bool whole) {
            swa9::move_words((v ? Vd : Kd) + dof, (v ? Vs : Ks) + so, whole);
        });
    });
}
// before a prompt step [pos0, pos0 + ntok) of a slot's windowed application: its window from the slot's tight ring
// (Kt [RING][kd], Vt [kd][RING]) into the staging ring (Ks [STAGE][kd], Vs [kd][STAGE])
inline sycl::event stage_gather_swa(sycl::queue &q, const sycl::half *Kt, const sycl::half *Vt, sycl::half *Ks, sycl::half *Vs,
                                    int kd, int pos0, int ntok, int win = swa9::WIN) {
    const swa9::StagePlan p = swa9::plan_swa_stage(pos0, ntok, win);
    if (p.err) throw std::runtime_error(p.err);
    return stage_copy(q, Kt, Vt, swa9::Ring9Addr{}, swa9::RING, Ks, Vs, swa9::MaskAddr{swa9::STAGE - 1}, swa9::STAGE, p.gather, kd);
}
// after the step's attention (before the staging ring serves the next application): its positions back to the tight ring
inline sycl::event stage_commit_swa(sycl::queue &q, const sycl::half *Ks, const sycl::half *Vs, sycl::half *Kt, sycl::half *Vt,
                                    int kd, int pos0, int ntok, int win = swa9::WIN) {
    const swa9::StagePlan p = swa9::plan_swa_stage(pos0, ntok, win);
    if (p.err) throw std::runtime_error(p.err);
    return stage_copy(q, Ks, Vs, swa9::MaskAddr{swa9::STAGE - 1}, swa9::STAGE, Kt, Vt, swa9::Ring9Addr{}, swa9::RING, p.commit, kd);
}

// decode stores into tight rings: attn_prep with every value its own. a: the step's arguments as for the incumbent
// (a.mr: the rows with their positions, as the attention gets them) with a.vld = RING; mr_slot: the same rows with pos =
// ring_slot_mod9(pos) (swa9::ring9_prep_rows, on the card; the caller checks its result). Without rows: one token, pos0
// its position
inline PrepArgs prep_ring9_args(PrepArgs a, const SeqRow *mr_slot) {
    if (a.vld != swa9::RING || a.full) throw std::runtime_error("attn_prep_ring9: a windowed application on a tight ring (vld 1152)");
    if (a.mr) {
        if (!mr_slot) throw std::runtime_error("attn_prep_ring9: rows without their slot table (ring9_prep_rows)");
        a.mr = mr_slot;
    } else {
        if (a.ntok != 1) throw std::runtime_error("attn_prep_ring9: one token without rows (prompt steps go through the staging ring)");
        if (!swa9::attn_pos_ok(a.pos0)) throw std::runtime_error("attn_prep_ring9: position outside [0, MAX_ATTN_POS]");
        a.pos0 = swa9::ring_slot_mod9(a.pos0);
    }
    a.km = 0x7fffffff;
    return a;
}
inline sycl::event attn_prep_ring9(sycl::queue &q, PrepArgs a, const SeqRow *mr_slot) {
    return attn_prep(q, prep_ring9_args(a, mr_slot));
}

// ---- attn_win_fused_ad: fused.hpp attn_win_fused, the cache addresses "x & km" written "ad(x)" (test_swa_ring checks the
// text against fused.hpp: re-copy it with the same substitutions whenever attn_win_fused changes) ----
template <int G, int GH, int CS, class AD>
inline sycl::event attn_win_fused_ad(sycl::queue &q, const float *Q, const sycl::half *K, const float *tab, const sycl::half *Vt,
                                  int vld, const float *sink, const float *gate, int pos0, int ntok, int nh, int nkvh, int hd,
                                  int ext, int win, float scale, AD ad, float *out, int dbg = 0, const SeqRow *mr = nullptr,
                                  bool skip = true, PeOut pe = {}) {
    // mr: rows of different sequences (row t at mr[t].pos with mr[t].Kc / Vc; K, Vt and pos0 unused), each row's values
    // those of a one-token launch of its sequence
    // pe (INK_WO_MR_PE, one sequence only): each stored value's PE parts too (bfsplit.hpp pe_store; its input k = the
    // value's place in its row, head x hd + channel)
    constexpr int WG = 1024, AW = ops::ATT_WG, HD = 128, NB = WG / PVB + 1, NS = WG / SG;
    constexpr int NHS = G / GH, CH = HD / CS;
    static_assert(G % GH == 0 && AW % SG == 0 && GH * AW <= WG && GH * HD <= WG && CH % SG == 0 && 8 * CH <= WG,
                  "attn_win_fused_ad: work-group shape");
    using HV16 = sycl::vec<sycl::half, 16>;
    if (hd != HD || nh != nkvh * G || win <= 0 || win > WG || vld % 16) throw std::runtime_error("attn_win_fused_ad: unsupported shape");
    if (pe.pe && (mr || (dbg & 3) || pe.t0 != 0 || pe.m != ntok || !pe_shape_ok(pe, ntok, nh * HD)))
        throw std::runtime_error("attn_win_fused_ad: PE parts shape");
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> qs(GH * HD, h), S(GH * WG, h), part(GH * NB * HD, h), red(GH * NS, h), st(2 * GH, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nkvh * NHS * CS * WG), sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int gq = (int)it.get_group(0), cs = gq % CS, grp = gq / CS;
            const int t = grp / (nkvh * NHS), kvh = (grp / NHS) % nkvh, hs = grp % NHS;
            const int l = (int)it.get_local_id(0);
            const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id();
            const int p = mr ? mr[t].pos : pos0 + t, lo = sycl::max(0, p - win + 1), nk = p - lo + 1;
            const sycl::half *Kb = mr ? mr[t].Kc : K, *Vb = mr ? mr[t].Vc : Vt;
            const size_t row0 = (size_t)t * nh + kvh * G + hs * GH;
            if (l < GH * HD) qs[l] = Q[row0 * HD + l];
            sycl::group_barrier(it.get_group());
            if (!(dbg & 2)) { // scores: thread l = key lo + l (attn_scores_g)
                const int j = lo + l;
                const bool in = l < nk;
                float sc[GH];
#pragma unroll
                for (int g = 0; g < GH; ++g) sc[g] = 0.0f;
                if (!skip || sycl::any_of_group(sg, in)) { // (skip: a sub-group with no key of the row leaves the products out)
                    const sycl::half *kr = Kb + (size_t)ad(in ? j : p) * nkvh * HD + kvh * HD;
#pragma unroll
                    for (int d0 = 0; d0 < HD; d0 += SG) {
                        const HV16 kk = *(const HV16 *)(kr + d0); // 32-byte reads: half the cache-line visits of two 16-byte ones
                        float qv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float kf = (float)kk[u];
#pragma unroll
                            for (int g = 0; g < GH; ++g) sc[g] = mac(sc[g], sycl::select_from_group(sg, qv[g], u), kf);
                        }
                    }
                }
                const int dist = p - j;
#pragma unroll
                for (int g = 0; g < GH; ++g) {
                    float v = sc[g] * scale;
                    if (in && dist < ext) v = v + tab[(row0 + g) * ext + dist]; // (in: 0 <= dist <= nk - 1)
                    v = in ? v : -INFINITY;
                    S[g * WG + l] = v;
                    const float m = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    if (lane == 0) red[g * NS + sgi] = m;
                }
            }
            sycl::group_barrier(it.get_group());
            if (l < GH) { // a maximum does not depend on the order
                float mx = -INFINITY;
                for (int i = 0; i < NS; ++i) mx = sycl::fmax(mx, red[l * NS + i]);
                st[l] = sycl::fmax(mx, sink[row0 + l]);
            }
            sycl::group_barrier(it.get_group());
            if (l < GH * AW) { // attn_softmax_sum: row l / AW, thread l % AW
                const int g = l / AW, a = l % AW;
                const float mx = st[g];
                float acc = 0.0f;
                for (int i = a; i < nk; i += AW) {
                    const float e = sycl::exp(S[g * WG + i] - mx);
                    S[g * WG + i] = e;
                    acc += e;
                }
                acc = sg_sum(sg, acc);
                if (lane == 0) red[g * NS + a / SG] = acc;
            }
            sycl::group_barrier(it.get_group());
            if (l < GH) {
                float tt = 0.0f;
                for (int i = 0; i < AW / SG; ++i) tt += red[l * NS + i];
                st[GH + l] = 1.0f / (tt + sycl::exp(sink[row0 + l] - st[l]));
            }
            sycl::group_barrier(it.get_group());
            // attn_pv_bo_part: (block, channel) w; block bi = keys [kb, kb + PVB) within [lo, p], kb = (lo / PVB + bi) * PVB
            const int nb = p / PVB - lo / PVB + 1;
            float iv[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) iv[g] = st[GH + g];
            auto block = [&](int bi, int c) { // block bi's part of channel c, keys ascending from 0.0f
                const int kb = (lo / PVB + bi) * PVB, ja = sycl::max(lo, kb), jb = sycl::min(p, kb + PVB - 1);
                const sycl::half *vr = Vb + (size_t)(kvh * HD + c) * vld;
                float acc[GH];
#pragma unroll
                for (int g = 0; g < GH; ++g) acc[g] = 0.0f;
                if (ja == kb && jb == kb + PVB - 1) {
#pragma unroll
                    for (int j0 = 0; j0 < PVB; j0 += SG) {
                        const HV16 vv = *(const HV16 *)(vr + ad(kb + j0));
                        float pv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + kb + j0 + lane - lo] * iv[g];
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float vf = (float)vv[u];
#pragma unroll
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                        }
                    }
                } else if (ja <= jb) { // whole groups of 16 keys, single keys in the two edge groups (the same order)
                    for (int j0 = (ja - kb) & ~(SG - 1); kb + j0 <= jb; j0 += SG) {
                        const int g0 = kb + j0;
                        if (g0 >= ja && g0 + SG - 1 <= jb) {
                            const HV16 vv = *(const HV16 *)(vr + ad(g0));
                            float pv[GH];
#pragma unroll
                            for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + g0 + lane - lo] * iv[g];
#pragma unroll
                            for (int u = 0; u < SG; ++u) {
                                const float vf = (float)vv[u];
#pragma unroll
                                for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                            }
                        } else {
                            for (int j = sycl::max(ja, g0); j <= sycl::min(jb, g0 + SG - 1); ++j) {
                                const float vf = (float)vr[ad(j)];
#pragma unroll
                                for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], (S[g * WG + j - lo] * iv[g]), vf);
                            }
                        }
                    }
                }
#pragma unroll
                for (int g = 0; g < GH; ++g) part[(g * NB + bi) * HD + c] = acc[g];
            };
            if (!(dbg & 1) && l < sycl::min(nb, NB - 1) * CH) { // whole sub-groups: CH is a multiple of SG
                const int bi = l / CH, c = cs * CH + l % CH;
                block(bi, c);
                if (nb == NB && bi == 0) block(NB - 1, c);
            }
            sycl::group_barrier(it.get_group());
            if (l < GH * CH) { // attn_pv_bo_sum
                const int g = l / CH, c = cs * CH + l % CH;
                float acc = 0.0f;
                for (int bi = 0; bi < nb; ++bi) acc += part[(g * NB + bi) * HD + c];
                const size_t i = (row0 + g) * HD + c;
                const float v = acc * (1.0f / (1.0f + sycl::exp(-gate[i])));
                out[i] = v;
                if (pe.pe) pe_store(pe, t, (int)(i - (size_t)t * nh * HD), v); // (the stored word's parts)
            }
        });
    });
}
// ---- end of the copy ----

// decode attention on tight rings (vld = RING): rows of different sequences (mr, one token each, as the incumbent's
// attn_win_fused<3, 3, 2> call of step_rows; their positions checked by ring9_prep_rows) or one sequence's step whose
// stores evict no key it reads (inplace_ok)
template <int G, int GH = 3, int CS = 1>
inline sycl::event attn_win_fused_ring9(sycl::queue &q, const float *Q, const sycl::half *K, const float *tab, const sycl::half *Vt,
                                        int vld, const float *sink, const float *gate, int pos0, int ntok, int nh, int nkvh, int hd,
                                        int ext, int win, float scale, float *out, int dbg = 0, const SeqRow *mr = nullptr,
                                        bool skip = true, PeOut pe = {}) {
    if (vld != swa9::RING || win > swa9::RING) throw std::runtime_error("attn_win_fused_ring9: a tight ring (vld 1152, window <= 1152)");
    if (!mr && !swa9::inplace_ok(pos0, ntok, win))
        throw std::runtime_error("attn_win_fused_ring9: the step's stores evict keys it reads (prompt steps go through the staging ring)");
    if (!mr && !swa9::attn_pos_ok(pos0 + ntok - 1)) throw std::runtime_error("attn_win_fused_ring9: position outside [0, MAX_ATTN_POS]");
    return attn_win_fused_ad<G, GH, CS>(q, Q, K, tab, Vt, vld, sink, gate, pos0, ntok, nh, nkvh, hd, ext, win, scale, swa9::Ring9Addr{},
                                        out, dbg, mr, skip, pe);
}

} // namespace ink::fz
