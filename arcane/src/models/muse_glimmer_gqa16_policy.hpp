#pragma once
// Host-only policy of the Q8_0 decode attention in muse_glimmer_gqa16_decode.hpp: the switches of its environment and the two
// questions "does this step take EsimdGqa16M1S8Kernel" (dispatch) and "can a step of this graph take it" (banner of
// muse_glimmer_graph.hpp). Both read Gqa16M1Switches, so they cannot disagree. No SYCL: test_muse_682_m1_fast_decouple_cpu.cpp.
#include <cstdlib>
#include <cstring>

namespace b70::muse {

// B70_MUSE_GQA16_Q8_SLM_V2 is opt-in: 1, true, on or yes in any case. Unset, empty and every other text are off.
inline bool gqa16_q8_slm_v2_from_env(const char* v) noexcept {
    if (!v) return false;
    const auto is = [v](const char* yes) {
        const char* p = v;
        for (; *yes; ++p, ++yes)
            if ((*p >= 'A' && *p <= 'Z' ? *p - 'A' + 'a' : *p) != *yes) return false;
        return *p == '\0';
    };
    return is("1") || is("true") || is("on") || is("yes");
}

// B70_MUSE_GQA16_Q8_S8_V2=0 rolls back to Wave 2P q8s8::tile. Default on.
inline bool gqa16_q8_s8_v2_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_GQA16_Q8_S8_V2");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// B70_MUSE_GQA16_Q8_SLM=1 (default) selects cooperative FP16 SLM dequant on the Muse H=32, KV=2 shape when V2 is enabled. =0 is the Wave-2U V2 path.
// Setting B70_MUSE_GQA16_Q8_S8_V2=0 overrides SLM and rolls back to Wave-2P q8s8::tile.
inline bool gqa16_q8_slm_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_GQA16_Q8_SLM");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// B70_MUSE_GQA16_Q8_SLM_TWG=1 (default) shares one AHEAD=2 tile across two row tiles at M=9..32 (T_WG=2 beat T_WG=4 by ~3% at M=32).
// =0 restores Wave-2X T_WG=1/AHEAD=1; B70_MUSE_GQA16_Q8_SLM=0 still bypasses both SLM variants.
inline bool gqa16_q8_slm_twg_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_GQA16_Q8_SLM_TWG");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// B70_MUSE_GQA16_M1_FAST=1 (default) runs one-row Q8_0 steps on EsimdGqa16M1S8Kernel, whatever B70_MUSE_GQA16_Q8_SLM_V2 says (#682).
// =0: the kernel that other row counts take, i.e. EsimdGqa16SplitKQ8Slm with T_WG=1, or EsimdGqa16SplitKQ8Roles with SLM_V2=1.
// S8_V2=0, SLM=0, SLM_TWG=0 and B70_GQA_SPLITK=0 turn it off too, so that each of them still restores the kernels of its wave.
inline bool gqa16_m1_fast_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_GQA16_M1_FAST");
        return !v || !*v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// EsimdGqa16SplitKQ8Roles in place of EsimdGqa16SplitKQ8Slm, for the steps that EsimdGqa16M1S8Kernel does not take.
constexpr bool gqa16_q8_roles_selected(bool s8_v2, bool slm, bool slm_twg, bool slm_v2, int n_kv_heads) noexcept {
    return s8_v2 && slm && slm_twg && slm_v2 && n_kv_heads == 2;
}

// Every switch that EsimdGqa16M1S8Kernel needs. SLM_V2 is not one of them: it chooses between kernels for several rows.
struct Gqa16M1Switches {
    bool m1_fast, splitk, s8_v2, slm, slm_twg;
    constexpr bool on() const noexcept { return m1_fast && splitk && s8_v2 && slm && slm_twg; }
};
// m1_fast: gqa16_m1_fast_enabled(), or false from a caller that does not want it. splitk: detail::gqa_splitk_enabled().
inline Gqa16M1Switches gqa16_m1_switches(bool m1_fast, bool splitk) noexcept {
    return {m1_fast, splitk, gqa16_q8_s8_v2_enabled(), gqa16_q8_slm_enabled(), gqa16_q8_slm_twg_enabled()};
}

// Dispatch: one row on Q8_0 K/V, linear history. use_s8_dpas: the caller wants an S8 kernel. tree: the step has tree metadata.
constexpr bool gqa16_m1_fast_takes_step(const Gqa16M1Switches& sw, bool use_s8_dpas, bool wide, int M, bool tree, int n_kv_heads) noexcept {
    return sw.on() && use_s8_dpas && !wide && M == 1 && !tree && n_kv_heads == 2;
}

// Banner: whether a one-row step of a graph can reach that kernel, or its counterpart on FP4 K/V. With FP4 no layer has Q8_0, and
// none of the other switches applies. xmx_q8: B70_MUSE_GQA16_XMX_Q8 and the switches above it. s8: q8_kv_s8_on().
constexpr bool gqa16_m1_fast_reachable(const Gqa16M1Switches& sw, bool global_fp4, bool q8_kv, int tp, bool xmx, bool xmx_q8, bool s8) noexcept {
    if (global_fp4) return sw.m1_fast;
    return q8_kv && tp == 1 && xmx && xmx_q8 && gqa16_m1_fast_takes_step(sw, s8, false, 1, false, 2);
}

} // namespace b70::muse
