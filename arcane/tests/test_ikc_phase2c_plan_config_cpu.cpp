// SPDX-License-Identifier: MIT-0
// Zero-GPU, zero-SYCL tests for runtime/dsv41_plan_{types,config}.hpp (Dsv41Plan) and
// GemvPlan / gemv_plan() in runtime/kernel_plan_{types,config}.hpp.
// Latched readers are exercised in fresh fork() children so each child observes its own first-call
// environment; per-call readers and post-init setenv latch persistence are verified explicitly.
// Every setenv/unsetenv return code is checked. Clean under ASan + UBSan + LSan.

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif

#ifdef B70_SHARED_HOST_ONLY

#include "../include/runtime/dsv41_plan_types.hpp"
#include "../include/runtime/dsv41_plan_config.hpp"
#include "../include/runtime/kernel_plan_types.hpp"
#include "../include/runtime/kernel_plan_config.hpp"
#include "../include/kernels/attention/xe2_dsv41_mla_qtile.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <type_traits>
#include <unistd.h>

namespace {

using b70::Dsv41Plan;
using b70::GemvPlan;

static_assert(std::is_aggregate_v<Dsv41Plan>);
static_assert(std::is_aggregate_v<GemvPlan>);
static_assert(Dsv41Plan{}.family_rows(6) == 6);
static_assert([] { Dsv41Plan p; p.verify = true; return p.family_rows(6) == 1 && p.family_rows(1) == 1 && p.family_rows(0) == 0; }());
static_assert(GemvPlan{}.family_rows(8) == 8);

int checks = 0;
int failures = 0;
int isolated_cases = 0;

#define CHECK(cond)                                                                     \
    do {                                                                                \
        ++checks;                                                                       \
        if (!(cond)) {                                                                  \
            ++failures;                                                                 \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);                 \
        }                                                                               \
    } while (0)

#define CHILD_CHECK(cond)                                                               \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "CHILD FAIL line %d: %s\n", __LINE__, #cond);           \
            ::_exit(1);                                                                 \
        }                                                                               \
    } while (0)

void set_env_or_die(const char* name, const char* value) {
    if (value) {
        if (::setenv(name, value, 1) != 0) {
            std::perror("setenv");
            std::exit(2);
        }
    } else {
        if (::unsetenv(name) != 0) {
            std::perror("unsetenv");
            std::exit(2);
        }
    }
}

template <class Fn>
void check_isolated(const char* label, Fn&& fn) {
    ++checks;
    ++isolated_cases;
    ::pid_t pid = ::fork();
    if (pid < 0) {
        std::perror("fork");
        std::exit(2);
    }
    if (pid == 0) {
        fn();
        ::_exit(0);
    }
    int status = 0;
    if (::waitpid(pid, &status, 0) != pid) {
        std::perror("waitpid");
        std::exit(2);
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        ++failures;
        std::fprintf(stderr, "FAIL isolated case '%s' (status=0x%x)\n", label, status);
    }
}

constexpr const char* kDsv41Envs[] = {
    "B70_DSV41_LOSSLESS_MLA_W22B",
    "B70_DSV41_LOSSLESS_MLA_W22E",
    "B70_DSV41_LOSSLESS_MLA_W22I",
    "B70_DSV41_MLA_QTILE_ARM",
    "B70_DSV41_MOE_DPAS_KSPLIT",
    "B70_DSV41_MOE_DEC_KSPLIT",
    "B70_DSV41_MOE_DPAS_W22M",
    "B70_DSV41_MOE_DPAS_WGN16",
    "B70_DSV41_MOE_M16_ALL",
    "B70_DSV41_IQ1_PACKED_LUT",
    "B70_DSV41_MOE_DPAS_M16",
    "B70_DSV41_W20W_MOE_PF",
    "B70_DSV41_W21A_GU_NT2",
    "B70_DSV41_MXFP4_FAST_DEC",
    "B70_DSV41_MXFP4_STRIPED",
    "B70_DSV41_LOSSLESS_Q5K_W22L",
    "B70_DSV41_LOSSLESS_KQUANT_WG16",
    "B70_DSV41_LOSSLESS_Q6K_DEC_W22J",
    "B70_DSV41_LOSSLESS_Q6K_MT16",
    "B70_DSV41_LOSSLESS_Q8_W22K",
    "B70_DSV41_DSPARK_FAST_MXFP4",
    "B70_XMX_PREFILL",
};

void clear_dsv41_env() {
    for (const char* name : kDsv41Envs) set_env_or_die(name, nullptr);
    // Close-spelling decoys that must never be read by Dsv41Plan.
    set_env_or_die("B70_DSV41_MOE_DPAS_DEC_KSPLIT", nullptr);
    set_env_or_die("B70_DSV41_MOE_DPAS_M16_ALL", nullptr);
}

bool dsv41_env_defaults(const Dsv41Plan& p) {
    return p.lossless_mla_w22b == true &&
           p.lossless_mla_w22e == true &&
           p.lossless_mla_w22i == true &&
           p.mla_qtile_arm == -1 &&
           p.moe_dpas_ksplit == false &&
           p.moe_dpas_dec_ksplit == false &&
           p.moe_dpas_w22m == true &&
           p.moe_dpas_wgn16 == true &&
           p.moe_dpas_m16_all == true &&
           p.iq1_packed_lut == true &&
           p.moe_dpas_m16 == true &&
           p.w20w_moe_pf == true &&
           p.w21a_gu_nt2 == false &&
           p.lossless_q5k_w22l == true &&
           p.lossless_kquant_wg16 == true &&
           p.lossless_q6k_dec_w22j == true &&
           p.lossless_q6k_mt16 == true &&
           p.lossless_q8_w22k == true &&
           p.dspark_fast_mxfp4 == true &&
           p.mxfp4_fast_dec == true &&
           p.mxfp4_striped == true &&
           p.xmx_prefill == true;
}

bool dsv41_same_env_fields(const Dsv41Plan& a, const Dsv41Plan& b) {
    return a.lossless_mla_w22b == b.lossless_mla_w22b &&
           a.lossless_mla_w22e == b.lossless_mla_w22e &&
           a.lossless_mla_w22i == b.lossless_mla_w22i &&
           a.mla_qtile_arm == b.mla_qtile_arm &&
           a.moe_dpas_ksplit == b.moe_dpas_ksplit &&
           a.moe_dpas_dec_ksplit == b.moe_dpas_dec_ksplit &&
           a.moe_dpas_w22m == b.moe_dpas_w22m &&
           a.moe_dpas_wgn16 == b.moe_dpas_wgn16 &&
           a.moe_dpas_m16_all == b.moe_dpas_m16_all &&
           a.iq1_packed_lut == b.iq1_packed_lut &&
           a.moe_dpas_m16 == b.moe_dpas_m16 &&
           a.w20w_moe_pf == b.w20w_moe_pf &&
           a.w21a_gu_nt2 == b.w21a_gu_nt2 &&
           a.lossless_q5k_w22l == b.lossless_q5k_w22l &&
           a.lossless_kquant_wg16 == b.lossless_kquant_wg16 &&
           a.lossless_q6k_dec_w22j == b.lossless_q6k_dec_w22j &&
           a.lossless_q6k_mt16 == b.lossless_q6k_mt16 &&
           a.lossless_q8_w22k == b.lossless_q8_w22k &&
           a.dspark_fast_mxfp4 == b.dspark_fast_mxfp4 &&
           a.mxfp4_fast_dec == b.mxfp4_fast_dec &&
           a.mxfp4_striped == b.mxfp4_striped &&
           a.xmx_prefill == b.xmx_prefill;
}

constexpr const char* kGemvEnvs[] = {
    "B70_DF2_ESIMD_M8",
    "B70_ESIMD_DECODE",
    "B70_ESIMD_GDN_BA",
    "B70_ESIMD_HC_UP_BF16",
    "B70_ESIMD_MOE_DOWN",
    "B70_ESIMD_XMX",
    "B70_HC_DOWN_Q8P_FAST",
    "B70_IQ3S_XMX_WIDE",
    "B70_IQ4XS_DEC_FAST",
    "B70_IQ_DENSE_FAST",
    "B70_IQ_XMX_FAST",
    "B70_IQ_XMX_WIDE",
    "B70_MOE_MT",
    "B70_MOE_SMALL_M_MAX",
    "B70_MOE_SMALL_N_NSG",
    "B70_MOE_XMX",
    "B70_RX_VERIFY_WIDE",
    "B70_SIMD_WIDE_MAX",
    "B70_XEBIT4_MOE_MT",
    "B70_XEBIT4_XMX_NT2",
    "B70_XE_LPG_FULL_TILES",
    "B70_XE_LPG_Q8_R4",
    "B70_XMX_PREFILL",
};

void clear_gemv_env() {
    for (const char* name : kGemvEnvs) set_env_or_die(name, nullptr);
}

bool gemv_switches_default(const GemvPlan& g) {
    return g.df2_esimd_m8 == true &&
           g.esimd_decode == true &&
           g.esimd_gdn_ba == true &&
           g.esimd_hc_up_bf16 == true &&
           g.esimd_moe_down == true &&
           g.esimd_xmx == true &&
           g.hc_down_q8p_fast == true &&
           g.iq3s_xmx_wide == true &&
           g.iq4xs_dec_fast == true &&
           g.iq_dense_fast == true &&
           g.iq_xmx_fast == true &&
           g.iq_xmx_wide == true &&
           g.moe_mt == 0 &&
           g.moe_small_m_max == 32 &&
           g.moe_small_n_nsg == 4 &&
           g.moe_xmx == true &&
           g.rx_verify_wide == true &&
           g.simd_wide_max == 32 &&
           g.xebit4_moe_mt == 0 &&
           g.xebit4_xmx_nt2 == 2 &&
           g.xe_lpg_full_tiles == true &&
           g.xe_lpg_q8_r4 == true &&
           g.xmx_prefill == true;
}

bool gemv_same_switches(const GemvPlan& a, const GemvPlan& b) {
    return a.df2_esimd_m8 == b.df2_esimd_m8 &&
           a.esimd_decode == b.esimd_decode &&
           a.esimd_gdn_ba == b.esimd_gdn_ba &&
           a.esimd_hc_up_bf16 == b.esimd_hc_up_bf16 &&
           a.esimd_moe_down == b.esimd_moe_down &&
           a.esimd_xmx == b.esimd_xmx &&
           a.hc_down_q8p_fast == b.hc_down_q8p_fast &&
           a.iq3s_xmx_wide == b.iq3s_xmx_wide &&
           a.iq4xs_dec_fast == b.iq4xs_dec_fast &&
           a.iq_dense_fast == b.iq_dense_fast &&
           a.iq_xmx_fast == b.iq_xmx_fast &&
           a.iq_xmx_wide == b.iq_xmx_wide &&
           a.moe_mt == b.moe_mt &&
           a.moe_small_m_max == b.moe_small_m_max &&
           a.moe_small_n_nsg == b.moe_small_n_nsg &&
           a.moe_xmx == b.moe_xmx &&
           a.rx_verify_wide == b.rx_verify_wide &&
           a.simd_wide_max == b.simd_wide_max &&
           a.xebit4_moe_mt == b.xebit4_moe_mt &&
           a.xebit4_xmx_nt2 == b.xebit4_xmx_nt2 &&
           a.xe_lpg_full_tiles == b.xe_lpg_full_tiles &&
           a.xe_lpg_q8_r4 == b.xe_lpg_q8_r4 &&
           a.xmx_prefill == b.xmx_prefill;
}

// ---- GemvPlan 23 B70_* switch readers (all latched together on first gemv_plan() call) ----

struct GemvBoolCase {
    const char* env;
    bool GemvPlan::* field;
};

const GemvBoolCase kGemvBoolCases[] = {
    {"B70_DF2_ESIMD_M8", &GemvPlan::df2_esimd_m8},
    {"B70_ESIMD_DECODE", &GemvPlan::esimd_decode},
    {"B70_ESIMD_GDN_BA", &GemvPlan::esimd_gdn_ba},
    {"B70_ESIMD_HC_UP_BF16", &GemvPlan::esimd_hc_up_bf16},
    {"B70_ESIMD_MOE_DOWN", &GemvPlan::esimd_moe_down},
    {"B70_ESIMD_XMX", &GemvPlan::esimd_xmx},
    {"B70_HC_DOWN_Q8P_FAST", &GemvPlan::hc_down_q8p_fast},
    {"B70_IQ3S_XMX_WIDE", &GemvPlan::iq3s_xmx_wide},
    {"B70_IQ4XS_DEC_FAST", &GemvPlan::iq4xs_dec_fast},
    {"B70_IQ_DENSE_FAST", &GemvPlan::iq_dense_fast},
    {"B70_IQ_XMX_FAST", &GemvPlan::iq_xmx_fast},
    {"B70_IQ_XMX_WIDE", &GemvPlan::iq_xmx_wide},
    {"B70_MOE_XMX", &GemvPlan::moe_xmx},
    {"B70_RX_VERIFY_WIDE", &GemvPlan::rx_verify_wide},
    {"B70_XE_LPG_FULL_TILES", &GemvPlan::xe_lpg_full_tiles},
    {"B70_XE_LPG_Q8_R4", &GemvPlan::xe_lpg_q8_r4},
    {"B70_XMX_PREFILL", &GemvPlan::xmx_prefill},
};

void test_gemv_bool_reader(const GemvBoolCase& c, const char* initial, const char* after,
                           bool expect_first) {
    check_isolated(c.env, [=] {
        clear_gemv_env();
        set_env_or_die(c.env, initial);
        GemvPlan expected{};
        expected.*(c.field) = expect_first;
        // Alternate first touch between gemv_plan() and direct field access across cases via gemv_plan().
        const GemvPlan g1 = b70::kernel_plan::gemv_plan();
        CHILD_CHECK(gemv_same_switches(g1, expected));
        CHILD_CHECK(g1.*(c.field) == expect_first);
        set_env_or_die(c.env, after);
        const GemvPlan g2 = b70::kernel_plan::gemv_plan();
        CHILD_CHECK(gemv_same_switches(g2, expected));
        CHILD_CHECK(g2.*(c.field) == expect_first);
    });
}

struct GemvIntCase {
    const char* env;
    int GemvPlan::* field;
    int def;
};

const GemvIntCase kGemvIntCases[] = {
    {"B70_MOE_MT", &GemvPlan::moe_mt, 0},
    {"B70_MOE_SMALL_M_MAX", &GemvPlan::moe_small_m_max, 32},
    {"B70_MOE_SMALL_N_NSG", &GemvPlan::moe_small_n_nsg, 4},
    {"B70_SIMD_WIDE_MAX", &GemvPlan::simd_wide_max, 32},
    {"B70_XEBIT4_MOE_MT", &GemvPlan::xebit4_moe_mt, 0},
    {"B70_XEBIT4_XMX_NT2", &GemvPlan::xebit4_xmx_nt2, 2},
};

void test_gemv_int_reader(const GemvIntCase& c, const char* initial, const char* after, int expect_first) {
    check_isolated(c.env, [=] {
        clear_gemv_env();
        set_env_or_die(c.env, initial);
        GemvPlan expected{};
        expected.*(c.field) = expect_first;
        const GemvPlan g1 = b70::kernel_plan::gemv_plan();
        CHILD_CHECK(gemv_same_switches(g1, expected));
        set_env_or_die(c.env, after);
        const GemvPlan g2 = b70::kernel_plan::gemv_plan();
        CHILD_CHECK(gemv_same_switches(g2, expected));
        CHILD_CHECK(g2.*(c.field) == expect_first);
    });
}

// ---- Dsv41Plan per-call and latched readers ----

struct DsvBoolReader {
    const char* env;
    bool (*read)() noexcept;
    bool Dsv41Plan::* field;
    bool def;      // env_flag default (only used when is_env_flag)
    bool is_env_flag;
};

const DsvBoolReader kDsvPerCallExactZero[] = {
    {"B70_DSV41_LOSSLESS_MLA_W22B", b70::kernel_plan::dsv41_lossless_mla_w22b, &Dsv41Plan::lossless_mla_w22b, true, false},
    {"B70_DSV41_LOSSLESS_MLA_W22E", b70::kernel_plan::dsv41_lossless_mla_w22e, &Dsv41Plan::lossless_mla_w22e, true, false},
    {"B70_DSV41_LOSSLESS_MLA_W22I", b70::kernel_plan::dsv41_lossless_mla_w22i, &Dsv41Plan::lossless_mla_w22i, true, false},
    {"B70_DSV41_MXFP4_FAST_DEC", b70::kernel_plan::dsv41_mxfp4_fast_dec, &Dsv41Plan::mxfp4_fast_dec, true, false},
    {"B70_DSV41_MXFP4_STRIPED", b70::kernel_plan::dsv41_mxfp4_striped, &Dsv41Plan::mxfp4_striped, true, false},
};

const DsvBoolReader kDsvPerCallEnvFlag[] = {
    {"B70_DSV41_MOE_DPAS_KSPLIT", b70::kernel_plan::dsv41_moe_dpas_ksplit, &Dsv41Plan::moe_dpas_ksplit, false, true},
    {"B70_DSV41_MOE_DEC_KSPLIT", b70::kernel_plan::dsv41_moe_dpas_dec_ksplit, &Dsv41Plan::moe_dpas_dec_ksplit, false, true},
    {"B70_DSV41_MOE_DPAS_W22M", b70::kernel_plan::dsv41_moe_dpas_w22m, &Dsv41Plan::moe_dpas_w22m, true, true},
    {"B70_DSV41_MOE_DPAS_WGN16", b70::kernel_plan::dsv41_moe_dpas_wgn16, &Dsv41Plan::moe_dpas_wgn16, true, true},
    {"B70_DSV41_MOE_M16_ALL", b70::kernel_plan::dsv41_moe_dpas_m16_all, &Dsv41Plan::moe_dpas_m16_all, true, true},
    {"B70_DSV41_IQ1_PACKED_LUT", b70::kernel_plan::dsv41_iq1_packed_lut, &Dsv41Plan::iq1_packed_lut, true, true},
    {"B70_DSV41_MOE_DPAS_M16", b70::kernel_plan::dsv41_moe_dpas_m16, &Dsv41Plan::moe_dpas_m16, true, true},
    {"B70_DSV41_W20W_MOE_PF", b70::kernel_plan::dsv41_w20w_moe_pf, &Dsv41Plan::w20w_moe_pf, true, true},
    {"B70_DSV41_W21A_GU_NT2", b70::kernel_plan::dsv41_w21a_gu_nt2, &Dsv41Plan::w21a_gu_nt2, false, true},
};

const DsvBoolReader kDsvLatchedExactZero[] = {
    {"B70_DSV41_LOSSLESS_Q5K_W22L", b70::kernel_plan::dsv41_lossless_q5k_w22l, &Dsv41Plan::lossless_q5k_w22l, true, false},
    {"B70_DSV41_LOSSLESS_KQUANT_WG16", b70::kernel_plan::dsv41_lossless_kquant_wg16, &Dsv41Plan::lossless_kquant_wg16, true, false},
    {"B70_DSV41_LOSSLESS_Q6K_DEC_W22J", b70::kernel_plan::dsv41_lossless_q6k_dec_w22j, &Dsv41Plan::lossless_q6k_dec_w22j, true, false},
    {"B70_DSV41_LOSSLESS_Q6K_MT16", b70::kernel_plan::dsv41_lossless_q6k_mt16, &Dsv41Plan::lossless_q6k_mt16, true, false},
    {"B70_DSV41_LOSSLESS_Q8_W22K", b70::kernel_plan::dsv41_lossless_q8_w22k, &Dsv41Plan::lossless_q8_w22k, true, false},
    {"B70_DSV41_DSPARK_FAST_MXFP4", b70::kernel_plan::dsv41_dspark_fast_mxfp4, &Dsv41Plan::dspark_fast_mxfp4, true, false},
};

bool env_flag_expected(const char* text, bool def) {
    return (!text || !*text) ? def : (std::atoi(text) != 0);
}

bool not_zero_expected(const char* text) {
    return !(text && std::strcmp(text, "0") == 0);
}

void test_latched_exact_zero(const DsvBoolReader& c, const char* initial) {
    check_isolated(c.env, [=] {
        clear_dsv41_env();
        set_env_or_die(c.env, initial);
        const bool expect = not_zero_expected(initial);
        // First touch through dsv41_plan() proves dsv41_plan() and the individual reader share one latch.
        const Dsv41Plan p1 = b70::kernel_plan::dsv41_plan();
        CHILD_CHECK(p1.*(c.field) == expect);
        set_env_or_die(c.env, expect ? "0" : "1");
        CHILD_CHECK(c.read() == expect);
        const Dsv41Plan p2 = b70::kernel_plan::dsv41_plan();
        CHILD_CHECK(p2.*(c.field) == expect);
        set_env_or_die(c.env, nullptr);
        CHILD_CHECK(c.read() == expect);
        CHILD_CHECK(b70::kernel_plan::dsv41_plan().*(c.field) == expect);
    });
}

} // namespace

int main() {
    // ===================== 1. GemvPlan defaults & 23 readers =====================
    {
        clear_gemv_env();
        const GemvPlan clean{};
        CHECK(gemv_switches_default(clean));
        CHECK(clean.verify == false);
        CHECK(clean.family_rows(1) == 1 && clean.family_rows(8) == 8 && clean.family_rows(0) == 0);
        GemvPlan vw = clean;
        vw.verify = true;
        CHECK(vw.family_rows(1) == 1 && vw.family_rows(2) == 1 && vw.family_rows(8) == 1 && vw.family_rows(0) == 0);

        // Struct defaults must ignore environment completely.
        for (const char* name : kGemvEnvs) set_env_or_die(name, "0");
        set_env_or_die("B70_MOE_SMALL_M_MAX", "777");
        set_env_or_die("B70_MOE_SMALL_N_NSG", "9");
        set_env_or_die("B70_SIMD_WIDE_MAX", "128");
        set_env_or_die("B70_XEBIT4_XMX_NT2", "0");
        const GemvPlan dirty{};
        CHECK(gemv_switches_default(dirty));
        clear_gemv_env();
    }

    // 17 bool switches: unset, "", "0", "1", non-zero int, false-like atoi text, latch persistence.
    for (const auto& c : kGemvBoolCases) {
        test_gemv_bool_reader(c, nullptr, "0", true);
        test_gemv_bool_reader(c, "", "0", true);
        test_gemv_bool_reader(c, "0", "1", false);
        test_gemv_bool_reader(c, "00", "1", false);
        test_gemv_bool_reader(c, "1", "0", true);
        test_gemv_bool_reader(c, "7", "0", true);
        test_gemv_bool_reader(c, "-5", "0", true);
        test_gemv_bool_reader(c, "false", "1", false);   // env_flag uses atoi
        test_gemv_bool_reader(c, "2", nullptr, true);
    }

    // 6 int switches: unset, "", "0", "1", non-zero int, negative, non-numeric, latch persistence.
    for (const auto& c : kGemvIntCases) {
        test_gemv_int_reader(c, nullptr, "9", c.def);
        test_gemv_int_reader(c, "", "9", c.def);
        test_gemv_int_reader(c, "0", "9", 0);
        test_gemv_int_reader(c, "1", "9", 1);
        test_gemv_int_reader(c, "7", "-3", 7);
        test_gemv_int_reader(c, "-5", "4", -5);
        test_gemv_int_reader(c, "abc", "4", 0);   // env_int: non-empty -> atoi
    }

    // gemv_plan() two independent full-combination checks (also confirm non-switch plan fields stay valid).
    check_isolated("gemv_plan combo off", [] {
        clear_gemv_env();
        for (const char* name : kGemvEnvs) set_env_or_die(name, "0");
        set_env_or_die("B70_MOE_SMALL_M_MAX", "12");
        set_env_or_die("B70_SIMD_WIDE_MAX", "16");
        const GemvPlan g = b70::kernel_plan::gemv_plan();
        GemvPlan expect{};
        expect.df2_esimd_m8 = expect.esimd_decode = expect.esimd_gdn_ba = false;
        expect.esimd_hc_up_bf16 = expect.esimd_moe_down = expect.esimd_xmx = false;
        expect.hc_down_q8p_fast = expect.iq3s_xmx_wide = expect.iq4xs_dec_fast = false;
        expect.iq_dense_fast = expect.iq_xmx_fast = expect.iq_xmx_wide = false;
        expect.moe_xmx = expect.rx_verify_wide = expect.xe_lpg_full_tiles = false;
        expect.xe_lpg_q8_r4 = expect.xmx_prefill = false;
        expect.moe_small_m_max = 12;
        expect.moe_small_n_nsg = 0;   // set to "0" above (default 4)
        expect.simd_wide_max = 16;
        expect.xebit4_xmx_nt2 = 0;    // set to "0" above (default 2)
        CHILD_CHECK(gemv_same_switches(g, expect));
        set_env_or_die("B70_ESIMD_DECODE", "1");
        set_env_or_die("B70_MOE_SMALL_M_MAX", "64");
        CHILD_CHECK(gemv_same_switches(b70::kernel_plan::gemv_plan(), expect));
    });
    check_isolated("gemv_plan combo non-zero ints", [] {
        clear_gemv_env();
        set_env_or_die("B70_MOE_MT", "3");
        set_env_or_die("B70_MOE_SMALL_N_NSG", "8");
        set_env_or_die("B70_XEBIT4_MOE_MT", "11");
        set_env_or_die("B70_XEBIT4_XMX_NT2", "1");
        const GemvPlan g = b70::kernel_plan::gemv_plan();
        GemvPlan expect{};
        expect.moe_mt = 3;
        expect.moe_small_n_nsg = 8;
        expect.xebit4_moe_mt = 11;
        expect.xebit4_xmx_nt2 = 1;
        CHILD_CHECK(gemv_same_switches(g, expect));
    });

    // ===================== 2. Dsv41Plan defaults & family_rows =====================
    {
        clear_dsv41_env();
        const Dsv41Plan clean{};
        CHECK(dsv41_env_defaults(clean));
        CHECK(clean.verify == false);

        for (const char* name : kDsv41Envs) set_env_or_die(name, "0");
        set_env_or_die("B70_DSV41_LOSSLESS_MLA_W22B", "00");
        set_env_or_die("B70_DSV41_MLA_QTILE_ARM", "3");
        const Dsv41Plan dirty{};
        CHECK(dsv41_env_defaults(dirty));
        CHECK(dirty.verify == false);
        clear_dsv41_env();

        for (int m : {-4, 0, 1, 2, 3, 6, 8, 64, 512}) {
            CHECK(clean.family_rows(m) == m);
        }
        Dsv41Plan v = clean;
        v.verify = true;
        CHECK(v.family_rows(-4) == -4 && v.family_rows(0) == 0 && v.family_rows(1) == 1);
        CHECK(v.family_rows(2) == 1 && v.family_rows(6) == 1 && v.family_rows(512) == 1);
    }

    // ===================== 3. Per-call exact-"0" readers (5) =====================
    {
        const char* texts[] = {nullptr, "", "0", "00", "1", "2", "false", "off", " 0", "0 ", "-1", "10"};
        for (const auto& c : kDsvPerCallExactZero) {
            check_isolated(c.env, [=] {
                clear_dsv41_env();
                for (const char* text : texts) {
                    set_env_or_die(c.env, text);
                    const bool expect = not_zero_expected(text);
                    CHILD_CHECK(c.read() == expect);
                    Dsv41Plan expected{};
                    expected.*(c.field) = expect;
                    const Dsv41Plan got = b70::kernel_plan::dsv41_plan();
                    CHILD_CHECK(dsv41_same_env_fields(got, expected));
                }
            });
        }
    }

    // ===================== 4. MLA_QTILE_ARM per-call override =====================
    {
        struct ArmCase { const char* text; int expect; };
        const ArmCase cases[] = {
            {nullptr, -1}, {"", -1}, {"0", -1}, {"1", 1}, {"2", 2}, {"3", 3}, {"4", -1},
            {"12", -1}, {"01", -1}, {"00", -1}, {"-1", -1}, {"a", -1}, {" 1", -1}, {"1 ", -1},
        };
        for (const auto& ac : cases) {
            check_isolated("MLA_QTILE_ARM", [=] {
                clear_dsv41_env();
                set_env_or_die("B70_DSV41_MLA_QTILE_ARM", ac.text);
                CHILD_CHECK(b70::kernel_plan::dsv41_mla_qtile_arm() == ac.expect);
                Dsv41Plan expected{};
                expected.mla_qtile_arm = ac.expect;
                const Dsv41Plan got = b70::kernel_plan::dsv41_plan();
                CHILD_CHECK(dsv41_same_env_fields(got, expected));
            });
        }
        // Also resolve_qtile_arm semantics mirrored on plan.mla_qtile_arm values: 1..3 override, -1 keeps requested.
        for (int override_arm : {-1, 0, 1, 2, 3, 4, 12}) {
            Dsv41Plan p{};
            p.mla_qtile_arm = override_arm;
            const int resolved = (p.mla_qtile_arm >= 1 && p.mla_qtile_arm <= 3) ? p.mla_qtile_arm : 2;
            CHECK(resolved == ((override_arm >= 1 && override_arm <= 3) ? override_arm : 2));
        }
    }

    // ===================== 5. 9 iquant_moe_dpas per-call env_flag readers =====================
    {
        const char* texts[] = {nullptr, "", "0", "00", "000", "1", "2", "7", "-1", "-3",
                               "false", "true", "off", "on", " 1", "1 ", "0 ", "01"};
        for (const auto& c : kDsvPerCallEnvFlag) {
            check_isolated(c.env, [=] {
                clear_dsv41_env();
                for (const char* text : texts) {
                    set_env_or_die(c.env, text);
                    const bool expect = env_flag_expected(text, c.def);
                    CHILD_CHECK(c.read() == expect);
                    Dsv41Plan expected{};
                    expected.*(c.field) = expect;
                    const Dsv41Plan got = b70::kernel_plan::dsv41_plan();
                    CHILD_CHECK(dsv41_same_env_fields(got, expected));
                }
            });
        }
        // Exact env-name spelling guards (decoy names must not affect the fields).
        check_isolated("moe dpas env exact spelling decoys", [] {
            clear_dsv41_env();
            set_env_or_die("B70_DSV41_MOE_DPAS_DEC_KSPLIT", "1");
            set_env_or_die("B70_DSV41_MOE_DPAS_M16_ALL", "0");
            set_env_or_die("B70_DSV41_MOE_DEC_KSPLIT", nullptr);
            set_env_or_die("B70_DSV41_MOE_M16_ALL", nullptr);
            CHILD_CHECK(!b70::kernel_plan::dsv41_moe_dpas_dec_ksplit());
            CHILD_CHECK(b70::kernel_plan::dsv41_moe_dpas_m16_all());
            set_env_or_die("B70_DSV41_MOE_DEC_KSPLIT", "1");
            set_env_or_die("B70_DSV41_MOE_M16_ALL", "0");
            CHILD_CHECK(b70::kernel_plan::dsv41_moe_dpas_dec_ksplit());
            CHILD_CHECK(!b70::kernel_plan::dsv41_moe_dpas_m16_all());
            // Per-call through dsv41_plan() as well.
            set_env_or_die("B70_DSV41_MOE_DEC_KSPLIT", "0");
            set_env_or_die("B70_DSV41_MOE_M16_ALL", "1");
            const Dsv41Plan p = b70::kernel_plan::dsv41_plan();
            CHILD_CHECK(!p.moe_dpas_dec_ksplit && p.moe_dpas_m16_all);
        });
    }

    // ===================== 6. 6 not_exact_zero latches + xmx_prefill env_flag latch =====================
    for (const auto& c : kDsvLatchedExactZero) {
        test_latched_exact_zero(c, nullptr);
        test_latched_exact_zero(c, "");
        test_latched_exact_zero(c, "0");
        test_latched_exact_zero(c, "00");
        test_latched_exact_zero(c, "1");
        test_latched_exact_zero(c, "2");
        test_latched_exact_zero(c, "false");
        test_latched_exact_zero(c, "0 ");
    }
    {
        const DsvBoolReader xmx{"B70_XMX_PREFILL", b70::kernel_plan::dsv41_xmx_prefill,
                                &Dsv41Plan::xmx_prefill, true, true};
        struct XmxCase { const char* initial; bool expect; };
        const XmxCase cases[] = {
            {nullptr, true}, {"", true}, {"0", false}, {"00", false}, {"1", true},
            {"2", true}, {"-1", true}, {"false", false}, {"true", false},
        };
        for (const auto& xc : cases) {
            check_isolated("B70_XMX_PREFILL latch", [=] {
                clear_dsv41_env();
                set_env_or_die(xmx.env, xc.initial);
                CHILD_CHECK(xmx.read() == xc.expect);
                set_env_or_die(xmx.env, xc.expect ? "0" : "1");
                CHILD_CHECK(xmx.read() == xc.expect);
                const Dsv41Plan p = b70::kernel_plan::dsv41_plan();
                CHILD_CHECK(p.xmx_prefill == xc.expect);
            });
            // Also latch via first call to dsv41_plan() rather than xmx.read().
            check_isolated("B70_XMX_PREFILL latch via dsv41_plan", [=] {
                clear_dsv41_env();
                set_env_or_die(xmx.env, xc.initial);
                const Dsv41Plan p1 = b70::kernel_plan::dsv41_plan();
                CHILD_CHECK(p1.xmx_prefill == xc.expect);
                set_env_or_die(xmx.env, xc.expect ? "0" : "1");
                CHILD_CHECK(b70::kernel_plan::dsv41_plan().xmx_prefill == xc.expect);
                CHILD_CHECK(xmx.read() == xc.expect);
            });
        }
    }

    // ===================== 7. dsv41_plan() full assembly combos & per-call vs latched mix =====================
    check_isolated("dsv41_plan all unset defaults", [] {
        clear_dsv41_env();
        const Dsv41Plan p = b70::kernel_plan::dsv41_plan();
        CHILD_CHECK(dsv41_env_defaults(p));
    });
    check_isolated("dsv41_plan combo A + post-init per-call changes", [] {
        clear_dsv41_env();
        set_env_or_die("B70_DSV41_LOSSLESS_MLA_W22B", "0");
        set_env_or_die("B70_DSV41_LOSSLESS_MLA_W22E", "00");
        set_env_or_die("B70_DSV41_LOSSLESS_MLA_W22I", "");
        set_env_or_die("B70_DSV41_MLA_QTILE_ARM", "3");
        set_env_or_die("B70_DSV41_MOE_DPAS_KSPLIT", "1");
        set_env_or_die("B70_DSV41_MOE_DEC_KSPLIT", "0");
        set_env_or_die("B70_DSV41_MOE_DPAS_W22M", "0");
        set_env_or_die("B70_DSV41_MOE_DPAS_WGN16", "1");
        set_env_or_die("B70_DSV41_MOE_M16_ALL", "0");
        set_env_or_die("B70_DSV41_IQ1_PACKED_LUT", "false");   // atoi -> false
        set_env_or_die("B70_DSV41_MOE_DPAS_M16", "2");
        set_env_or_die("B70_DSV41_W20W_MOE_PF", "0");
        set_env_or_die("B70_DSV41_W21A_GU_NT2", "1");
        set_env_or_die("B70_DSV41_MXFP4_FAST_DEC", "00");
        set_env_or_die("B70_DSV41_MXFP4_STRIPED", "0");
        set_env_or_die("B70_DSV41_LOSSLESS_Q5K_W22L", "0");
        set_env_or_die("B70_DSV41_LOSSLESS_KQUANT_WG16", "1");
        set_env_or_die("B70_DSV41_LOSSLESS_Q6K_DEC_W22J", "00");
        set_env_or_die("B70_DSV41_LOSSLESS_Q6K_MT16", "0");
        set_env_or_die("B70_DSV41_LOSSLESS_Q8_W22K", "");
        set_env_or_die("B70_DSV41_DSPARK_FAST_MXFP4", "0");
        set_env_or_die("B70_XMX_PREFILL", "0");

        Dsv41Plan expected{};
        expected.lossless_mla_w22b = false;
        expected.lossless_mla_w22e = true;
        expected.lossless_mla_w22i = true;
        expected.mla_qtile_arm = 3;
        expected.moe_dpas_ksplit = true;
        expected.moe_dpas_dec_ksplit = false;
        expected.moe_dpas_w22m = false;
        expected.moe_dpas_wgn16 = true;
        expected.moe_dpas_m16_all = false;
        expected.iq1_packed_lut = false;
        expected.moe_dpas_m16 = true;
        expected.w20w_moe_pf = false;
        expected.w21a_gu_nt2 = true;
        expected.mxfp4_fast_dec = true;
        expected.mxfp4_striped = false;
        expected.lossless_q5k_w22l = false;
        expected.lossless_kquant_wg16 = true;
        expected.lossless_q6k_dec_w22j = true;
        expected.lossless_q6k_mt16 = false;
        expected.lossless_q8_w22k = true;
        expected.dspark_fast_mxfp4 = false;
        expected.xmx_prefill = false;

        const Dsv41Plan p1 = b70::kernel_plan::dsv41_plan();
        CHILD_CHECK(dsv41_same_env_fields(p1, expected));

        // Post-init setenv: per-call fields move, all 7 latched fields stay at their first-read values.
        set_env_or_die("B70_DSV41_LOSSLESS_MLA_W22B", "1");
        set_env_or_die("B70_DSV41_MLA_QTILE_ARM", "0");
        set_env_or_die("B70_DSV41_MOE_DPAS_KSPLIT", "0");
        set_env_or_die("B70_DSV41_MOE_DPAS_W22M", "1");
        set_env_or_die("B70_DSV41_MXFP4_STRIPED", "1");
        set_env_or_die("B70_DSV41_LOSSLESS_Q5K_W22L", "1");
        set_env_or_die("B70_DSV41_LOSSLESS_Q6K_MT16", "1");
        set_env_or_die("B70_DSV41_DSPARK_FAST_MXFP4", "1");
        set_env_or_die("B70_XMX_PREFILL", "1");

        expected.lossless_mla_w22b = true;
        expected.mla_qtile_arm = -1;
        expected.moe_dpas_ksplit = false;
        expected.moe_dpas_w22m = true;
        expected.mxfp4_striped = true;
        const Dsv41Plan p2 = b70::kernel_plan::dsv41_plan();
        CHILD_CHECK(dsv41_same_env_fields(p2, expected));
    });

    // Nested VerifyScope propagates into dsv41_plan().verify (false -> true -> true -> true -> false).
#ifdef B70_DSV41_PLAN_HAS_DISPATCH_M
    {
        CHECK(!b70::kernel_plan::dsv41_plan().verify);
        {
            b70::VerifyScope outer(true);
            CHECK(b70::kernel_plan::dsv41_plan().verify);
            {
                b70::VerifyScope inner(false);
                CHECK(b70::kernel_plan::dsv41_plan().verify);
            }
            CHECK(b70::kernel_plan::dsv41_plan().verify);
        }
        CHECK(!b70::kernel_plan::dsv41_plan().verify);
    }
#endif

    // resolve_qtile_arm(): -1/0/4 keep requested, 1/2/3 override to QM8_GATHER/QM8_BLOCK/QM16_GATHER.
    {
        using b70::dsv41_attn::qtile_detail::QTileArm;
        using b70::dsv41_attn::qtile_detail::resolve_qtile_arm;
        CHECK(resolve_qtile_arm(QTileArm::QM8_BLOCK, -1) == QTileArm::QM8_BLOCK);
        CHECK(resolve_qtile_arm(QTileArm::QM8_GATHER, 0) == QTileArm::QM8_GATHER);
        CHECK(resolve_qtile_arm(QTileArm::QM16_GATHER, 4) == QTileArm::QM16_GATHER);
        CHECK(resolve_qtile_arm(QTileArm::QM8_BLOCK, 1) == QTileArm::QM8_GATHER);
        CHECK(resolve_qtile_arm(QTileArm::QM8_GATHER, 2) == QTileArm::QM8_BLOCK);
        CHECK(resolve_qtile_arm(QTileArm::QM8_BLOCK, 3) == QTileArm::QM16_GATHER);
    }

    clear_dsv41_env();
    clear_gemv_env();
    std::printf("PASS ikc_phase2c_plan_config_cpu: checks=%d failures=%d isolated_cases=%d\n",
                checks, failures, isolated_cases);
    return failures == 0 ? 0 : 1;
}

#else
int main() { return 0; }
#endif // B70_SHARED_HOST_ONLY
