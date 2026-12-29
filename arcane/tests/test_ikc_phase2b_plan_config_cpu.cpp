// SPDX-License-Identifier: MIT-0
// Zero-GPU, zero-SYCL tests for runtime/sampler_plan_{types,config}.hpp, runtime/xebit4_int8_mode.hpp,
// and Wave-73B readers in runtime/kernel_plan_{types,config}.hpp.
// Latched readers are exercised in fresh fork() children so each child observes its own first-call
// environment; per-call fields and cross-specialization latches are verified explicitly.

#include "../include/runtime/sampler_plan_types.hpp"
#include "../include/runtime/sampler_plan_config.hpp"
#include "../include/runtime/kernel_plan_types.hpp"
#include "../include/runtime/kernel_plan_config.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <type_traits>
#include <unistd.h>

namespace {

using b70::SamplerPlan;

static_assert(std::is_aggregate_v<SamplerPlan>);
static_assert(std::is_same_v<decltype(SamplerPlan::tp_bound_topk_candidates), bool>);
static_assert(std::is_same_v<decltype(SamplerPlan::tp_batch_bisect), bool>);
static_assert(std::is_same_v<decltype(SamplerPlan::tp_narrow_bisect), bool>);
static_assert(std::is_same_v<decltype(SamplerPlan::sparse_mask_max), uint32_t>);
static_assert(std::is_same_v<decltype(SamplerPlan::json_mask_rank_local), bool>);
static_assert(std::is_same_v<decltype(SamplerPlan::tp_defer_penalty_wait), bool>);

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

constexpr const char* kAllEnvs[] = {
    "ARCANE_TP_BOUND_TOPK_CANDIDATES",
    "ARCANE_TP_BATCH_BISECT",
    "ARCANE_TP_NARROW_BISECT",
    "ARCANE_SPARSE_MASK_MAX",
    "ARCANE_JSON_MASK_RANK_LOCAL",
    "ARCANE_TP_DEFER_PENALTY_WAIT",
};

void clear_all_sampler_env() {
    for (const char* name : kAllEnvs) set_env_or_die(name, nullptr);
}

struct LatchedBoolCase {
    const char* env;
    bool (*read)() noexcept;
    bool SamplerPlan::* field;
};

const LatchedBoolCase kDefaultOnReaders[] = {
    {"ARCANE_TP_BOUND_TOPK_CANDIDATES", b70::tp_bound_topk_candidates_enabled,
     &SamplerPlan::tp_bound_topk_candidates},
    {"ARCANE_TP_BATCH_BISECT", b70::tp_batch_bisect_enabled, &SamplerPlan::tp_batch_bisect},
    {"ARCANE_TP_NARROW_BISECT", b70::tp_narrow_bisect_enabled, &SamplerPlan::tp_narrow_bisect},
    {"ARCANE_TP_DEFER_PENALTY_WAIT", b70::tp_defer_penalty_wait_enabled,
     &SamplerPlan::tp_defer_penalty_wait},
};

void test_default_on_reader(const LatchedBoolCase& c, const char* initial, const char* after,
                            bool expect_first, bool expect_after) {
    check_isolated(c.env, [=] {
        clear_all_sampler_env();
        set_env_or_die(c.env, initial);
        CHILD_CHECK(c.read() == expect_first);
        CHILD_CHECK(c.read() == expect_first);
        CHILD_CHECK((b70::sampler_plan().*(c.field)) == expect_first);
        set_env_or_die(c.env, after);
        CHILD_CHECK(c.read() == expect_after);
        CHILD_CHECK((b70::sampler_plan().*(c.field)) == expect_after);
    });
}

} // namespace

int main() {
    // 1) Aggregate defaults match an unset environment, and never read env even when env is set.
    {
        const SamplerPlan clean{};
        CHECK(clean.tp_bound_topk_candidates == true);
        CHECK(clean.tp_batch_bisect == true);
        CHECK(clean.tp_narrow_bisect == true);
        CHECK(clean.sparse_mask_max == 256u);
        CHECK(clean.json_mask_rank_local == false);
        CHECK(clean.tp_defer_penalty_wait == true);
    }
    for (const char* name : kAllEnvs) set_env_or_die(name, "0");
    set_env_or_die("ARCANE_SPARSE_MASK_MAX", "999");
    set_env_or_die("ARCANE_JSON_MASK_RANK_LOCAL", "1");
    {
        const SamplerPlan p{};
        CHECK(p.tp_bound_topk_candidates == true);
        CHECK(p.tp_batch_bisect == true);
        CHECK(p.tp_narrow_bisect == true);
        CHECK(p.sparse_mask_max == 256u);
        CHECK(p.json_mask_rank_local == false);
        CHECK(p.tp_defer_penalty_wait == true);
    }

    // 2) The four default-on latched readers: exact off spellings ("0", "false"), everything else on,
    //    and latched lifetimes (changes after first read never take effect).
    for (const auto& c : kDefaultOnReaders) {
        test_default_on_reader(c, nullptr, "0", true, true);
        test_default_on_reader(c, "", "0", true, true);
        test_default_on_reader(c, "0", "1", false, false);
        test_default_on_reader(c, "false", "true", false, false);
        test_default_on_reader(c, "1", "0", true, true);
        test_default_on_reader(c, "true", nullptr, true, true);
        test_default_on_reader(c, "FALSE", "0", true, true);   // case-sensitive spelling
        test_default_on_reader(c, "False", "0", true, true);
        test_default_on_reader(c, "off", "0", true, true);     // "off" only disables SPARSE_MASK_MAX
        test_default_on_reader(c, "2", "0", true, true);
        test_default_on_reader(c, " 0", "0", true, true);      // whitespace is not trimmed
        test_default_on_reader(c, "0 ", nullptr, true, true);
        test_default_on_reader(c, "0", nullptr, false, false); // unset after latch-off stays off
        test_default_on_reader(c, "0", "", false, false);      // empty after latch-off stays off
    }

    // 3) ARCANE_JSON_MASK_RANK_LOCAL: strict "1" only, latched.
    const LatchedBoolCase json_case{"ARCANE_JSON_MASK_RANK_LOCAL",
                                    b70::json_mask_rank_local_enabled,
                                    &SamplerPlan::json_mask_rank_local};
    {
        const char* off_texts[] = {nullptr, "", "0", "true", "yes", "on", "2", "10", "01", " 1", "1 ", "-1"};
        for (const char* text : off_texts) {
            test_default_on_reader(json_case, text, "1", false, false);
        }
        test_default_on_reader(json_case, "1", "0", true, true);
        test_default_on_reader(json_case, "1", "", true, true);
        test_default_on_reader(json_case, "1", nullptr, true, true);
        test_default_on_reader(json_case, "0", "1", false, false);
        test_default_on_reader(json_case, nullptr, "1", false, false);
    }

    // 4) ARCANE_SPARSE_MASK_MAX: per-call parsing in a single process (proves it is NOT latched).
    {
        struct SparseCase { const char* text; uint32_t expect; };
        const SparseCase cases[] = {
            {nullptr, 256u}, {"", 256u}, {"0", 0u}, {"-5", 0u}, {"-1", 0u}, {"-1024", 0u},
            {"false", 0u}, {"off", 0u}, {"False", 0u}, {"OFF", 0u},
            {"1", 1u}, {"256", 256u}, {"512", 512u}, {"1023", 1023u}, {"1024", 1024u},
            {"1025", 1024u}, {"2048", 1024u}, {"999999999999999999999999", 1024u},
            {"12abc", 0u}, {"abc", 0u}, {"12 ", 0u}, {" 12", 12u}, {"+12", 12u},
            {"0x10", 0u}, {"1e2", 0u}, {"00", 0u}, {"007", 7u},
        };
        for (const auto& sc : cases) {
            set_env_or_die("ARCANE_SPARSE_MASK_MAX", sc.text);
            CHECK(b70::sparse_mask_max_env() == sc.expect);
        }
        set_env_or_die("ARCANE_SPARSE_MASK_MAX", nullptr);
        CHECK(b70::sparse_mask_max_env() == 256u);
        // sampler_plan() must also read sparse_mask_max fresh on every call (in a fork child so the
        // parent never latches the other five fields early).
        check_isolated("sampler_plan per-call sparse_mask_max", [] {
            clear_all_sampler_env();
            set_env_or_die("ARCANE_SPARSE_MASK_MAX", "64");
            CHILD_CHECK(b70::sampler_plan().sparse_mask_max == 64u);
            set_env_or_die("ARCANE_SPARSE_MASK_MAX", "0");
            CHILD_CHECK(b70::sampler_plan().sparse_mask_max == 0u);
            set_env_or_die("ARCANE_SPARSE_MASK_MAX", "2048");
            CHILD_CHECK(b70::sampler_plan().sparse_mask_max == 1024u);
            set_env_or_die("ARCANE_SPARSE_MASK_MAX", nullptr);
            CHILD_CHECK(b70::sampler_plan().sparse_mask_max == 256u);
        });
    }

    // 5) sampler_plan() assembles all six fields from the right helpers (two distinct full combinations).
    check_isolated("sampler_plan combo A", [] {
        clear_all_sampler_env();
        set_env_or_die("ARCANE_TP_BOUND_TOPK_CANDIDATES", "0");
        set_env_or_die("ARCANE_TP_BATCH_BISECT", nullptr);
        set_env_or_die("ARCANE_TP_NARROW_BISECT", "false");
        set_env_or_die("ARCANE_SPARSE_MASK_MAX", "512");
        set_env_or_die("ARCANE_JSON_MASK_RANK_LOCAL", "1");
        set_env_or_die("ARCANE_TP_DEFER_PENALTY_WAIT", "0");
        const SamplerPlan p = b70::sampler_plan();
        CHILD_CHECK(p.tp_bound_topk_candidates == false);
        CHILD_CHECK(p.tp_batch_bisect == true);
        CHILD_CHECK(p.tp_narrow_bisect == false);
        CHILD_CHECK(p.sparse_mask_max == 512u);
        CHILD_CHECK(p.json_mask_rank_local == true);
        CHILD_CHECK(p.tp_defer_penalty_wait == false);
        // Latched fields stay latched through sampler_plan(), per-call sparse_mask_max moves.
        set_env_or_die("ARCANE_TP_BOUND_TOPK_CANDIDATES", "1");
        set_env_or_die("ARCANE_TP_BATCH_BISECT", "0");
        set_env_or_die("ARCANE_TP_NARROW_BISECT", "1");
        set_env_or_die("ARCANE_JSON_MASK_RANK_LOCAL", "0");
        set_env_or_die("ARCANE_TP_DEFER_PENALTY_WAIT", "1");
        set_env_or_die("ARCANE_SPARSE_MASK_MAX", "0");
        const SamplerPlan p2 = b70::sampler_plan();
        CHILD_CHECK(p2.tp_bound_topk_candidates == false);
        CHILD_CHECK(p2.tp_batch_bisect == true);
        CHILD_CHECK(p2.tp_narrow_bisect == false);
        CHILD_CHECK(p2.json_mask_rank_local == true);
        CHILD_CHECK(p2.tp_defer_penalty_wait == false);
        CHILD_CHECK(p2.sparse_mask_max == 0u);
    });
    check_isolated("sampler_plan combo B", [] {
        clear_all_sampler_env();
        set_env_or_die("ARCANE_TP_BATCH_BISECT", "0");
        set_env_or_die("ARCANE_SPARSE_MASK_MAX", "off");
        set_env_or_die("ARCANE_TP_DEFER_PENALTY_WAIT", "");
        const SamplerPlan p = b70::sampler_plan();
        CHILD_CHECK(p.tp_bound_topk_candidates == true);
        CHILD_CHECK(p.tp_batch_bisect == false);
        CHILD_CHECK(p.tp_narrow_bisect == true);
        CHILD_CHECK(p.sparse_mask_max == 0u);
        CHILD_CHECK(p.json_mask_rank_local == false);
        CHILD_CHECK(p.tp_defer_penalty_wait == true);
    });
    check_isolated("sampler_plan all unset defaults", [] {
        clear_all_sampler_env();
        const SamplerPlan p = b70::sampler_plan();
        CHILD_CHECK(p.tp_bound_topk_candidates == true);
        CHILD_CHECK(p.tp_batch_bisect == true);
        CHILD_CHECK(p.tp_narrow_bisect == true);
        CHILD_CHECK(p.sparse_mask_max == 256u);
        CHILD_CHECK(p.json_mask_rank_local == false);
        CHILD_CHECK(p.tp_defer_penalty_wait == true);
    });

    clear_all_sampler_env();

    // 6) Wave-73B Track 73B-1 plan readers (IquantMoePlan, XeBit4Plan, GdnXmxPlan, QsaPlan, OpsDispatchPlan).
    auto clear_73b1_env = [] {
        const char* names[] = {
            "B70_IQ3S_MOE_FAST", "B70_IQ3S_DOWN_ODD8", "B70_IQ3S_SKIP_NONLOCAL_SLM",
            "B70_IQ3S_GU_STATS", "B70_IQ_MOE_FAST", "B70_IQ_MOE_UNROLL",
            "B70_XEBIT4_W8G", "B70_XEBIT4_W8G_DENSE", "B70_XEBIT4_W8G_SHEXP", "B70_XEBIT4_W8G_MOE",
            "B70_XMX_PREFILL", "B70_XEBIT4_XMX_NT2", "B70_XEBIT4_ESIMD_XMX", "B70_XEBIT4_ESIMD_XMX_V2",
            "B70_XEBIT4_COOP_XMX", "B70_XEBIT4_COOP_KS_LOSSLESS", "B70_ESIMD_XMX",
            "B70_XEBIT4_FUSE_HC_UP_PREFILL", "B70_XEBIT4_FUSE_HC_FWHT", "B70_XEBIT4_INT8_PREFILL",
            "B70_MULTI_GPU_WG_CAP", "B70_VERIFY_CHUNK",
            "B70_GDN_XMX", "B70_GDN_XMX_MIN_M", "B70_GDN_XMX_PREC", "B70_GDN_XMX_NPAIR",
            "B70_GDN_XMX_SEG", "B70_GDN_XMX_FUSED",
            "B70_QSA_SCORE_FAST", "B70_QSA_SPARSE_FAST",
            "B70_ESIMD_DECODE", "B70_ESIMD_GDN", "B70_GDN_CHUNK", "B70_XMX_SPARSE_ATTN",
            "B70_FA2_XMX", "B70_FA2_ESIMD", "B70_FA_XMX", "B70_FA_XMX_EXT", "B70_FA_XMX_Q8",
            "B70_GQA_SPLITK", "B70_FD_GQA8", "B70_FLASH_DECODE", "B70_FLASH_DECODE_WIDE",
        };
        for (const char* n : names) set_env_or_die(n, nullptr);
    };

    check_isolated("iquant_moe_plan parsing rules + latch", [&] {
        clear_73b1_env();
        set_env_or_die("B70_IQ3S_MOE_FAST", "0abc");
        set_env_or_die("B70_IQ3S_DOWN_ODD8", "false");
        set_env_or_die("B70_IQ3S_SKIP_NONLOCAL_SLM", "yes");
        set_env_or_die("B70_IQ3S_GU_STATS", "true");
        set_env_or_die("B70_IQ_MOE_FAST", "0");
        set_env_or_die("B70_IQ_MOE_UNROLL", "");
        const auto& p = b70::kernel_plan::iquant_moe_plan();
        CHILD_CHECK(!p.iq3s_moe_fast && p.iq3s_down_odd8 && p.iq3s_skip_nonlocal_slm);
        CHILD_CHECK(!p.iq3s_gu_stats && !p.iq_moe_fast && p.iq_moe_unroll);
        set_env_or_die("B70_IQ3S_MOE_FAST", "1");
        set_env_or_die("B70_IQ3S_GU_STATS", "1");
        CHILD_CHECK(!b70::kernel_plan::iquant_moe_plan().iq3s_moe_fast);
        CHILD_CHECK(!b70::kernel_plan::iquant_moe_plan().iq3s_gu_stats);
    });
    check_isolated("iquant_moe_plan gu_stats exact 1 and skip exact set", [&] {
        clear_73b1_env();
        set_env_or_die("B70_IQ3S_SKIP_NONLOCAL_SLM", "YES");
        set_env_or_die("B70_IQ3S_GU_STATS", "1");
        const auto& p = b70::kernel_plan::iquant_moe_plan();
        CHILD_CHECK(!p.iq3s_skip_nonlocal_slm && p.iq3s_gu_stats);
    });
    check_isolated("xebit4_plan latched vs dynamic state", [&] {
        clear_73b1_env();
        set_env_or_die("B70_XEBIT4_W8G", "0");
        set_env_or_die("B70_XEBIT4_COOP_KS_LOSSLESS", "1");
        set_env_or_die("B70_XEBIT4_FUSE_HC_FWHT", "1");
        set_env_or_die("B70_ESIMD_XMX", "0");
        set_env_or_die("B70_XEBIT4_INT8_PREFILL", "true");
        const auto p1 = b70::kernel_plan::xebit4_plan();
        CHILD_CHECK(!p1.w8g_dense && !p1.w8g_shexp && !p1.w8g_moe);
        CHILD_CHECK(p1.coop_ks_lossless && p1.fuse_hc_fwht == 1 && !p1.fuse_hc_up_prefill);
        CHILD_CHECK(p1.int8_prefill && !p1.multi_gpu && !p1.verify);
        CHILD_CHECK(b70::xebit4_int8_prefill_for_mode(b70::QualityMode::Lossless));
        CHILD_CHECK(b70::xebit4_int8_prefill_for_mode(b70::QualityMode::Balanced));
        // Mutating latched env vars does not change latched fields, while dynamic state updates per call.
        set_env_or_die("B70_XEBIT4_W8G", "1");
        set_env_or_die("B70_XEBIT4_COOP_KS_LOSSLESS", "0");
        b70::set_xebit4_int8_prefill_enabled(false);
        b70::xebit4_set_multi_gpu(true);
        {
            b70::VerifyScope v;
            const auto p2 = b70::kernel_plan::xebit4_plan();
            CHILD_CHECK(!p2.w8g_dense && p2.coop_ks_lossless);
            CHILD_CHECK(!p2.int8_prefill && p2.multi_gpu && p2.verify);
            CHILD_CHECK(p2.family_rows(4) == 1);
        }
        CHILD_CHECK(!b70::kernel_plan::xebit4_plan().verify);
        b70::xebit4_set_multi_gpu(false);
    });
    check_isolated("xebit4_int8_prefill unset mode precedence", [&] {
        clear_73b1_env();
        CHILD_CHECK(!b70::xebit4_int8_prefill_env_explicit());
        CHILD_CHECK(!b70::xebit4_int8_prefill_env_default());
        CHILD_CHECK(!b70::xebit4_int8_prefill_for_mode(b70::QualityMode::Lossless));
        CHILD_CHECK(b70::xebit4_int8_prefill_for_mode(b70::QualityMode::Balanced));
    });
    check_isolated("gdn_xmx_plan unset defaults", [&] {
        clear_73b1_env();
        const auto& p = b70::kernel_plan::gdn_xmx_plan();
        CHILD_CHECK(p.enabled && p.min_m == 64 && p.prec == 1 && p.npair == 0 && p.seg_tokens == 4096 && !p.fused);
    });
    check_isolated("gdn_xmx_plan defaults and custom values", [&] {
        clear_73b1_env();
        set_env_or_die("B70_GDN_XMX", "0");
        set_env_or_die("B70_GDN_XMX_MIN_M", "128");
        set_env_or_die("B70_GDN_XMX_PREC", "3");
        set_env_or_die("B70_GDN_XMX_NPAIR", "16");
        set_env_or_die("B70_GDN_XMX_SEG", "2048");
        set_env_or_die("B70_GDN_XMX_FUSED", "1");
        const auto& p = b70::kernel_plan::gdn_xmx_plan();
        CHILD_CHECK(!p.enabled && p.min_m == 128 && p.prec == 3 && p.npair == 16 && p.seg_tokens == 2048 && p.fused);
        set_env_or_die("B70_GDN_XMX", "1");
        CHILD_CHECK(!b70::kernel_plan::gdn_xmx_plan().enabled);
    });
    check_isolated("xebit4_plan independent w8g switches and dynamic chunk_cap", [&] {
        clear_73b1_env();
        set_env_or_die("B70_XEBIT4_W8G_DENSE", "0");
        set_env_or_die("B70_XEBIT4_W8G_MOE", "0");
        const auto p1 = b70::kernel_plan::xebit4_plan();
        CHILD_CHECK(!p1.w8g_dense && p1.w8g_shexp && !p1.w8g_moe);
        set_env_or_die("B70_VERIFY_CHUNK", "3");
        {
            b70::VerifyScope outer;
            {
                b70::VerifyScope inner(false);
                const auto p2 = b70::kernel_plan::xebit4_plan();
                CHILD_CHECK(p2.verify && p2.verify_chunk == b70::verify_chunk_width());
                CHILD_CHECK(p2.chunk_cap(8, 8) == b70::verify_chunk_cap(8, 8));
                CHILD_CHECK(p2.chunk_cap(2, 8) == b70::verify_chunk_cap(2, 8));
                CHILD_CHECK(p2.chunk_cap(8, 2) == b70::verify_chunk_cap(8, 2));
            }
            CHILD_CHECK(b70::kernel_plan::xebit4_plan().verify);
        }
        CHILD_CHECK(!b70::kernel_plan::xebit4_plan().verify);
    });
    check_isolated("qsa_plan and ops_dispatch_plan cross-specialization independence", [&] {
        clear_73b1_env();
        const auto pf = b70::kernel_plan::ops_dispatch_plan<false>();
        CHILD_CHECK(pf.fa2_xmx && pf.fa2_esimd && pf.fa_xmx.allows(false) && pf.qsa.score_fast && pf.qsa.sparse_fast);
        CHILD_CHECK(pf.fd_gqa8 && pf.flash_decode && pf.flash_decode_wide && pf.xmx_sparse_attn);
        set_env_or_die("B70_FA2_XMX", "0");
        set_env_or_die("B70_FA2_ESIMD", "0");
        set_env_or_die("B70_FA_XMX_Q8", "0");
        set_env_or_die("B70_FD_GQA8", "0");
        set_env_or_die("B70_FLASH_DECODE", "0");
        set_env_or_die("B70_FLASH_DECODE_WIDE", "0");
        set_env_or_die("B70_QSA_SPARSE_FAST", "0");
        set_env_or_die("B70_QSA_SCORE_FAST", "0");
        set_env_or_die("B70_ESIMD_DECODE", "0");
        // Shared switches stay latched from <false>(), while per-Q8_KV switches reflect new env on <true>().
        const auto pt = b70::kernel_plan::ops_dispatch_plan<true>();
        CHILD_CHECK(!pt.fa2_xmx && !pt.fa2_esimd && !pt.fa_xmx.q8 && !pt.fa_xmx.allows(true));
        CHILD_CHECK(!pt.fd_gqa8 && !pt.flash_decode && !pt.flash_decode_wide);
        CHILD_CHECK(pt.qsa.score_fast && !pt.qsa.sparse_fast);
        CHILD_CHECK(pt.esimd_decode);
        CHILD_CHECK(b70::kernel_plan::ops_dispatch_plan<false>().fa2_xmx);
        CHILD_CHECK(b70::kernel_plan::ops_dispatch_plan<false>().qsa.sparse_fast);
        {
            b70::VerifyScope v;
            CHILD_CHECK(b70::kernel_plan::ops_dispatch_plan<true>().verify);
            CHILD_CHECK(b70::kernel_plan::ops_dispatch_plan<true>().family_rows(8) == 1);
        }
        CHILD_CHECK(!b70::kernel_plan::ops_dispatch_plan<true>().verify);
    });
    check_isolated("ops_dispatch_plan xmx_sparse_attn fallback to B70_XMX_PREFILL", [&] {
        clear_73b1_env();
        set_env_or_die("B70_XMX_PREFILL", "0");
        CHILD_CHECK(!b70::kernel_plan::ops_dispatch_plan<false>().xmx_sparse_attn);
    });
    check_isolated("ops_dispatch_plan explicit B70_XMX_SPARSE_ATTN overrides B70_XMX_PREFILL", [&] {
        clear_73b1_env();
        set_env_or_die("B70_XMX_PREFILL", "0");
        set_env_or_die("B70_XMX_SPARSE_ATTN", "1");
        CHILD_CHECK(b70::kernel_plan::ops_dispatch_plan<false>().xmx_sparse_attn);
    });

    std::printf("PASS ikc_phase2b plan_config: %d checks, %d forked cases, %d failures\n",
                checks, isolated_cases, failures);
    return failures == 0 ? 0 : 1;
}
