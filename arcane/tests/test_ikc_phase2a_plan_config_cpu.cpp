// SPDX-License-Identifier: MIT-0
// Zero-GPU, zero-SYCL tests for runtime/kernel_plan_types.hpp, runtime/kernel_plan_config.hpp and
// runtime/xebit4_tp_mode.hpp. Latched readers are exercised in fresh fork() children so each child
// observes only its own environment on first call.

#include "../include/runtime/kernel_plan_types.hpp"
#include "../include/runtime/kernel_plan_config.hpp"
#include "../include/runtime/xebit4_tp_mode.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>

namespace {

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

#define CHILD_EXPECT(cond)                                                              \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "CHILD FAIL line %d: %s\n", __LINE__, #cond);           \
            return false;                                                               \
        }                                                                               \
    } while (0)

bool set_env(const char* name, const char* value) { return ::setenv(name, value, 1) == 0; }
bool unset_env(const char* name) { return ::unsetenv(name) == 0; }

void check_isolated(const char* label, bool (*fn)()) {
    ++checks;
    ++isolated_cases;
    ::pid_t pid = ::fork();
    if (pid < 0) {
        std::perror("fork");
        std::exit(2);
    }
    if (pid == 0) {
        const bool ok = fn();
        ::_exit(ok ? 0 : 1);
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

bool clear_fa_xmx_env() {
    return unset_env("B70_FA_XMX") && unset_env("B70_FA_XMX_EXT") && unset_env("B70_FA_XMX_Q8");
}

} // namespace

int main() {
    using namespace b70;
    using namespace b70::kernel_plan;

    // 1. Plain plan struct defaults and GqaFaXmxPlan::allows() truth table.
    {
        const GqaFaXmxPlan fa{};
        CHECK(fa.fa_xmx && fa.ext && fa.q8);
        CHECK(fa.allows(false) && fa.allows(true));
        for (int mask = 0; mask < 8; ++mask) {
            const GqaFaXmxPlan p{bool(mask & 4), bool(mask & 2), bool(mask & 1)};
            CHECK(p.allows(false) == (p.fa_xmx && p.ext));
            CHECK(p.allows(true) == (p.fa_xmx && p.ext && p.q8));
        }
        const DenseDpasPlan dense{};
        CHECK(dense.prefill_mt && dense.bounded_tail && !dense.verify);
        const KquantDownPlan down{};
        CHECK(down.grouped_nt2 && down.k45_nt2);
    }

    // 2. Latched readers, each in a fresh child process with a clean environment.
    check_isolated("fa2_esimd unset + latched", [] {
        CHILD_EXPECT(unset_env("B70_FA2_ESIMD"));
        CHILD_EXPECT(fa2_esimd_enabled<false>());
        CHILD_EXPECT(set_env("B70_FA2_ESIMD", "0"));
        CHILD_EXPECT(fa2_esimd_enabled<false>());
        return true;
    });
    check_isolated("fa2_esimd cross-specialization latch independence", [] {
        CHILD_EXPECT(unset_env("B70_FA2_ESIMD"));
        CHILD_EXPECT(fa2_esimd_enabled<false>());
        CHILD_EXPECT(set_env("B70_FA2_ESIMD", "0"));
        CHILD_EXPECT(fa2_esimd_enabled<false>());
        CHILD_EXPECT(!fa2_esimd_enabled<true>());
        CHILD_EXPECT(set_env("B70_FA2_ESIMD", "1"));
        CHILD_EXPECT(!fa2_esimd_enabled<true>());
        return true;
    });
    check_isolated("fa2_esimd 0", [] {
        CHILD_EXPECT(set_env("B70_FA2_ESIMD", "0"));
        CHILD_EXPECT(!fa2_esimd_enabled<false>());
        CHILD_EXPECT(set_env("B70_FA2_ESIMD", "1"));
        CHILD_EXPECT(!fa2_esimd_enabled<false>());
        return true;
    });
    check_isolated("fa2_esimd empty and false are on", [] {
        CHILD_EXPECT(set_env("B70_FA2_ESIMD", ""));
        CHILD_EXPECT(fa2_esimd_enabled<false>());
        return true;
    });
    check_isolated("fa2_esimd literal false is on", [] {
        CHILD_EXPECT(set_env("B70_FA2_ESIMD", "false"));
        return fa2_esimd_enabled<false>();
    });
    check_isolated("gqa_splitk unset + latched", [] {
        CHILD_EXPECT(unset_env("B70_GQA_SPLITK"));
        CHILD_EXPECT(gqa_splitk_enabled());
        CHILD_EXPECT(set_env("B70_GQA_SPLITK", "0"));
        CHILD_EXPECT(gqa_splitk_enabled());
        CHILD_EXPECT(b70::detail::gqa_splitk_enabled());
        return true;
    });
    check_isolated("gqa_splitk prefix rules", [] {
        // Individual prefix checks run via nested forks from this single-threaded child so each latches fresh.
        struct Case { const char* v; bool want; };
        const Case cases[] = {{"0", false}, {"00", false}, {"false", false}, {"False", false},
                              {"F", false}, {"f", false}, {"", true}, {"off", true}, {"1", true}};
        for (const auto& c : cases) {
            ::pid_t p = ::fork();
            if (p == 0) {
                if (!set_env("B70_GQA_SPLITK", c.v)) ::_exit(2);
                ::_exit(gqa_splitk_enabled() == c.want ? 0 : 1);
            }
            int st = 0;
            if (p < 0 || ::waitpid(p, &st, 0) != p || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                CHILD_EXPECT(false);
            }
        }
        return true;
    });
    check_isolated("gqa_fa_xmx_plan unset defaults + latched", [] {
        CHILD_EXPECT(clear_fa_xmx_env());
        const GqaFaXmxPlan p = gqa_fa_xmx_plan<false>();
        CHILD_EXPECT(p.fa_xmx && p.ext && p.q8 && p.allows(false) && p.allows(true));
        CHILD_EXPECT(set_env("B70_FA_XMX", "0"));
        CHILD_EXPECT(gqa_fa_xmx_plan<false>().fa_xmx);
        return true;
    });
    check_isolated("gqa_fa_xmx_plan B70_FA_XMX=0", [] {
        CHILD_EXPECT(clear_fa_xmx_env());
        CHILD_EXPECT(set_env("B70_FA_XMX", "0"));
        const GqaFaXmxPlan p = gqa_fa_xmx_plan<false>();
        CHILD_EXPECT(!p.fa_xmx && p.ext && p.q8);
        CHILD_EXPECT(!p.allows(false) && !p.allows(true));
        return true;
    });
    check_isolated("gqa_fa_xmx_plan B70_FA_XMX_EXT=0", [] {
        CHILD_EXPECT(clear_fa_xmx_env());
        CHILD_EXPECT(set_env("B70_FA_XMX_EXT", "0"));
        const GqaFaXmxPlan p = gqa_fa_xmx_plan<false>();
        CHILD_EXPECT(p.fa_xmx && !p.ext && p.q8);
        CHILD_EXPECT(!p.allows(false) && !p.allows(true));
        return true;
    });
    check_isolated("gqa_fa_xmx_plan<false> ignores B70_FA_XMX_Q8=0", [] {
        CHILD_EXPECT(clear_fa_xmx_env());
        CHILD_EXPECT(set_env("B70_FA_XMX_Q8", "0"));
        const GqaFaXmxPlan p = gqa_fa_xmx_plan<false>();
        CHILD_EXPECT(p.fa_xmx && p.ext && p.q8);
        CHILD_EXPECT(p.allows(false));
        return true;
    });
    check_isolated("gqa_fa_xmx_plan<true> B70_FA_XMX_Q8=0", [] {
        CHILD_EXPECT(clear_fa_xmx_env());
        CHILD_EXPECT(set_env("B70_FA_XMX_Q8", "0"));
        const GqaFaXmxPlan p = gqa_fa_xmx_plan<true>();
        CHILD_EXPECT(p.fa_xmx && p.ext && !p.q8);
        CHILD_EXPECT(p.allows(false) && !p.allows(true));
        return true;
    });
    check_isolated("gqa_fa_xmx_plan cross-specialization rollback", [] {
        CHILD_EXPECT(clear_fa_xmx_env());
        const GqaFaXmxPlan pf = gqa_fa_xmx_plan<false>();
        CHILD_EXPECT(pf.fa_xmx && pf.ext && pf.q8);
        CHILD_EXPECT(set_env("B70_FA_XMX_Q8", "0"));
        CHILD_EXPECT(set_env("B70_FA_XMX", "0"));
        CHILD_EXPECT(gqa_fa_xmx_plan<false>().fa_xmx);
        const GqaFaXmxPlan pq = gqa_fa_xmx_plan<true>();
        CHILD_EXPECT(!pq.fa_xmx && pq.ext && !pq.q8);
        CHILD_EXPECT(!pq.allows(true));
        CHILD_EXPECT(set_env("B70_FA_XMX_Q8", "1"));
        CHILD_EXPECT(!gqa_fa_xmx_plan<true>().q8);
        return true;
    });
    check_isolated("gqa_fa_xmx_plan empty env uses default true", [] {
        CHILD_EXPECT(clear_fa_xmx_env());
        CHILD_EXPECT(set_env("B70_FA_XMX", ""));
        CHILD_EXPECT(set_env("B70_FA_XMX_EXT", ""));
        CHILD_EXPECT(set_env("B70_FA_XMX_Q8", ""));
        const GqaFaXmxPlan p = gqa_fa_xmx_plan<true>();
        return p.fa_xmx && p.ext && p.q8;
    });
    check_isolated("gguf_fast_esimd unset + latched", [] {
        CHILD_EXPECT(unset_env("B70_GGUF_FAST_ESIMD"));
        CHILD_EXPECT(gguf_fast_esimd_enabled());
        CHILD_EXPECT(set_env("B70_GGUF_FAST_ESIMD", "0"));
        CHILD_EXPECT(gguf_fast_esimd_enabled());
        return true;
    });
    check_isolated("gguf_fast_esimd 0", [] {
        CHILD_EXPECT(set_env("B70_GGUF_FAST_ESIMD", "0"));
        return !gguf_fast_esimd_enabled();
    });
    check_isolated("gguf_fast_esimd empty keeps default true", [] {
        CHILD_EXPECT(set_env("B70_GGUF_FAST_ESIMD", ""));
        return gguf_fast_esimd_enabled();
    });
    check_isolated("gguf_fast_esimd nonzero atoi on", [] {
        CHILD_EXPECT(set_env("B70_GGUF_FAST_ESIMD", "2"));
        return gguf_fast_esimd_enabled();
    });

    // 3. Per-call readers in the parent process: changing env between calls must take effect.
    {
        const char* vit_vars[] = {"B70_VIT_GPU_PREPROC", "B70_VIT_XMX"};
        for (const char* var : vit_vars) {
            CHECK(unset_env(var));
            bool first = (std::strcmp(var, "B70_VIT_GPU_PREPROC") == 0)
                             ? vit_gpu_preproc_enabled()
                             : vit_xmx_enabled();
            CHECK(first);
            CHECK(set_env(var, "0"));
            CHECK(!(std::strcmp(var, "B70_VIT_GPU_PREPROC") == 0 ? vit_gpu_preproc_enabled()
                                                                 : vit_xmx_enabled()));
            CHECK(set_env(var, ""));
            CHECK((std::strcmp(var, "B70_VIT_GPU_PREPROC") == 0 ? vit_gpu_preproc_enabled()
                                                               : vit_xmx_enabled()));
            CHECK(set_env(var, "false"));
            CHECK((std::strcmp(var, "B70_VIT_GPU_PREPROC") == 0 ? vit_gpu_preproc_enabled()
                                                               : vit_xmx_enabled()));
            CHECK(unset_env(var));
        }
    }
    {
        CHECK(unset_env("B70_KQUANT_GROUPED_DOWN_NT2"));
        CHECK(unset_env("B70_KQUANT_K45_DOWN_NT2"));
        KquantDownPlan p = kquant_down_plan();
        CHECK(p.grouped_nt2 && p.k45_nt2);

        const char* off_texts[] = {"0", "false", "FALSE", "off", "OFF"};
        for (const char* text : off_texts) {
            CHECK(set_env("B70_KQUANT_GROUPED_DOWN_NT2", text));
            p = kquant_down_plan();
            CHECK(!p.grouped_nt2 && p.k45_nt2);
        }
        CHECK(set_env("B70_KQUANT_GROUPED_DOWN_NT2", ""));
        CHECK(kquant_down_plan().grouped_nt2);
        CHECK(set_env("B70_KQUANT_GROUPED_DOWN_NT2", "False"));
        CHECK(kquant_down_plan().grouped_nt2);

        CHECK(set_env("B70_KQUANT_GROUPED_DOWN_NT2", "1"));
        CHECK(set_env("B70_KQUANT_K45_DOWN_NT2", "0"));
        p = kquant_down_plan();
        CHECK(p.grouped_nt2 && !p.k45_nt2);
        CHECK(unset_env("B70_KQUANT_GROUPED_DOWN_NT2"));
        CHECK(unset_env("B70_KQUANT_K45_DOWN_NT2"));
    }
    {
        CHECK(unset_env("B70_DENSE_DPAS_PREFILL_MT"));
        CHECK(unset_env("B70_DENSE_DPAS_BOUNDED_TAIL"));
        for (int m : {0, 1, 15, 16, 32}) {
            const DenseDpasPlan p = dense_dpas_plan(m);
            CHECK(p.prefill_mt && p.bounded_tail && !p.verify);
        }

        CHECK(set_env("B70_DENSE_DPAS_PREFILL_MT", "0"));
        CHECK(set_env("B70_DENSE_DPAS_BOUNDED_TAIL", "0"));
        for (int m : {0, 1, 15}) {
            const DenseDpasPlan p = dense_dpas_plan(m);
            CHECK(p.prefill_mt && p.bounded_tail && !p.verify);
        }
        for (int m : {16, 17, 64}) {
            const DenseDpasPlan p = dense_dpas_plan(m);
            CHECK(!p.prefill_mt && !p.bounded_tail && !p.verify);
        }
        CHECK(set_env("B70_DENSE_DPAS_PREFILL_MT", "1"));
        {
            const DenseDpasPlan p = dense_dpas_plan(16);
            CHECK(p.prefill_mt && !p.bounded_tail && !p.verify);
        }

        // VerifyScope forces verify=true and suppresses env-driven prefill/bounded-tail switches for all M.
        {
            VerifyScope outer;
            const DenseDpasPlan pv = dense_dpas_plan(64);
            CHECK(pv.verify && pv.prefill_mt && pv.bounded_tail);
            const DenseDpasPlan pv1 = dense_dpas_plan(1);
            CHECK(pv1.verify && pv1.prefill_mt && pv1.bounded_tail);
            {
                VerifyScope nested_false(false); // prev_ || false keeps verify active
                CHECK(dense_dpas_plan(32).verify);
            }
            CHECK(dense_dpas_plan(32).verify);
        }
        CHECK(!b70::verify_mode_on());
        {
            VerifyScope outer;
            {
                VerifyScope inner;
                CHECK(dense_dpas_plan(8).verify);
            }
            CHECK(dense_dpas_plan(8).verify);
        }
        CHECK(set_env("B70_DENSE_DPAS_PREFILL_MT", "0"));
        CHECK(!dense_dpas_plan(16).verify);
        CHECK(!dense_dpas_plan(16).prefill_mt && !dense_dpas_plan(16).bounded_tail);
        {
            VerifyScope disabled_outside(false);
            CHECK(!dense_dpas_plan(16).verify);
        }
        CHECK(unset_env("B70_DENSE_DPAS_PREFILL_MT"));
        CHECK(unset_env("B70_DENSE_DPAS_BOUNDED_TAIL"));
        CHECK(dense_dpas_plan(16).prefill_mt && dense_dpas_plan(16).bounded_tail);
    }

    // 4. xebit4_tp_mode: xebit4_set_multi_gpu / xebit4_is_multi_gpu with env cap and driver_wg_cap_fixed.
    CHECK(!xebit4_is_multi_gpu());
    CHECK(unset_env("B70_MULTI_GPU_WG_CAP"));
    xebit4_set_multi_gpu(true);
    CHECK(xebit4_is_multi_gpu());
    xebit4_set_multi_gpu(true, true);
    CHECK(!xebit4_is_multi_gpu());
    xebit4_set_multi_gpu(true, false);
    CHECK(xebit4_is_multi_gpu());
    xebit4_set_multi_gpu(false);
    CHECK(!xebit4_is_multi_gpu());

    CHECK(set_env("B70_MULTI_GPU_WG_CAP", "0"));
    xebit4_set_multi_gpu(true, false);
    CHECK(!xebit4_is_multi_gpu());
    xebit4_set_multi_gpu(true, true);
    CHECK(!xebit4_is_multi_gpu());

    CHECK(set_env("B70_MULTI_GPU_WG_CAP", "1"));
    xebit4_set_multi_gpu(true, false);
    CHECK(xebit4_is_multi_gpu());
    xebit4_set_multi_gpu(true, true);
    CHECK(xebit4_is_multi_gpu());
    xebit4_set_multi_gpu(false, false);
    CHECK(!xebit4_is_multi_gpu());

    CHECK(set_env("B70_MULTI_GPU_WG_CAP", ""));
    xebit4_set_multi_gpu(true, true);
    CHECK(!xebit4_is_multi_gpu());
    xebit4_set_multi_gpu(true, false);
    CHECK(xebit4_is_multi_gpu());

    CHECK(unset_env("B70_MULTI_GPU_WG_CAP"));
    xebit4_set_multi_gpu(false);
    CHECK(!xebit4_is_multi_gpu());

    std::printf("test_ikc_phase2a_plan_config_cpu: checks=%d (isolated_cases=%d) failures=%d\n",
                checks, isolated_cases, failures);
    return failures == 0 ? 0 : 1;
}
