// test_dsv41_mxfp4_mixed_stripe_cpu.cpp — Issue #611 (Wave-26V Track B): DeepSeek V4.1 MXFP4 striping must
// match the exact layout the MXFP4 down reader consumes.
//
// Before #611, sync_moe_xmx_layout set e.mxfp4_striped for any bank with a strippable MXFP4 tensor — including
// admitted mixed banks such as Q4_K gate/up + MXFP4 down. Those banks reach run_mxfp4_experts with dpas=false
// (Lossless, or the non-DPAS gate/up path in Balanced/Speed), and run_mxfp4_experts throws on
// "striped MXFP4 bank on the scalar kernels".
//
// This test compiles the production helper dsv41_mxfp4_bank_striped from deepseek41_graph.hpp directly (host-only
// build, no SYCL, no GPU) together with the real mxfp4_striped_enabled() and mxfp4_striped_eligible() from
// xe2_dsv41_mxfp4_moe.hpp.
//
// Build & run from the repository root (single g++ line):
//   g++ -std=c++20 -Wall -Wextra -Werror -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/include/kernels/moe arcane/tests/test_dsv41_mxfp4_mixed_stripe_cpu.cpp -o /tmp/test_dsv41_mxfp4_mixed_stripe_cpu
//   /tmp/test_dsv41_mxfp4_mixed_stripe_cpu

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif

#include "gguf.hpp"
#include "dsv41_plan_config.hpp"
#include "../src/models/deepseek41_graph.hpp"
#include "../include/kernels/moe/xe2_dsv41_mxfp4_moe.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace gd = b70::dsv41_graph_detail;
namespace mxm = b70::dsv41_mxfp4_moe;
using b70::GGML_BF16;
using b70::GGML_IQ1_M;
using b70::GGML_IQ1_S;
using b70::GGML_IQ2_S;
using b70::GGML_IQ2_XS;
using b70::GGML_IQ2_XXS;
using b70::GGML_IQ3_S;
using b70::GGML_IQ3_XXS;
using b70::GGML_MXFP4;
using b70::GGML_Q2_K;
using b70::GGML_Q4_K;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "CHECK failed: %s\n", what);
    }
}

struct EnvGuard {
    std::string key;
    bool had_value;
    std::string old_value;
    explicit EnvGuard(const char* k) : key(k), had_value(std::getenv(k) != nullptr) {
        if (had_value) old_value = std::getenv(k);
    }
    ~EnvGuard() {
        if (had_value) setenv(key.c_str(), old_value.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

// Mirrors ExpertBank's MXFP4 layout bookkeeping in DeepSeek41Graph (can_stripe_mxfp4 + sync_moe_xmx_layout):
// can_stripe_mxfp4 checks every MXFP4 tensor's striped eligibility and expert stride; dsv41_mxfp4_bank_striped
// gates on all-MXFP4 or symmetric DPAS IQ gate/up + MXFP4 down, want_packed, and the env lever (via Dsv41Plan).
struct BankGeom {
    uint32_t gate_type, up_type, down_type;
    const void* gate_ptr;
    const void* up_ptr;
    const void* down_ptr;
    int gn = 0, gk = 0, un = 0, uk = 0, dn = 0, dk = 0;
    size_t ge = 0, ue = 0, de = 0;
};

bool can_stripe_bank(const BankGeom& b) {
    bool any = false;
    struct Item { uint32_t type; const void* ptr; int n; int k; size_t expert_bytes; };
    for (const Item& it : {Item{b.gate_type, b.gate_ptr, b.gn, b.gk, b.ge},
                           Item{b.up_type, b.up_ptr, b.un, b.uk, b.ue},
                           Item{b.down_type, b.down_ptr, b.dn, b.dk, b.de}}) {
        if (it.type != uint32_t(GGML_MXFP4)) continue;
        any = true;
        const size_t expected = size_t(it.n) * b70::dsv41_mxfp4::row_bytes(it.k);
        if (!mxm::mxfp4_striped_eligible(it.ptr, it.n, it.k) || (it.expert_bytes != 0 && it.expert_bytes != expected))
            return false;
    }
    return any;
}

bool bank_stripes(const BankGeom& b, bool want_packed) {
    return gd::dsv41_mxfp4_bank_striped(b.gate_type, b.up_type, b.down_type, want_packed,
                                        mxm::mxfp4_striped_enabled(b70::kernel_plan::dsv41_plan()),
                                        can_stripe_bank(b));
}

BankGeom make_bank(uint32_t g, uint32_t u, uint32_t d, const void* gp, const void* up, const void* dp,
                   int gn = 2304, int gk = 4096, int un = 2304, int uk = 4096, int dn = 4096, int dk = 2304) {
    return BankGeom{g, u, d, gp, up, dp, gn, gk, un, uk, dn, dk};
}

}  // namespace

int main() {
    alignas(64) uint8_t buf[256]{};
    const void* p0 = buf;
    const void* p_misaligned = buf + 1;

    // Quality modes as sync_moe_xmx_layout receives them: Lossless -> want_packed=false,
    // Balanced/Speed (default B70_DSV41_BALANCED_MOE_DPAS) -> want_packed=true.
    constexpr bool kLossless = false, kBalanced = true, kSpeed = true;

    {
        EnvGuard env("B70_DSV41_MXFP4_STRIPED");
        unsetenv("B70_DSV41_MXFP4_STRIPED");
        check(mxm::mxfp4_striped_enabled(b70::kernel_plan::dsv41_plan()),
              "default B70_DSV41_MXFP4_STRIPED is enabled");

        const BankGeom q4k_down_mxfp4 = make_bank(uint32_t(GGML_Q4_K), uint32_t(GGML_Q4_K), uint32_t(GGML_MXFP4), p0, p0, p0);
        // #611 main repro: Q4_K gate/up + MXFP4 down must never stripe in any mode or env setting.
        check(!bank_stripes(q4k_down_mxfp4, kBalanced), "Q4_K/MXFP4 Balanced stays raw");
        check(!bank_stripes(q4k_down_mxfp4, kSpeed), "Q4_K/MXFP4 Speed stays raw");
        check(!bank_stripes(q4k_down_mxfp4, kLossless), "Q4_K/MXFP4 Lossless stays raw");
        setenv("B70_DSV41_MXFP4_STRIPED", "0", 1);
        check(!mxm::mxfp4_striped_enabled(b70::kernel_plan::dsv41_plan()),
              "B70_DSV41_MXFP4_STRIPED=0 parsed off");
        check(!bank_stripes(q4k_down_mxfp4, kBalanced), "Q4_K/MXFP4 Balanced STRIPED=0 stays raw");
        check(!bank_stripes(q4k_down_mxfp4, kSpeed), "Q4_K/MXFP4 Speed STRIPED=0 stays raw");
        check(!bank_stripes(q4k_down_mxfp4, kLossless), "Q4_K/MXFP4 Lossless STRIPED=0 stays raw");
        setenv("B70_DSV41_MXFP4_STRIPED", "1", 1);
        check(!bank_stripes(q4k_down_mxfp4, kBalanced), "Q4_K/MXFP4 Balanced STRIPED=1 still stays raw");

        // Asymmetric MXFP4 gate + Q4_K up + MXFP4 down (and mirror) never stripe.
        unsetenv("B70_DSV41_MXFP4_STRIPED");
        const BankGeom asym1 = make_bank(uint32_t(GGML_MXFP4), uint32_t(GGML_Q4_K), uint32_t(GGML_MXFP4), p0, p0, p0);
        const BankGeom asym2 = make_bank(uint32_t(GGML_Q4_K), uint32_t(GGML_MXFP4), uint32_t(GGML_MXFP4), p0, p0, p0);
        check(!bank_stripes(asym1, kBalanced) && !bank_stripes(asym1, kSpeed) && !bank_stripes(asym1, kLossless),
              "MXFP4/Q4_K/MXFP4 never stripes");
        check(!bank_stripes(asym2, kBalanced) && !bank_stripes(asym2, kSpeed) && !bank_stripes(asym2, kLossless),
              "Q4_K/MXFP4/MXFP4 never stripes");

        // All-MXFP4: Balanced/Speed default stripes, STRIPED=0 does not, Lossless does not.
        const BankGeom all_mx = make_bank(uint32_t(GGML_MXFP4), uint32_t(GGML_MXFP4), uint32_t(GGML_MXFP4), p0, p0, p0);
        check(bank_stripes(all_mx, kBalanced), "all-MXFP4 Balanced default stripes");
        check(bank_stripes(all_mx, kSpeed), "all-MXFP4 Speed default stripes");
        check(!bank_stripes(all_mx, kLossless), "all-MXFP4 Lossless does not stripe");
        setenv("B70_DSV41_MXFP4_STRIPED", "0", 1);
        check(!bank_stripes(all_mx, kBalanced), "all-MXFP4 Balanced STRIPED=0 raw");
        check(!bank_stripes(all_mx, kSpeed), "all-MXFP4 Speed STRIPED=0 raw");
        check(!bank_stripes(all_mx, kLossless), "all-MXFP4 Lossless STRIPED=0 raw");
        unsetenv("B70_DSV41_MXFP4_STRIPED");

        // Ineligible MXFP4 down tensors: small N/K, unaligned N/K, SLM tile overflow, misaligned pointer.
        struct BadCase { int dn, dk; const void* dp; const char* name; };
        const BadCase bad_down[] = {
            {16, 2304, p0, "down N=16 (<32)"},
            {48, 2304, p0, "down N=48 (%32 != 0)"},
            {4096, 64, p0, "down K=64 (<128)"},
            {4096, 192, p0, "down K=192 (%128 != 0)"},
            {4096, 8192, p0, "down K=8192 (striped tile exceeds 64 KiB SLM)"},
            {4096, 2304, p_misaligned, "down pointer misaligned (not 64B)"},
        };
        for (const auto& bc : bad_down) {
            check(!mxm::mxfp4_striped_eligible(bc.dp, bc.dn, bc.dk), bc.name);
            const BankGeom b = make_bank(uint32_t(GGML_MXFP4), uint32_t(GGML_MXFP4), uint32_t(GGML_MXFP4), p0, p0,
                                         bc.dp, 2304, 4096, 2304, 4096, bc.dn, bc.dk);
            check(!bank_stripes(b, kBalanced), bc.name);
            check(!bank_stripes(b, kSpeed), bc.name);
        }
        // Tile-size boundary: K=7680 -> 240*272 = 65280 <= 65536 fits, K=7808 -> 244*272 = 66368 > 65536 does not.
        check(mxm::mxfp4_striped_eligible(p0, 4096, 7680), "down K=7680 fits striped SLM tile");
        check(!mxm::mxfp4_striped_eligible(p0, 4096, 7808), "down K=7808 exceeds striped SLM tile");
        // Misaligned gate or up also blocks an all-MXFP4 bank from striping.
        const BankGeom bad_g = make_bank(uint32_t(GGML_MXFP4), uint32_t(GGML_MXFP4), uint32_t(GGML_MXFP4),
                                         p_misaligned, p0, p0);
        check(!bank_stripes(bad_g, kBalanced), "misaligned MXFP4 gate blocks striping");

        // Symmetric DPAS IQ gate/up + MXFP4 down (UD-Q3_K_XL Wave-25R): MUST stripe in Balanced/Speed, raw in Lossless / STRIPED=0.
        const BankGeom iq3xxs_mx = make_bank(uint32_t(GGML_IQ3_XXS), uint32_t(GGML_IQ3_XXS), uint32_t(GGML_MXFP4), p0, p0, p0);
        const BankGeom iq2s_mx = make_bank(uint32_t(GGML_IQ2_S), uint32_t(GGML_IQ2_S), uint32_t(GGML_MXFP4), p0, p0, p0);
        check(bank_stripes(iq3xxs_mx, kBalanced) && bank_stripes(iq3xxs_mx, kSpeed) && !bank_stripes(iq3xxs_mx, kLossless),
              "IQ3_XXS/IQ3_XXS/MXFP4 stripes in Balanced/Speed only");
        check(bank_stripes(iq2s_mx, kBalanced) && bank_stripes(iq2s_mx, kSpeed) && !bank_stripes(iq2s_mx, kLossless),
              "IQ2_S/IQ2_S/MXFP4 stripes in Balanced/Speed only");
        // Explicit MXFP4/MXFP4/Q4_K down must never stripe.
        const BankGeom mx_q4k_dn = make_bank(uint32_t(GGML_MXFP4), uint32_t(GGML_MXFP4), uint32_t(GGML_Q4_K), p0, p0, p0);
        check(!bank_stripes(mx_q4k_dn, kBalanced) && !bank_stripes(mx_q4k_dn, kSpeed) && !bank_stripes(mx_q4k_dn, kLossless),
              "MXFP4/MXFP4/Q4_K never stripes");
        // Expert stride mismatch blocks striping.
        BankGeom bad_stride = all_mx;
        bad_stride.de = size_t(all_mx.dn) * b70::dsv41_mxfp4::row_bytes(all_mx.dk) + 64u;
        check(!bank_stripes(bad_stride, kBalanced), "down expert_bytes stride mismatch blocks striping");

        // Exhaustive type/format/mode/eligibility sweep: predicate matches all-MXFP4 or symmetric DPAS IQ + MXFP4 down.
        const uint32_t types[] = {uint32_t(GGML_MXFP4), uint32_t(GGML_Q4_K), uint32_t(GGML_Q2_K),
                                  uint32_t(GGML_IQ2_XXS), uint32_t(GGML_IQ3_XXS), uint32_t(GGML_IQ2_S),
                                  uint32_t(GGML_BF16), 0u, 999u};
        auto is_dpas_iq = [](uint32_t t) {
            return t == uint32_t(GGML_IQ1_S) || t == uint32_t(GGML_IQ1_M) ||
                   t == uint32_t(GGML_IQ2_XXS) || t == uint32_t(GGML_IQ2_XS) ||
                   t == uint32_t(GGML_IQ2_S) || t == uint32_t(GGML_IQ3_XXS) ||
                   t == uint32_t(GGML_IQ3_S);
        };
        long combinations = 0;
        for (uint32_t g : types)
            for (uint32_t u : types)
                for (uint32_t d : types)
                    for (bool want_packed : {kLossless, kBalanced})
                        for (bool enabled : {false, true})
                            for (bool elig : {false, true}) {
                                ++combinations;
                                const bool got = gd::dsv41_mxfp4_bank_striped(g, u, d, want_packed, enabled, elig);
                                const bool gu_ok = (g == uint32_t(GGML_MXFP4) && u == uint32_t(GGML_MXFP4)) ||
                                                   (g == u && is_dpas_iq(g));
                                const bool want = want_packed && enabled && elig && d == uint32_t(GGML_MXFP4) && gu_ok;
                                if (got != want) {
                                    check(false, "sweep mismatch");
                                } else {
                                    ++g_checks;
                                }
                            }
        check(combinations == 9 * 9 * 9 * 2 * 2 * 2, "exhaustive sweep size");
        // Non-DPAS / asymmetric gate/up + MXFP4 down never stripes even when eligible in Balanced.
        for (uint32_t g : types)
            for (uint32_t u : types) {
                const BankGeom mixed = make_bank(g, u, uint32_t(GGML_MXFP4), p0, p0, p0);
                const bool gu_ok = (g == uint32_t(GGML_MXFP4) && u == uint32_t(GGML_MXFP4)) ||
                                   (g == u && is_dpas_iq(g));
                check(!bank_stripes(mixed, kBalanced) || gu_ok,
                      "non-DPAS or asymmetric gate/up cannot produce a striped bank in Balanced");
            }
    }

    std::printf("test_dsv41_mxfp4_mixed_stripe_cpu: checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
