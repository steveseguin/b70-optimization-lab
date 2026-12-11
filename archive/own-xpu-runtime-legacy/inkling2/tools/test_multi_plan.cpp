#define INK_WIDE_MULTI 1
#include "../src/multi_plan.hpp"
#define INK_XQ_WIDE_HOST_ONLY
#include "../src/xmx_q_wide.hpp"

#include <climits>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace ink::multi;
namespace xw = ink::xw;
namespace xdw = ink::xdw;
namespace xqw = ink::xqw;

static int checks = 0;

static void check(bool ok, const std::string &what) {
    ++checks;
    if (!ok) throw std::runtime_error("test_multi_plan: " + what);
}

template <class F> static void must_throw(F &&f, const std::string &what) {
    bool caught = false;
    try { f(); } catch (const std::exception &) { caught = true; }
    check(caught, what);
}

static void test_wide_config() {
    check(parse_bool("INK_WIDE_MOE", nullptr, true) && parse_bool("INK_WIDE_MOE", nullptr, false) == false,
          "absent bool uses its default");
    check(!parse_bool("INK_WIDE_MOE", "0", true) && parse_bool("INK_WIDE_MOE", "1", false), "exact bool spellings");
    for (const char *v : {"", "00", "01", "2", "-1", "true", "auto", " 1", "1 ", "1x"})
        must_throw([&] { (void)parse_bool("INK_WIDE_MOE", v, true); }, "invalid INK_WIDE_MOE spelling");
    check(parse_ring9(nullptr) == Ring9Mode::Auto && parse_ring9("auto") == Ring9Mode::Auto, "default ring9 auto");
    check(parse_ring9("0") == Ring9Mode::Off && parse_ring9("1") == Ring9Mode::On, "exact ring9 spellings");
    for (const char *v : {"", "00", "01", "2", "-1", "true", "AUTO", " automatic", "auto ", "1x"})
        must_throw([&] { (void)parse_ring9(v); }, "invalid INK_RING9 spelling");
    const Ring9Estimate forced_estimate;
    check(!plan_ring9(Ring9Mode::Off, forced_estimate) && plan_ring9(Ring9Mode::On, forced_estimate),
          "explicit ring9 modes never depend on the memory estimate");
    check(!wide_moe_rows(8) && wide_moe_rows(9) && wide_moe_rows(32) && !wide_moe_rows(33), "wide MoE/XQ row gate");
    for (int n = -1; n <= 40; ++n)
        check(wide_moe_rows(n) == (n >= 9 && n <= 32), "INK_WIDE_XQ eligible row gate 9..32");
    check(parse_wide_dense(nullptr) == 2, "absent INK_WIDE_DENSE is 2 (fused)");
    check(parse_wide_dense("0") == 0 && parse_wide_dense("1") == 1 && parse_wide_dense("2") == 2, "exact INK_WIDE_DENSE spellings");
    for (const char *v : {"", "3", "9", "-1", "00", "02", "20", "2 ", " 2", "+2", "2x", "auto", "true", "on", "fused"})
        must_throw([&] { (void)parse_wide_dense(v); }, "invalid INK_WIDE_DENSE spelling");

    const char *const keys[] = {"INK_WIDE_MOE", "INK_WIDE_FULLK", "INK_WIDE_FULLK_V3", "INK_WIDE_XQ", "INK_WIDE_OUT", "INK_WIDE_PREP", "INK_WIDE_CTL3", "INK_WIDE_Q6_OUT", "INK_CTL_WIDE_FUSED", "INK_CTL_WIDE_PACK16", "INK_WIDE_ROUTER", "INK_WIDE_EJ_TAIL", "INK_WIDE_ATTN_WIN", "INK_WIDE_ATTN_PREP", "INK_SPLIT_PIPE", "INK_RING9", "INK_SWA_CS1", "INK_WIDE_DENSE"};
    for (const char *k : keys) check(unsetenv(k) == 0, "unset wide env");
    WideConfig c = wide_config_from_env();
    check(c.wide_moe && c.wide_fullk && c.wide_fullk_v3 && c.wide_xq && c.wide_out && c.wide_ctl3 &&
              c.wide_q6_out && c.ctl_wide_fused && c.ctl_wide_pack16 && c.wide_router && c.wide_ej_tail &&
              c.wide_attn_win && c.wide_attn_prep &&
              c.ring9 == Ring9Mode::Auto && c.swa_cs1 && c.wide_dense == 2,
          "wide env defaults (MoE/FullK/FullKV3/XQ/Out/Ctl3/Q6Out/CtlWideFused/CtlWidePack16/WideRouter/WideEjTail/WideAttnWin/WideAttnPrep/CS1 on, wide dense 2)");
    check(WideConfig{}.wide_fullk && WideConfig{}.wide_fullk_v3 && WideConfig{}.wide_xq && WideConfig{}.wide_out &&
              WideConfig{}.wide_ctl3 && WideConfig{}.wide_q6_out && WideConfig{}.ctl_wide_fused &&
              WideConfig{}.ctl_wide_pack16 && WideConfig{}.wide_router && WideConfig{}.wide_ej_tail &&
              WideConfig{}.wide_attn_win && WideConfig{}.wide_attn_prep &&
              WideConfig{}.swa_cs1 && WideConfig{}.wide_dense == 2,
          "WideConfig member defaults");
    for (int n = -1; n <= 40; ++n) {
        check(wide_out_rows(n) == (n >= 9 && n <= 32), "INK_WIDE_OUT eligible row gate 9..32");
        check(wide_out_paired(n) == (n > 16), "INK_WIDE_OUT paired DenseT2 gate >16");
        check(wide_attn_win_rows(n, false) == (n >= 16 && n <= 32), "INK_WIDE_ATTN_WIN MASK row gate 16..32");
        check(wide_attn_win_rows(n, true) == (n >= 9 && n <= 32), "INK_WIDE_ATTN_WIN RING9 row gate 9..32");
        check(wide_attn_prep_rows(n) == (n >= 20 && n <= 32), "INK_WIDE_ATTN_PREP row gate 20..32");
    }
    check(setenv("INK_WIDE_MOE", "0", 1) == 0 && setenv("INK_WIDE_FULLK", "0", 1) == 0 &&
              setenv("INK_WIDE_FULLK_V3", "0", 1) == 0 && setenv("INK_WIDE_XQ", "0", 1) == 0 &&
              setenv("INK_WIDE_OUT", "0", 1) == 0 && setenv("INK_WIDE_CTL3", "0", 1) == 0 &&
              setenv("INK_WIDE_Q6_OUT", "0", 1) == 0 && setenv("INK_CTL_WIDE_FUSED", "0", 1) == 0 &&
              setenv("INK_CTL_WIDE_PACK16", "0", 1) == 0 && setenv("INK_WIDE_ROUTER", "0", 1) == 0 &&
              setenv("INK_WIDE_EJ_TAIL", "0", 1) == 0 && setenv("INK_WIDE_ATTN_WIN", "0", 1) == 0 &&
              setenv("INK_WIDE_ATTN_PREP", "0", 1) == 0 &&
              setenv("INK_RING9", "1", 1) == 0 && setenv("INK_SWA_CS1", "0", 1) == 0 &&
              setenv("INK_WIDE_DENSE", "0", 1) == 0,
          "set wide env");
    c = wide_config_from_env();
    check(!c.wide_moe && !c.wide_fullk && !c.wide_fullk_v3 && !c.wide_xq && !c.wide_out && !c.wide_ctl3 &&
              !c.wide_q6_out && !c.ctl_wide_fused && !c.ctl_wide_pack16 && !c.wide_router && !c.wide_ej_tail &&
              !c.wide_attn_win && !c.wide_attn_prep &&
              c.ring9 == Ring9Mode::On && !c.swa_cs1 && c.wide_dense == 0,
          "wide env values (all wide switches off, CS2, wide dense off)");
    check(setenv("INK_WIDE_FULLK", "1", 1) == 0 && setenv("INK_WIDE_FULLK_V3", "1", 1) == 0 &&
              setenv("INK_WIDE_OUT", "1", 1) == 0 && setenv("INK_WIDE_CTL3", "1", 1) == 0 &&
              setenv("INK_WIDE_Q6_OUT", "1", 1) == 0 && setenv("INK_CTL_WIDE_FUSED", "1", 1) == 0 &&
              setenv("INK_CTL_WIDE_PACK16", "1", 1) == 0 && setenv("INK_WIDE_ROUTER", "1", 1) == 0 &&
              setenv("INK_WIDE_EJ_TAIL", "1", 1) == 0 && setenv("INK_WIDE_ATTN_WIN", "1", 1) == 0 &&
              setenv("INK_WIDE_ATTN_PREP", "1", 1) == 0 &&
              wide_config_from_env().wide_fullk && wide_config_from_env().wide_fullk_v3 &&
              wide_config_from_env().wide_out && wide_config_from_env().wide_ctl3 &&
              wide_config_from_env().wide_q6_out && wide_config_from_env().ctl_wide_fused &&
              wide_config_from_env().ctl_wide_pack16 && wide_config_from_env().wide_router &&
              wide_config_from_env().wide_ej_tail && wide_config_from_env().wide_attn_win &&
              wide_config_from_env().wide_attn_prep,
          "explicit wide bool flags = 1");
    check(setenv("INK_WIDE_ROUTER", "0", 1) == 0 && setenv("INK_WIDE_EJ_TAIL", "1", 1) == 0 &&
              !wide_config_from_env().wide_router && wide_config_from_env().wide_ej_tail,
          "orthogonal kill-switch: INK_WIDE_ROUTER=0, INK_WIDE_EJ_TAIL=1");
    check(setenv("INK_WIDE_ROUTER", "1", 1) == 0 && setenv("INK_WIDE_EJ_TAIL", "0", 1) == 0 &&
              wide_config_from_env().wide_router && !wide_config_from_env().wide_ej_tail,
          "orthogonal kill-switch: INK_WIDE_ROUTER=1, INK_WIDE_EJ_TAIL=0");
    check(setenv("INK_WIDE_ATTN_WIN", "0", 1) == 0 && setenv("INK_WIDE_ATTN_PREP", "1", 1) == 0 &&
              !wide_config_from_env().wide_attn_win && wide_config_from_env().wide_attn_prep,
          "orthogonal kill-switch: INK_WIDE_ATTN_WIN=0, INK_WIDE_ATTN_PREP=1");
    check(setenv("INK_WIDE_ATTN_WIN", "1", 1) == 0 && setenv("INK_WIDE_ATTN_PREP", "0", 1) == 0 &&
              wide_config_from_env().wide_attn_win && !wide_config_from_env().wide_attn_prep,
          "orthogonal kill-switch: INK_WIDE_ATTN_WIN=1, INK_WIDE_ATTN_PREP=0");
    for (const char *bad_key : {"INK_WIDE_FULLK", "INK_WIDE_FULLK_V3", "INK_WIDE_OUT", "INK_WIDE_CTL3",
                                "INK_WIDE_Q6_OUT", "INK_CTL_WIDE_FUSED", "INK_CTL_WIDE_PACK16",
                                "INK_WIDE_ROUTER", "INK_WIDE_EJ_TAIL",
                                "INK_WIDE_ATTN_WIN", "INK_WIDE_ATTN_PREP"}) {
        for (const char *v : {"", "00", "01", "2", "-1", "true", "auto", " 1", "1 "}) {
            check(setenv(bad_key, v, 1) == 0, "set invalid wide bool flag");
            must_throw([&] { (void)wide_config_from_env(); }, "environment-wide invalid wide bool flag");
        }
        check(unsetenv(bad_key) == 0, "clear wide bool flag");
    }
    check(setenv("INK_WIDE_XQ", "1", 1) == 0 && wide_config_from_env().wide_xq, "explicit INK_WIDE_XQ=1");
    check(setenv("INK_SWA_CS1", "1", 1) == 0 && setenv("INK_WIDE_DENSE", "1", 1) == 0, "set CS1 and one-job wide dense");
    c = wide_config_from_env();
    check(c.swa_cs1 && c.wide_dense == 1, "explicit CS1, one-job wide dense");
    check(setenv("INK_WIDE_DENSE", "2", 1) == 0, "set fused wide dense");
    check(wide_config_from_env().wide_dense == 2, "explicit fused wide dense");
    check(setenv("INK_WIDE_MOE", "", 1) == 0, "set empty wide MoE");
    must_throw([&] { (void)wide_config_from_env(); }, "environment-wide invalid INK_WIDE_MOE");
    check(unsetenv("INK_WIDE_MOE") == 0 && setenv("INK_RING9", "AUTO", 1) == 0, "set invalid ring9");
    must_throw([&] { (void)wide_config_from_env(); }, "environment-wide invalid INK_RING9");
    check(unsetenv("INK_RING9") == 0 && setenv("INK_SWA_CS1", "2", 1) == 0, "set invalid CS1");
    must_throw([&] { (void)wide_config_from_env(); }, "environment-wide invalid INK_SWA_CS1");
    check(setenv("INK_SWA_CS1", "", 1) == 0, "set empty CS1");
    must_throw([&] { (void)wide_config_from_env(); }, "environment-wide empty INK_SWA_CS1");
    check(unsetenv("INK_SWA_CS1") == 0, "clear CS1");
    for (const char *v : {"", "00", "01", "2", "-1", "true", "auto", " 1", "1 ", "1x"}) {
        check(setenv("INK_WIDE_XQ", v, 1) == 0, "set invalid wide XQ");
        must_throw([&] { (void)wide_config_from_env(); }, "environment-wide invalid INK_WIDE_XQ");
    }
    check(unsetenv("INK_WIDE_XQ") == 0, "clear wide XQ");
    for (const char *v : {"3", "", " 2", "2 ", "auto"}) {
        check(setenv("INK_WIDE_DENSE", v, 1) == 0, "set invalid wide dense");
        must_throw([&] { (void)wide_config_from_env(); }, "environment-wide invalid INK_WIDE_DENSE");
    }
    for (const char *k : keys) check(unsetenv(k) == 0, "clear wide env");
}

// INK_WIDE_DENSE's row gate, shapes and the engine's wide parts buffer (engine.hpp xdPw: 4 slots, XE_COLS = 3,072)
static void test_wide_dense_plan() {
    constexpr int XE_COLS = 3072, E = 2304, AO = 3072;
    for (int n = -1; n <= 40; ++n) {
        check(wide_dense_rows(n) == (n >= 9 && n <= 32), "wide dense row gate 9..32");
        if (!wide_dense_rows(n)) {
            check(!wide_pe_fits(n, E, XE_COLS), "no wide parts outside 9..32");
            continue;
        }
        const int s = wide_dense_shape(n);
        check(s == (n <= 16 ? 0 : 3), "wide16<2,1> to 16 tokens, wide32<2,2> past");
        check(xdw::SHAPES[s].nt == 2 && xdw::SHAPES[s].ts == (n <= 16 ? 1 : 2), "the Tier-1 shapes");
        check(xdw::shape_mp(s) == xdw::mp_for(n) && n <= xdw::shape_mp(s), "parts width holds the step");
        for (int cols = 256; cols <= XE_COLS; cols += 256) check(wide_pe_fits(n, cols, XE_COLS), "every input width fits a slot");
        check(!wide_pe_fits(n, 3328, XE_COLS) && !wide_pe_fits(n, 2304 + 128, XE_COLS) && !wide_pe_fits(n, AO, E),
              "wider or unaligned inputs refused");
    }
    // the slot: 3 parts x 32 tokens x 3,072 values, 256-byte multiple; 4 slots
    const size_t slot = wide_pe_slot_elems(XE_COLS);
    check(slot == 3ull * 32 * 3072 && slot == 294912, "wide parts slot elements");
    check(slot * 2 == 589824 && slot * 2 % 256 == 0, "wide parts slot bytes, 256-byte aligned slots");
    check(wide_pe_elems(XE_COLS) == 4 * slot && wide_pe_bytes(XE_COLS) == 2359296, "wide parts buffer: 2.25 MiB");
    // the three distinct 2,304-input attention inputs at 32 tokens (the windowed applications of the repeated passes and
    // the full-attention ones): 3 x (2304 / 16) x 32 tokens x 3 parts x 16 values x 2 B = 1,327,104 B, one slot each
    const size_t pe32 = 3 * xdw::pe_part(32, E) * 2;
    check(pe32 == (size_t)(E / 16) * 32 * 3 * 16 * 2 && 3 * pe32 == 1327104, "three splite<32> inputs");
    check(pe32 <= slot * 2 && 3 * pe32 <= 3 * slot * 2, "each input in its own slot");
    // every value splite<mp> writes and the kernel reads stays inside its slot; splite3's slot stride rule holds
    for (int mp : {16, 32})
        for (int cols = 256; cols <= XE_COLS; cols += 256) {
            const size_t ps = xdw::pe_part(mp, cols), ng = (size_t)cols / 256;
            size_t hi = 0;
            for (size_t g = 0; g < ng; ++g)
                for (int j = 0; j < 8; ++j)
                    for (int st = 0; st < 2; ++st)
                        for (int tl = 0; tl < mp / 8; ++tl) // the kernel's A operand: 8 tokens x 16 values from pe_tile
                            hi = std::max(hi, 2 * ps + xdw::pe_group(mp, (int)g) + xdw::pe_tile(mp, j, st, tl) + 127);
            check(hi == 2 * ps + xdw::pe_index(mp, (int)ng - 1, 7, 1, mp - 1, 15), "the last value read is the last written");
            check(hi < slot && slot >= 3 * ps && slot % 8 == 0, "parts inside the slot, splite3 stride");
        }
    for (int bad : {0, 128, 255, 3328, 4608}) must_throw([&] { (void)wide_pe_slot_elems(bad); }, "invalid wide parts width");
}

static void test_wide_scratch() {
    constexpr int NE = 128, NU = 8, E = 2304, NFF = 1152;
    const WideScratchLayout l16 = wide_scratch_layout(NE, 16 * NU, E, NFF);
    check(l16.p_bytes == 2820096 && l16.hp_bytes == 1410048 && l16.s_bytes == 16920576 && l16.plan_bytes == 3084,
          "B16 wide scratch pieces");
    check(l16.total == 21153804, "B16 wide scratch total");
    const WideScratchLayout l = wide_scratch_layout(NE, 32 * NU, E, NFF);
    check(l.p_bytes == 5654016 && l.hp_bytes == 2827008 && l.s_bytes == 33924096 && l.plan_bytes == 4364,
          "B32 wide scratch pieces");
    check(l.p_off == 0 && l.hp_off == 5654016 && l.s_off == 8481024 && l.plan_off == 42405120,
          "B32 wide scratch offsets");
    check(l.total == 42409484, "B32 wide scratch total");
    check(l.total <= 50728960, "B32 wide scratch fits the existing 48.4 MiB P budget");
    auto disjoint = [](size_t a, size_t an, size_t b, size_t bn) { return a + an <= b || b + bn <= a; };
    check(disjoint(l.p_off, l.p_bytes, l.hp_off, l.hp_bytes) && disjoint(l.p_off, l.p_bytes, l.s_off, l.s_bytes) &&
              disjoint(l.p_off, l.p_bytes, l.plan_off, l.plan_bytes) && disjoint(l.hp_off, l.hp_bytes, l.s_off, l.s_bytes) &&
              disjoint(l.hp_off, l.hp_bytes, l.plan_off, l.plan_bytes) && disjoint(l.s_off, l.s_bytes, l.plan_off, l.plan_bytes),
          "wide scratch ranges are disjoint");
    check(l.p_off % 256 == 0 && l.hp_off % 256 == 0 && l.s_off % 256 == 0 && l.plan_off % 256 == 0 &&
              l.p_off + l.p_bytes <= l.total && l.hp_off + l.hp_bytes <= l.total && l.s_off + l.s_bytes <= l.total &&
              l.plan_off + l.plan_bytes == l.total,
          "wide scratch alignment and bounds");

    std::vector<uint8_t> raw(l.total + 512);
    uint8_t *base = raw.data() + ((256 - reinterpret_cast<uintptr_t>(raw.data()) % 256) % 256);
    WideScratchCarve c = wide_scratch_carve(NE, 32 * NU, E, NFF, base, l.total);
    check(c.P == base + l.p_off && c.Hp == base + l.hp_off && c.S == base + l.s_off, "carved P/Hp/S addresses");
    check(reinterpret_cast<uint8_t *>(c.plan.count) == base + l.plan_off, "carved plan address");
    check(c.plan.cexp == c.plan.count + xw::C_N && c.plan.cs0 == c.plan.cexp + 144 && c.plan.cn == c.plan.cs0 + 144 &&
              c.plan.cp0 == c.plan.cn + 144 && c.plan.spad == c.plan.cp0 + 144 && c.plan.spos == c.plan.spad + 256,
          "plan array carving");
    check(reinterpret_cast<uint8_t *>(c.plan.spos + 256) == base + l.total, "plan arrays end at the allocation bound");
    must_throw([&] { (void)wide_scratch_carve(NE, 32 * NU, E, NFF, base + 1, l.total); }, "unaligned scratch base");
    must_throw([&] { (void)wide_scratch_carve(NE, 32 * NU, E, NFF, base, l.total - 1); }, "short scratch allocation");
    must_throw([&] { (void)wide_scratch_carve(NE, 32 * NU, E, NFF, nullptr, l.total); }, "null scratch allocation");
    must_throw([&] { (void)wide_plan_carve(NE, 32 * NU, base + l.plan_off, l.plan_bytes - 1); }, "short plan allocation");
    must_throw([&] { (void)wide_plan_carve(NE, -1, base + l.plan_off, l.plan_bytes); }, "negative plan kmax");
    must_throw([&] { (void)wide_plan_carve(0, 256, base + l.plan_off, l.plan_bytes); }, "zero plan expert count");
    const WideScratchLayout huge = wide_scratch_layout(NE, 1 << 28, E, NFF);
    check(huge.total > huge.plan_off && huge.p_bytes > 0, "large K=1<<28 layout widens without signed overflow");
    for (int ne : {0, 257}) must_throw([&] { (void)wide_scratch_layout(ne, 256, E, NFF); }, "invalid expert count");
    must_throw([] { (void)wide_scratch_layout(NE, 0, E, NFF); }, "zero slot capacity");
    must_throw([] { (void)wide_scratch_layout(NE, 256, 127, NFF); }, "invalid embedding width");
    must_throw([] { (void)wide_scratch_layout(NE, 256, E, 60); }, "invalid expert FFN width");
    must_throw([] { (void)xw::wide_align256(std::numeric_limits<size_t>::max()); }, "scratch alignment overflow");
}

static void test_wide_xq_scratch() {
    constexpr int NE = 128, NU = 8, E = 2304, NFF = 1152;
    auto disjoint = [](uintptr_t a, size_t an, uintptr_t b, size_t bn) { return a + an <= b || b + bn <= a; };

    // Checked routed-slot overflow guard (including T = 268,435,456 x 8 = 2^31 > INT_MAX).
    check(checked_routed_slots(1, 1) == 1 && checked_routed_slots(32, NU) == 256 &&
              checked_routed_slots(INT_MAX / NU, NU) == (INT_MAX / NU) * NU,
          "valid routed slot counts");
    must_throw([] { (void)checked_routed_slots(268435456, 8); }, "268435456 * 8 overflows int");
    must_throw([] { (void)checked_routed_slots(INT_MAX / 8 + 1, 8); }, "routed slot overflow at INT_MAX/8 + 1");
    must_throw([] { (void)checked_routed_slots(INT_MAX, 2); }, "INT_MAX * 2 overflows int");
    for (int bad : {0, -1, INT_MIN}) {
        must_throw([&] { (void)checked_routed_slots(bad, 8); }, "non-positive token count");
        must_throw([&] { (void)checked_routed_slots(8, bad); }, "non-positive n_used");
    }

    // Exercise the production offset planner across all 4 (wide_moe, wide_xq) combinations at T = 9..512.
    for (int T : {9, 16, 32, 64, 512}) {
        const int kmax = checked_routed_slots(std::min(T, xw::TOK_MAX), NU);
        const WideScratchLayout lm = wide_scratch_layout(NE, kmax, E, NFF);
        const xqw::ScratchLayout lq = xqw::scratch_layout(NE, kmax, E, NFF);

        const int tb = NE + checked_routed_slots(T, NU) / 16;
        const int tbo = T >= 128 ? tb : 0;
        auto round128 = [](size_t v) { return (v + 127) / 128 * 128; };
        const size_t xnp = round128(std::max((size_t)tb * 3 * 16 * E, (size_t)tbo * 16 * E * 2));
        const size_t xnh = round128(std::max((size_t)tb * 3 * 16 * NFF, (size_t)tbo * 16 * NFF * 2));
        const size_t xqx = ((size_t)T * (E / 32) + 63) / 64 * 64;
        const size_t xqg = ((size_t)tb * (E / 32) * 16 + 63) / 64 * 64;
        const size_t prompt_floats = (xnp + xnh) / 2;

        for (bool use_moe : {false, true}) {
            for (bool use_xq : {false, true}) {
                const size_t wm = use_moe ? lm.total : 0;
                const size_t wq = use_xq ? lq.total : 0;
                const WidePScratch p = plan_wide_p_scratch(true, 0, 0, xnp, xnh, xqx, xqg, wm, wq);
                check(p.xq_x_off == std::max(prompt_floats, p.wide_q_floats), "xqX offset matches max(prompt, wide_q)");
                check(p.xq_g_off == p.xq_x_off + xqx && p.xq_end_floats == p.xq_g_off + xqg, "xqXG offset and end");
                check(p.p_alloc_floats >= p.xq_end_floats, "P covers xqXG exclusive end");
                check(p.p_alloc_floats * sizeof(float) >= wm && p.p_alloc_floats * sizeof(float) >= wq,
                      "P covers active wide MoE and XQ spans");
                if (use_xq) {
                    check(p.xq_x_off * sizeof(float) >= lq.total && p.xq_x_off * sizeof(float) % 256 == 0,
                          "xqX starts past WideQ on a 256-byte boundary");
                    check(disjoint(0, lq.total, p.xq_x_off * sizeof(float), xqx * sizeof(float)) &&
                              disjoint(0, lq.total, p.xq_g_off * sizeof(float), xqg * sizeof(float)),
                          "WideQ is disjoint from xqX and xqXG");
                }
            }
        }
        // Also verify xq=false with wide_moe on/off leaves xq offsets zeroed.
        for (bool use_moe : {false, true}) {
            const WidePScratch p = plan_wide_p_scratch(false, 0, 0, xnp, xnh, 0, 0, use_moe ? lm.total : 0, 0);
            check(p.xq_x_off == 0 && p.xq_g_off == 0 && p.xq_end_floats == 0 && p.wide_q_floats == 0,
                  "xq disabled keeps xq offsets zero");
            check(p.p_alloc_floats >= prompt_floats && p.p_alloc_floats * sizeof(float) >= (use_moe ? lm.total : 0),
                  "xq disabled still sizes P for prompt and wide MoE");
        }
    }

    // WideQ-dominant case where WideQ exceeds the prompt span (xnp/xnh smaller than WideQ): xqX must relocate past WideQ.
    {
        const int kmax = checked_routed_slots(32, NU);
        const xqw::ScratchLayout lq = xqw::scratch_layout(NE, kmax, E, NFF);
        const size_t xqx = 4096, xqg = 16384;
        const WidePScratch dom = plan_wide_p_scratch(true, 0, 0, 256, 256, xqx, xqg, 0, lq.total);
        check(dom.wide_q_floats == xw::wide_align256(lq.total) / sizeof(float), "WideQ-dominant float span");
        check(dom.xq_x_off == dom.wide_q_floats && dom.xq_x_off > 256, "xqX relocates strictly past WideQ");
        check(dom.xq_g_off == dom.xq_x_off + xqx && dom.xq_end_floats == dom.xq_g_off + xqg,
              "WideQ-dominant xqXG bounds");
        check(dom.p_alloc_floats == dom.xq_end_floats, "P grows to cover relocated xqXG end");

        std::vector<uint8_t> raw(dom.p_alloc_floats * sizeof(float) + 512);
        uint8_t *base = raw.data() + ((256 - reinterpret_cast<uintptr_t>(raw.data()) % 256) % 256);
        const xqw::ScratchCarve c = xqw::scratch_carve(NE, kmax, E, NFF, base, dom.p_alloc_floats * sizeof(float));
        const uintptr_t wide_addr = reinterpret_cast<uintptr_t>(c.P);
        const uintptr_t xq_x_addr = reinterpret_cast<uintptr_t>(base) + dom.xq_x_off * sizeof(float);
        const uintptr_t xq_g_addr = reinterpret_cast<uintptr_t>(base) + dom.xq_g_off * sizeof(float);
        const uintptr_t end_addr = reinterpret_cast<uintptr_t>(base) + dom.xq_end_floats * sizeof(float);
        check(c.P == base && xq_x_addr % 256 == 0 && end_addr <= reinterpret_cast<uintptr_t>(base) + dom.p_alloc_floats * sizeof(float),
              "WideQ-dominant host carve stays in bounds and 256-byte aligned");
        check(disjoint(wide_addr, lq.total, xq_x_addr, xqx * sizeof(float)) &&
                  disjoint(wide_addr, lq.total, xq_g_addr, xqg * sizeof(float)) &&
                  disjoint(xq_x_addr, xqx * sizeof(float), xq_g_addr, xqg * sizeof(float)),
              "WideQ-dominant carve and relocated sum spans are disjoint");
    }

    // Boundary and overflow cases that must throw before pointer formation.
    const size_t max_sz = std::numeric_limits<size_t>::max();
    must_throw([&] { (void)plan_wide_p_scratch(false, 0, 0, 0, 0, 0, 0, 0, 256); }, "wide_q_bytes without xq");
    must_throw([&] { (void)plan_wide_p_scratch(true, 0, 0, max_sz, 2, 0, 0, 0, 0); }, "xnp + xnh overflow");
    must_throw([&] { (void)plan_wide_p_scratch(true, 0, 0, 1, 0, 0, 0, 0, 0); }, "odd xnp + xnh");
    must_throw([&] { (void)plan_wide_p_scratch(true, 0, 0, 0, 0, 0, 0, max_sz, 0); }, "wide_moe_bytes pad overflow");
    must_throw([&] { (void)plan_wide_p_scratch(true, 0, 0, 0, 0, 0, 0, 0, max_sz); }, "wide_q_bytes align overflow");
    must_throw([&] { (void)plan_wide_p_scratch(true, 0, 0, 256, 256, max_sz, 0, 0, 0); }, "xq_x_off + xqx overflow");
    must_throw([&] { (void)plan_wide_p_scratch(true, 0, 0, 256, 256, 64, max_sz, 0, 0); }, "xq_g_off + xqg overflow");
    must_throw([&] { (void)plan_wide_p_scratch(true, max_sz / sizeof(float) + 1, 0, 0, 0, 0, 0, 0, 0); },
               "p_alloc_floats * sizeof(float) byte overflow");
}

static Ring9Memory model_ring9_memory(int seqs, uint64_t ctx, bool split, int ubatch = RING9_BASE_UBATCH) {
    Ring9Memory m;
    m.available_bytes = 34241626767ull; // 31.89 GiB B70, the same server-side planning constant
    m.resident_bytes = split ? 11706444800ull : 15329512448ull; // split tail is the limiting stage
    m.fixed_bytes = phase1a_fixed_bytes(seqs, ctx, ubatch);
    m.repack_peak_bytes = RING9_REPACK_PEAK_BYTES;
    const uint64_t aligned = (ctx + 15) / 16 * 16;
    const uint64_t kv_lengths = checked_add(ctx, aligned);
    m.full_kv_per_slot = checked_mul(split ? 8192ull : 16384ull, kv_lengths);
    const uint64_t swa_k = align_up_u64(checked_mul(ctx, 2048ull), 4096ull);
    const uint64_t swa_v = align_up_u64(checked_mul(aligned, 2048ull), 4096ull);
    m.full_swa_kv_per_slot = checked_mul(split ? 20ull : 40ull, checked_add(swa_k, swa_v));
    m.convolution_per_slot = 7667712;
    m.swa_bytes_per_position = (split ? 20ull : 40ull) * 4096;
    return m;
}

static void test_ring9_memory_plan() {
    const int seqs_cases[] = {8, 16, 32};
    const uint64_t ctx_cases[] = {2048, 8192, 16384, 20480, 24576, 32768, 49152};
    for (bool split : {false, true})
        for (int seqs : seqs_cases)
            for (uint64_t ctx : ctx_cases) {
                const Ring9Estimate e = estimate_ring9(seqs, model_ring9_memory(seqs, ctx, split));
                const bool expected = e.ring9_required && !e.standard_preferred;
                check(e.fit == (e.standard_required || e.ring9_required ? Ring9Fit::Fits : Ring9Fit::NoFit),
                      "ring9 fit is an explicit disjunction of both layouts");
                if (e.fit == Ring9Fit::Fits) check(plan_ring9(Ring9Mode::Auto, e) == expected, "ring9 auto memory-policy matrix");
                else must_throw([&] { (void)plan_ring9(Ring9Mode::Auto, e); }, "auto no_fit never falls back to standard");
                check(!plan_ring9(Ring9Mode::Off, e) && plan_ring9(Ring9Mode::On, e), "explicit ring9 matrix overrides");
                if (expected) check(e.ring9_required && !e.standard_preferred, "auto ring9 retains required headroom");
            }
    auto automatic = [](int seqs, uint64_t ctx, bool split = false) {
        return plan_ring9(Ring9Mode::Auto, estimate_ring9(seqs, model_ring9_memory(seqs, ctx, split)));
    };
    auto no_fit = [](int seqs, uint64_t ctx, bool split = false) {
        const Ring9Estimate e = estimate_ring9(seqs, model_ring9_memory(seqs, ctx, split));
        check(e.fit == Ring9Fit::NoFit && !e.standard_required && !e.ring9_required, "expected explicit no_fit case");
        must_throw([&] { (void)plan_ring9(Ring9Mode::Auto, e); }, "auto rejects no_fit before K/V planning");
        check(!plan_ring9(Ring9Mode::Off, e) && plan_ring9(Ring9Mode::On, e), "explicit 0/1 override no_fit");
    };
    check(!automatic(16, 8192) && automatic(16, 16384) && automatic(16, 20480), "c16 auto covers fitting 16K and 20K");
    no_fit(16, 24576);
    no_fit(16, 32768);
    check(!automatic(32, 2048) && automatic(32, 8192), "c32 standard small-context and tight 8K choices");
    no_fit(32, 16384);
    check(!automatic(8, 32768) && automatic(8, 49152), "memory pressure, not slot count, can select ring9");
    check(automatic(32, 24576, true) && automatic(32, 28672, true), "split-wide auto uses the split tail ledger");
    no_fit(32, 32768, true);
    check(!automatic(16, 49152, true), "comfortable split standard layout avoids prompt staging");

    const Ring9Estimate audit = estimate_ring9(32, model_ring9_memory(32, 32768, true));
    check(audit.fit == Ring9Fit::NoFit && ring9_headroom(audit, false) == "-" + std::to_string(audit.standard_total - audit.available_bytes) &&
              ring9_headroom(audit, false).starts_with('-') && ring9_headroom(audit, true).starts_with('+'),
          "audited split 32x32768 logs exact signed standard/tight headroom");
    const uint64_t w512 = phase1a_fixed_bytes(32, 28672, 512), w896 = phase1a_fixed_bytes(32, 28672, 896);
    check(w896 - w512 == 384ull * RING9_WORKSPACE_BYTES_PER_TOKEN, "requested T=896 workspace is budgeted");
    Ring9Memory no_repack = model_ring9_memory(32, 28672, true);
    no_repack.repack_peak_bytes = 0;
    check(estimate_ring9(32, no_repack).standard_total + RING9_REPACK_PEAK_BYTES ==
              estimate_ring9(32, model_ring9_memory(32, 28672, true)).standard_total,
          "transient repack peak is included in fit totals");
    const Ring9Memory production = b70_ring9_memory(32, 28672, 896, true);
    check(production.fixed_bytes == model_ring9_memory(32, 28672, true, 896).fixed_bytes &&
              production.repack_peak_bytes == RING9_REPACK_PEAK_BYTES,
          "pre-upload production and admission ledgers agree");

    // Audit #54: split 32 x 8192 with INK_RING=0 allocates full-context SWA K/V, 15 GiB beyond R=2048.
    const Ring9Memory full_swa_mem = model_ring9_memory(32, 8192, true);
    const Ring9Estimate ringed = estimate_ring9(32, full_swa_mem);
    const Ring9Estimate full_swa = estimate_ring9(32, full_swa_mem, 0, false);
    check(full_swa.standard_ring == 0 && !full_swa.ring9_valid && !full_swa.ring9_required,
          "full-context SWA cannot borrow tight Ring9 fit");
    check(full_swa.standard_total - ringed.standard_total == 32ull * 480 * 1048576 &&
              full_swa.standard_total - ringed.standard_total == 15ull * GIB,
          "INK_RING=0 prices the audited 15 GiB SWA growth on each card");
    check(full_swa.fit == Ring9Fit::NoFit && ring9_headroom(full_swa, false).starts_with('-'),
          "split 32 x 8192 INK_RING=0 is auto no_fit before slab allocation");
    must_throw([&] { (void)plan_ring9(Ring9Mode::Auto, full_swa); }, "invalid tight geometry cannot rescue auto fit");
    Ring9Memory limited_live = full_swa_mem;
    limited_live.available_bytes -= 3 * GIB;
    check(estimate_ring9(32, limited_live).available_bytes == full_swa_mem.available_bytes - 3 * GIB &&
              estimate_ring9(32, limited_live).standard_total == ringed.standard_total,
          "the ledger uses the supplied limiting live-free budget");

    // Audit #55: odd ctx with INK_RING=0 must include 4,096-byte alignment per SWA K/V slice (e.g. 19 x 10197, T=512).
    {
        const Ring9Memory odd_mem = b70_ring9_memory(19, 10197, 512, false);
        std::vector<uint64_t> kb(48, 0), vb(48, 0);
        std::vector<char> loc(48, 0);
        for (int a = 0; a < 48; ++a) if (a % 6 != 5) {
            loc[a] = 1;
            kb[a] = 10197ull * 2048ull;
            vb[a] = 10208ull * 2048ull;
        }
        const SwaSlabPlan odd_slab = plan_swa_slab(kb, vb, loc, 4096);
        check(odd_mem.full_swa_kv_per_slot == odd_slab.bytes,
              "full_swa_kv_per_slot matches 4,096-byte aligned SWA slab on odd ctx");
        const Ring9Estimate odd_est = estimate_ring9(19, odd_mem, 0, false);
        check(odd_est.fit == Ring9Fit::NoFit,
              "19 x 10197 T=512 INK_RING=0 rejects cleanly once 4K SWA slice padding is priced");
    }

    check(ring9_geometry_valid(true, 896, 2048, 1024), "valid tight geometry predicate");
    check(!ring9_geometry_valid(false, 512, 2048, 1024) && !ring9_geometry_valid(true, 897, 2048, 1024) &&
              !ring9_geometry_valid(true, 512, 4096, 1024),
          "tight geometry requires an active 2048 ring and T <= 896");

    for (int ub : {1, 32, 512, 896}) validate_ring9_geometry(ub, 2048, 1024);
    for (int ub : {0, -1, 897, 1024}) must_throw([&] { validate_ring9_geometry(ub, 2048, 1024); }, "ring9 T bound");
    must_throw([] { validate_ring9_geometry(512, 4096, 1024); }, "ring9 staging must be 2048");
    for (int win : {0, -1, 1025}) must_throw([&] { validate_ring9_geometry(512, 2048, win); }, "ring9 window bound");
    Ring9Memory bad_reserve;
    bad_reserve.required_free_bytes = 3 * GIB;
    bad_reserve.preferred_free_bytes = 2 * GIB;
    must_throw([&] { (void)estimate_ring9(16, bad_reserve); }, "preferred reserve cannot be below required reserve");
    Ring9Memory overflow = model_ring9_memory(32, 8192, false);
    overflow.swa_bytes_per_position = std::numeric_limits<uint64_t>::max();
    must_throw([&] { (void)estimate_ring9(32, overflow); }, "ring9 ledger overflow");
}

static void test_swa_slab_plan() {
    const std::vector<uint64_t> k = {4096, 0, 5000}, v = {4096, 0, 6000};
    const std::vector<char> local = {1, 0, 1};
    const SwaSlabPlan p = plan_swa_slab(k, v, local);
    check(p.bytes == 24576 && p.slices.size() == 3, "SWA slab padded byte size");
    check(p.slices[0].present && p.slices[0].k_offset == 0 && p.slices[0].v_offset == 4096 &&
              !p.slices[1].present && p.slices[2].present && p.slices[2].k_offset == 8192 && p.slices[2].v_offset == 16384,
          "SWA slab exact K/V offsets");
    for (size_t a = 0; a < p.slices.size(); ++a) if (p.slices[a].present) {
        check(p.slices[a].k_offset % 4096 == 0 && p.slices[a].v_offset % 4096 == 0, "SWA app slices are 4096 aligned");
        check(p.slices[a].k_offset + k[a] <= p.bytes && p.slices[a].v_offset + v[a] <= p.bytes, "SWA slices stay in bounds");
    }
    check(plan_swa_slab({0, 0}, {0, 0}, {0, 0}).bytes == 0, "empty local stage needs no SWA slab");

    const uint64_t slice = 1152ull * 1024 * sizeof(uint16_t);
    const std::vector<uint64_t> rk(40, slice), rv(40, slice);
    const std::vector<char> forty(40, 1);
    const SwaSlabPlan ring = plan_swa_slab(rk, rv, forty);
    check(slice == 2359296 && ring.bytes == 40ull * 2 * slice && ring.bytes == 180ull * 1048576,
          "Ring9 forty-app slab is exactly 180 MiB");
    for (size_t a = 0; a < 40; ++a) {
        check(ring.slices[a].k_offset == 2 * a * slice && ring.slices[a].v_offset == (2 * a + 1) * slice,
              "packed Ring9 slices have no inter-slice gap");
    }
    const std::vector<uint64_t> sk(20, slice), sv(20, slice);
    const std::vector<char> twenty(20, 1);
    check(plan_swa_slab(sk, sv, twenty).bytes == 90ull * 1048576, "split-local slab is exactly 90 MiB");

    must_throw([] { (void)plan_swa_slab({1}, {0}, {1, 0}); }, "SWA slab shape mismatch");
    must_throw([] { (void)plan_swa_slab({1}, {0}, {0}); }, "remote SWA allocation refused");
    must_throw([] { (void)plan_swa_slab({0}, {1}, {1}); }, "empty local K slice refused");
    must_throw([] { (void)plan_swa_slab({1}, {1}, {1}, 4095); }, "non-power-of-two slab alignment");
    must_throw([] { (void)plan_swa_slab({std::numeric_limits<uint64_t>::max()}, {1}, {1}); }, "SWA slab offset overflow");
    must_throw([] { (void)swa_align_up(std::numeric_limits<size_t>::max(), 4096); }, "SWA slab final alignment overflow");
}

static void test_failed_handoff_recovery() {
    struct HostStage {
        int position[2] = {8, 3};
        int parity[2] = {0, 1};
        int bound = 0;
    } head, tail;
    auto sync = [&] {
        for (int s = 0; s < 2; ++s)
            if (!split_slot_state_equal(head.position[s], head.parity[s], tail.position[s], tail.parity[s]))
                throw std::runtime_error("host split state mismatch");
    };
    auto poison = [&](int s) {
        invalidate_split_slot(head.position[s], head.parity[s]);
        invalidate_split_slot(tail.position[s], tail.parity[s]);
    };
    auto decode = [&](int s) {
        sync();
        for (HostStage *stage : {&head, &tail}) {
            ++stage->position[s];
            stage->parity[s] ^= 1;
        }
    };

    sync();
    // The head committed slot 0, then carry/tail delivery failed before the tail committed it (decode or partial prefill).
    ++head.position[0];
    head.parity[0] ^= 1;
    must_throw(sync, "head-only advancement is divergent before poisoning");
    poison(0);
    check(head.position[0] == -1 && tail.position[0] == -1 && head.parity[0] == 0 && tail.parity[0] == 0,
          "failed handoff poisons position and parity on both stages");
    sync(); // bind() on any slot begins with this all-slot check
    check(head.bound == 0 && tail.bound == 0, "failed slot 0 remains bound for the healthy-row regression");
    must_throw([&] { (void)split_step_position(false, nullptr, 0, head.position[head.bound]); },
               "scalar setup still rejects the bound poisoned slot");
    const int participating = head.position[1];
    check(split_step_position(true, &participating, 1, head.position[head.bound]) == 3,
          "row setup comes from participating slot 1, not bound slot 0");
    decode(1); // no intervening bind(): slot 0 stays bound and poisoned while slot 1 advances on both stages
    check(head.position[0] == -1 && tail.position[0] == -1 && head.position[1] == 4 && tail.position[1] == 4 &&
              head.bound == 0 && tail.bound == 0,
          "unaffected decode neither revives nor further poisons the failed bound slot");

    head.bound = tail.bound = 0;
    for (HostStage *stage : {&head, &tail}) {
        stage->position[0] = 0; // reset()
        stage->parity[0] = 0;
    }
    decode(0); // reset and reuse the failed slot
    check(head.position[0] == 1 && tail.position[0] == 1 && head.parity[0] == 1 && tail.parity[0] == 1,
          "failed slot resets and reuses with matching position/parity");
    sync();
}

static void test_split_wide_plan() {
    check(parse_seq_count(nullptr) == 1 && parse_seq_count("1") == 1 && parse_seq_count("16") == 16 &&
              parse_seq_count("32") == 32, "strict wide slot parsing");
    for (const char *v : {"", "0", "00", "33", "-1", "+1", "1x", " 1", "1 ", "99999999999999999999"})
        must_throw([&] { (void)parse_seq_count(v); }, "invalid INK_SEQS fails closed");
    for (int seqs : {2, 8, 9, 16, 32}) {
        validate_split_wide_topology(24, 0, 1, 48, seqs);
        validate_split_wide_stage(0, 24, 48, seqs, 0);
        validate_split_wide_stage(24, 48, 48, seqs, 1);
    }
    for (int seqs : {0, 1, 33}) must_throw([&] { validate_split_wide_topology(24, 0, 1, 48, seqs); }, "split-wide slot bound");
    for (int cut : {0, 23, 25, 47}) must_throw([&] { validate_split_wide_topology(cut, 0, 1, 48, 16); }, "split-wide cut bound");
    must_throw([] { validate_split_wide_topology(24, 1, 0, 48, 16); }, "split-wide card order");
    must_throw([] { validate_split_wide_topology(24, 0, 0, 48, 16); }, "split-wide distinct cards");
    must_throw([] { validate_split_wide_topology(24, 0, 1, 47, 16); }, "split-wide application count");
    must_throw([] { validate_split_wide_stage(0, 48, 48, 16, 1); }, "split-wide rejects an unsplit stage");
    must_throw([] { validate_split_wide_stage(0, 23, 48, 16, 0); }, "split-wide rejects another head cut");
    must_throw([] { validate_split_wide_stage(25, 48, 48, 16, 1); }, "split-wide rejects another tail cut");
    must_throw([] { validate_split_wide_stage(0, 24, 48, 16, 1); }, "head stage checks its actual device index");
    must_throw([] { validate_split_wide_stage(24, 48, 48, 16, 0); }, "tail stage checks its actual device index");

    validate_split_wide_admission(2, 2);
    validate_split_wide_admission(32, 896);
    for (int ub : {0, 1, 15, 897, 1024}) must_throw([&] { validate_split_wide_admission(16, ub); }, "split seqs <= T <= 896");
    must_throw([] { validate_split_wide_admission(1, 512); }, "split needs at least two slots");
    check(split_ring_width(512) == 2048 && split_ring_width(896) == 2048 && split_ring_width(897) == 4096,
          "effective incumbent ring follows requested T");
    check(split_ring_active(8192, 2048, true, true) && !split_ring_active(2048, 2048, true, true) &&
              !split_ring_active(8192, 2048, false, true) && !split_ring_active(8192, 2048, true, false),
          "effective ring includes ctx, INK_VT and INK_RING");
    validate_effective_ring9(true, true, 896, 2048, 1024);
    validate_effective_ring9(false, false, 512, 2048, 1024); // explicit standard may use a full SWA cache
    must_throw([] { validate_effective_ring9(true, false, 512, 2048, 1024); }, "explicit Ring9 at ctx=2048 fails before upload");
    must_throw([] { validate_effective_ring9(true, true, 1024, 4096, 1024); }, "Ring9 T/staging mismatch fails before upload");
    SplitWideSwitches sw;
    validate_split_wide_switches(sw);
    auto reject_switch = [&](bool SplitWideSwitches::*field) {
        SplitWideSwitches bad = sw;
        bad.*field = !(bad.*field);
        must_throw([&] { validate_split_wide_switches(bad); }, "required split attention/cache/layout switch");
    };
    for (bool SplitWideSwitches::*field : {&SplitWideSwitches::planar, &SplitWideSwitches::dec, &SplitWideSwitches::q6skip,
                                           &SplitWideSwitches::embd_host, &SplitWideSwitches::vt, &SplitWideSwitches::flash,
                                           &SplitWideSwitches::flash_dec, &SplitWideSwitches::dec_attn, &SplitWideSwitches::att_winf,
                                           &SplitWideSwitches::mix_tab, &SplitWideSwitches::mix_v1})
        reject_switch(field);
    check(setenv("INK_FLASH", "00", 1) == 0, "set malformed required split switch");
    must_throw([] { (void)split_wide_switches_from_env(); }, "required switches use strict 0/1 parsing");
    check(unsetenv("INK_FLASH") == 0, "clear malformed required split switch");

    const std::vector<int> slots = {0, 6, 12, 18, 24};
    check(validate_cut24_carry(slots, 2304, 56) == 47220, "one-row carry is 47,220 bytes");
    check(validate_cut24_carry(slots, 2304, 56, 16) == 755520, "16-row carry geometry");
    check(validate_cut24_carry(slots, 2304, 56, 32) == 1511040, "32-row carry geometry");
    check(split_carry_bytes(1, slots.size(), 2304, 0, false) == 46080, "five activation rows without mix tables");
    must_throw([&] { (void)validate_cut24_carry({0, 6, 12, 18}, 2304, 56); }, "missing carry row");
    must_throw([&] { (void)validate_cut24_carry({0, 6, 12, 24, 18}, 2304, 56); }, "reordered carry rows");
    must_throw([&] { (void)validate_cut24_carry(slots, 2304, 55); }, "wrong mix-score count");
    must_throw([&] { (void)split_carry_bytes(0, slots.size(), 2304, 56); }, "zero carry rows");
    must_throw([&] { (void)split_carry_bytes(33, slots.size(), 2304, 56); }, "too many carry rows");
    must_throw([&] { (void)split_carry_bytes(1, slots.size(), 2304, 56, false); }, "mix scores without mix table");
}

static SplitPipeRow pipe_row(int slot, int generation = 0, uint64_t epoch_base = 0) {
    SplitPipeRow r;
    r.request = 1000 + (uint64_t)slot;
    r.slot = slot;
    r.slot_epoch = (epoch_base ? epoch_base : 1) + (uint64_t)slot;
    r.generation = (uint64_t)generation;
    r.input_id = slot + 1;
    r.pre_position = generation + slot % 3;
    r.pre_cpar = (slot + generation) & 1;
    r.remaining_rounds = 8 - generation;
    return r;
}
static std::vector<SplitPipeRow> pipe_rows(const std::vector<int> &slots, int generation = 0, uint64_t epoch_base = 0) {
    std::vector<SplitPipeRow> rows;
    rows.reserve(slots.size());
    for (int slot : slots) rows.push_back(pipe_row(slot, generation, epoch_base));
    return rows;
}
static std::vector<int32_t> pipe_ids(const std::vector<SplitPipeRow> &rows) {
    std::vector<int32_t> ids;
    ids.reserve(rows.size());
    for (const SplitPipeRow &r : rows) ids.push_back((int32_t)(20 + r.slot + (int)r.generation));
    return ids;
}
static std::array<std::vector<bool>, 2> pipe_terminals(const std::array<std::vector<SplitPipeRow>, 2> &rows) {
    return {std::vector<bool>(rows[0].size(), false), std::vector<bool>(rows[1].size(), false)};
}
// A complete physical generation, with both heads filled before either tail. Empty cohorts deliberately make no calls.
static void run_pipe_round(SplitPipeExecution &x, const std::array<std::vector<SplitPipeRow>, 2> &rows,
                           const std::array<std::vector<bool>, 2> &terminal, bool logits = false) {
    const uint64_t old_submissions = x.submissions(), old_tail_submissions = x.tail_submissions(), old_retired = x.retired_tokens();
    std::array<uint64_t, 2> epochs{};
    for (SplitPipeCohort c : {SplitPipeCohort::A, SplitPipeCohort::B}) {
        const size_t k = split_pipe_cohort_index(c);
        if (rows[k].empty()) continue;
        check(terminal[k].size() == rows[k].size(), "physical round terminal shape");
        epochs[k] = x.begin_head(c, rows[k], logits);
        x.complete_d2h(c, epochs[k]);
    }
    for (SplitPipeCohort c : {SplitPipeCohort::A, SplitPipeCohort::B}) {
        const size_t k = split_pipe_cohort_index(c);
        if (rows[k].empty()) continue;
        x.begin_tail(c, epochs[k]);
        x.complete_h2d(c, epochs[k]);
        x.complete_sample(c, epochs[k]);
        if (logits && c == SplitPipeCohort::A) x.complete_logits(c, epochs[k]);
        x.complete_ids(c, epochs[k], pipe_ids(rows[k]));
        if (logits && c == SplitPipeCohort::B) x.complete_logits(c, epochs[k]);
        const auto &feedback = x.feedback(c, epochs[k]);
        for (size_t i = 0; i < rows[k].size(); ++i)
            check(feedback[i].slot == rows[k][i].slot && feedback[i].slot_epoch == rows[k][i].slot_epoch &&
                  feedback[i].generation == rows[k][i].generation &&
                  feedback[i].post_position == rows[k][i].pre_position + 1 &&
                  feedback[i].post_cpar == (rows[k][i].pre_cpar ^ 1),
                  "immutable feedback row order, epoch, position and parity");
        x.publish(c, epochs[k], terminal[k]);
    }
    const uint64_t launched = (uint64_t)(!rows[0].empty()) + (uint64_t)(!rows[1].empty());
    check(x.submissions() - old_submissions == launched && x.tail_submissions() - old_tail_submissions == launched,
          "empty cohorts launch nothing and nonempty cohorts launch once");
    check(x.retired_tokens() - old_retired == rows[0].size() + rows[1].size(), "physical round retires every row once");
}

static void test_split_pipe_plan() {
    check(unsetenv("INK_SPLIT_PIPE") == 0 && !split_pipe_enabled_from_env() && !wide_config_from_env().split_pipe,
          "INK_SPLIT_PIPE defaults off");
    check(setenv("INK_SPLIT_PIPE", "0", 1) == 0 && !split_pipe_enabled_from_env(), "INK_SPLIT_PIPE exact zero");
    check(setenv("INK_SPLIT_PIPE", "1", 1) == 0 && split_pipe_enabled_from_env() && wide_config_from_env().split_pipe,
          "INK_SPLIT_PIPE exact one");
    for (const char *v : {"", "00", "01", "2", "-1", "true", "auto", " 1", "1 ", "1x"}) {
        check(setenv("INK_SPLIT_PIPE", v, 1) == 0, "set malformed split-pipe switch");
        must_throw([] { (void)split_pipe_enabled_from_env(); }, "strict INK_SPLIT_PIPE parsing");
        must_throw([] { (void)wide_config_from_env(); }, "wide config rejects malformed INK_SPLIT_PIPE");
    }
    check(unsetenv("INK_SPLIT_PIPE") == 0, "clear INK_SPLIT_PIPE");

    SplitPipeTopology topology;
    validate_split_pipe_topology(topology);
    for (bool SplitPipeTopology::*field : {&SplitPipeTopology::distinct_contexts, &SplitPipeTopology::matching_slot_counts,
                                           &SplitPipeTopology::head_memory_admitted, &SplitPipeTopology::tail_memory_admitted}) {
        SplitPipeTopology bad = topology;
        bad.*field = false;
        must_throw([&] { validate_split_pipe_topology(bad); }, "split-pipe contexts, slots and both-card admission");
    }
    SplitPipeTopology bad = topology;
    bad.cut = 23;
    must_throw([&] { validate_split_pipe_topology(bad); }, "split-pipe requires cut 24");
    bad = topology; bad.head_card = bad.tail_card = 0;
    must_throw([&] { validate_split_pipe_topology(bad); }, "split-pipe requires distinct ordered cards");
    bad = topology; bad.ubatch = 16;
    must_throw([&] { validate_split_pipe_topology(bad); }, "split-pipe validates seqs/T admission");
    bad = topology; bad.switches.mix_tab = false;
    must_throw([&] { validate_split_pipe_topology(bad); }, "split-pipe validates required mix switch");

    for (int n = 0; n <= 32; ++n) {
        std::vector<int> forward((size_t)n), reverse((size_t)n), shuffled((size_t)n);
        for (int i = 0; i < n; ++i) {
            forward[(size_t)i] = i;
            reverse[(size_t)i] = n - 1 - i;
            shuffled[(size_t)i] = (7 * i) % 32;
        }
        for (const std::vector<int> *order : {&forward, &reverse, &shuffled}) {
            const SplitPipeCohorts p = split_pipe_cohorts(*order, 32);
            check(p.a.size() == (size_t)std::min(n, 16) && p.b.size() == (size_t)std::max(0, n - 16) && p.size() == (size_t)n,
                  "first 16 in A and remainder in B for every writer count");
            std::vector<int> joined = p.a;
            joined.insert(joined.end(), p.b.begin(), p.b.end());
            check(joined == *order, "cohorts preserve forward/reverse/shuffled caller order");
            uint32_t mask = 0;
            for (int slot : joined) {
                check(!(mask & (uint32_t{1} << slot)), "cohorts are disjoint");
                mask |= uint32_t{1} << slot;
            }
        }
    }
    check(split_pipe_cohorts(std::vector<int>{}, 32).empty(), "zero writers plan no work");
    std::vector<SplitPipeWriter> readers;
    for (int s = 0; s < 20; ++s) readers.push_back(SplitPipeWriter{s, true, s < 17});
    const SplitPipeCohorts with_readers = split_pipe_cohorts(readers, 32);
    check(with_readers.a.size() == 16 && with_readers.b.size() == 1 && with_readers.b[0] == 16,
          "active prompt readers do not count as writers");
    must_throw([] { (void)split_pipe_cohorts(std::vector<SplitPipeWriter>{{0, false, true}}, 32); },
               "inactive writer candidate is rejected");
    must_throw([] { (void)split_pipe_cohorts(std::vector<int>{1, 1}, 32); }, "duplicate writer is rejected");
    must_throw([] { (void)split_pipe_cohorts(std::vector<int>{-1}, 32); }, "negative writer is rejected");
    must_throw([] { (void)split_pipe_cohorts(std::vector<int>{32}, 32); }, "out-of-range writer is rejected");
    must_throw([] { (void)split_pipe_cohorts(std::vector<int>{0}, 0); }, "writer planner validates slot count");

    SplitPipeExecution preflight(32, 1000, 128);
    std::vector<int> first16(16);
    std::iota(first16.begin(), first16.end(), 0);
    std::vector<SplitPipeRow> valid = pipe_rows(first16);
    auto reject = [&](const std::vector<SplitPipeRow> &rows) {
        must_throw([&] { (void)preflight.begin_head(SplitPipeCohort::A, rows); }, "invalid row rejected before submission");
        check(preflight.submissions() == 0 && preflight.outstanding_mask() == 0 && preflight.poisoned_mask() == 0 &&
                  preflight.carry_state(SplitPipeCohort::A) == SplitPipeCarryState::Free,
              "preflight rejection arms and poisons zero slots");
    };
    std::vector<SplitPipeRow> rows = valid;
    rows[3] = rows[2]; reject(rows);
    rows = valid; rows[0].slot = 32; reject(rows);
    rows = valid; rows[0].active = false; reject(rows);
    rows = valid; rows[0].pending_input = false; reject(rows);
    rows = valid; rows[0].remaining_rounds = 0; reject(rows);
    rows = valid; rows[0].pre_position = 128; reject(rows);
    rows = valid; rows[0].pre_cpar = 2; reject(rows);
    rows = valid; rows[0].input_id = 1000; reject(rows);
    rows = valid; rows.push_back(pipe_row(16)); reject(rows);
    reject({});
}

static void test_split_pipe_carry() {
    for (int n = 0; n <= 16; ++n) {
        const SplitPipeCarryLayout l = split_pipe_carry_layout(n);
        check(l.part_bytes == (size_t)n * 9444 && l.bytes == (size_t)n * 47220, "compact carry byte equation");
        for (size_t p = 0; p < SPLIT_PIPE_CARRY_ROWS.size(); ++p) {
            check(l.part_offset[p] == p * l.part_bytes && l.inverse_offset[p] == l.part_offset[p] + (size_t)n * 9216 &&
                  l.mix_offset[p] == l.inverse_offset[p] + (size_t)n * 4,
                  "per-part embedding/inverse/mix offsets");
            if (n) check(l.part_offset[p] + l.part_bytes <= l.bytes, "carry part stays inside compact buffer");
        }
        if (n) check(validate_cut24_carry(std::vector<int>(SPLIT_PIPE_CARRY_ROWS.begin(), SPLIT_PIPE_CARRY_ROWS.end()), 2304, 56, n) == l.bytes,
                     "carry layout agrees with engine carry ledger");
    }
    check(split_pipe_carry_layout(16).bytes == 755520 && 2 * split_pipe_carry_layout(16).bytes == 1511040,
          "two full host carries total 1,511,040 bytes");
    must_throw([] { (void)split_pipe_carry_layout(-1); }, "negative compact carry rows");
    must_throw([] { (void)split_pipe_carry_layout(17); }, "cohort carry exceeds 16 rows");

    for (int n : {1, 7, 16}) {
        const SplitPipeCarryLayout l = split_pipe_carry_layout(n);
        std::vector<uint8_t> storage(2 * SPLIT_PIPE_CARRY_BUFFER_BYTES + 32, 0xa5);
        const size_t bases[2] = {16, 16 + SPLIT_PIPE_CARRY_BUFFER_BYTES};
        for (int b = 0; b < 2; ++b)
            for (size_t p = 0; p < 5; ++p) {
                std::fill(storage.begin() + (std::ptrdiff_t)(bases[b] + l.part_offset[p]),
                          storage.begin() + (std::ptrdiff_t)(bases[b] + l.inverse_offset[p]), (uint8_t)(0x10 + p));
                std::fill(storage.begin() + (std::ptrdiff_t)(bases[b] + l.inverse_offset[p]),
                          storage.begin() + (std::ptrdiff_t)(bases[b] + l.mix_offset[p]), (uint8_t)(0x20 + p));
                std::fill(storage.begin() + (std::ptrdiff_t)(bases[b] + l.mix_offset[p]),
                          storage.begin() + (std::ptrdiff_t)(bases[b] + l.part_offset[p] + l.part_bytes), (uint8_t)(0x30 + p));
            }
        bool canaries = true;
        for (size_t i = 0; i < storage.size(); ++i) {
            bool written = false;
            for (size_t base : bases)
                for (size_t p = 0; p < 5; ++p)
                    written |= i >= base + l.part_offset[p] && i < base + l.part_offset[p] + l.part_bytes;
            if (!written && storage[i] != 0xa5) canaries = false;
        }
        check(canaries, "compact two-buffer writes preserve prefix, suffix, inter-buffer and unused-tail canaries");
    }

    SplitPipeCarryTracker carries;
    check(carries.state(SplitPipeCohort::A) == SplitPipeCarryState::Free &&
              carries.state(SplitPipeCohort::B) == SplitPipeCarryState::Free,
          "both carries initially free");
    carries.begin_head(SplitPipeCohort::A, 1);
    must_throw([&] { carries.begin_head(SplitPipeCohort::A, 2); }, "head cannot refill a filling carry");
    must_throw([&] { carries.complete_d2h(SplitPipeCohort::A, 2); }, "stale D2H event rejected");
    check(carries.state(SplitPipeCohort::A) == SplitPipeCarryState::HeadFilling, "stale event leaves carry unchanged");
    carries.complete_d2h(SplitPipeCohort::A, 1);
    check(carries.state(SplitPipeCohort::A) == SplitPipeCarryState::Ready, "D2H publishes ready");
    carries.begin_tail(SplitPipeCohort::A, 1);
    must_throw([&] { carries.begin_head(SplitPipeCohort::A, 2); }, "H2D fence gates carry reuse");
    carries.complete_h2d(SplitPipeCohort::A, 1);
    check(carries.state(SplitPipeCohort::A) == SplitPipeCarryState::Free, "last H2D frees carry");
    must_throw([&] { carries.complete_h2d(SplitPipeCohort::A, 1); }, "duplicate H2D event rejected");
    carries.begin_head(SplitPipeCohort::B, 2);
    check(carries.state(SplitPipeCohort::A) == SplitPipeCarryState::Free &&
              carries.state(SplitPipeCohort::B) == SplitPipeCarryState::HeadFilling,
          "carry epochs and states are independent");
}

static void test_split_pipe_execution() {
    std::vector<int> order(32);
    std::iota(order.begin(), order.end(), 0);
    const SplitPipeCohorts p = split_pipe_cohorts(order, 32);
    SplitPipeExecution x(32, 1000, 256);
    std::vector<SplitPipeRow> a0 = pipe_rows(p.a), b0 = pipe_rows(p.b);
    const uint64_t ae0 = x.begin_head(SplitPipeCohort::A, a0);
    must_throw([&] { (void)x.begin_head(SplitPipeCohort::B, b0); }, "D2H fence prevents early head scratch reuse");
    x.complete_d2h(SplitPipeCohort::A, ae0);
    const uint64_t be0 = x.begin_head(SplitPipeCohort::B, b0);
    x.complete_d2h(SplitPipeCohort::B, be0);
    check(x.head_scratch_free() && x.outstanding_mask() == std::numeric_limits<uint32_t>::max(),
          "both heads outstanding after their D2H fences");
    must_throw([&] { x.begin_tail(SplitPipeCohort::B, be0); }, "tail cannot overtake earlier cohort");
    x.begin_tail(SplitPipeCohort::A, ae0);
    must_throw([&] { x.complete_sample(SplitPipeCohort::A, ae0); }, "sampling cannot complete before tail H2D");
    must_throw([&] { x.complete_ids(SplitPipeCohort::A, ae0, pipe_ids(a0)); }, "IDs cannot complete before H2D and sampling");
    must_throw([&] { x.publish(SplitPipeCohort::A, ae0, std::vector<bool>(a0.size(), false)); },
               "publication and retirement cannot complete before tail H2D");
    check(x.state(SplitPipeCohort::A) == SplitPipeBatchState::TailRunning &&
              x.outstanding_mask() == std::numeric_limits<uint32_t>::max(),
          "rejected early transitions leave the submitted cohort unretired");
    x.complete_h2d(SplitPipeCohort::A, ae0);
    x.complete_sample(SplitPipeCohort::A, ae0);
    x.complete_ids(SplitPipeCohort::A, ae0, pipe_ids(a0));
    std::vector<SplitPipeRow> a1 = pipe_rows(p.a, 1);
    must_throw([&] { (void)x.begin_head(SplitPipeCohort::A, a1); }, "A1 forbidden before A0 feedback publication");
    x.publish(SplitPipeCohort::A, ae0, std::vector<bool>(a0.size(), false));
    check(x.submitted_unretired_mask() == 0xffff0000, "retired A leaves only B outstanding");
    const uint64_t ae1 = x.begin_head(SplitPipeCohort::A, a1, true);
    x.complete_d2h(SplitPipeCohort::A, ae1);
    check(ae1 != ae0 && x.carry_state(SplitPipeCohort::B) == SplitPipeCarryState::Ready,
          "A1 launches before B0 tail completes");

    x.begin_tail(SplitPipeCohort::B, be0);
    must_throw([&] { x.complete_sample(SplitPipeCohort::B, be0); }, "every cohort enforces the H2D sampling gate");
    x.complete_h2d(SplitPipeCohort::B, be0);
    x.complete_sample(SplitPipeCohort::B, be0);
    must_throw([&] { x.begin_tail(SplitPipeCohort::A, ae1); }, "delayed IDs retain tail scratch");
    x.complete_ids(SplitPipeCohort::B, be0, pipe_ids(b0));
    check(x.tail_scratch_free(), "IDs without requested logits release B tail scratch");
    x.begin_tail(SplitPipeCohort::A, ae1);
    must_throw([&] { x.complete_logits(SplitPipeCohort::A, ae1); }, "requested logits cannot complete before tail H2D");
    x.complete_h2d(SplitPipeCohort::A, ae1);
    std::vector<SplitPipeRow> b1 = pipe_rows(p.b, 1);
    must_throw([&] { (void)x.begin_head(SplitPipeCohort::B, b1); }, "H2D completion alone cannot reuse an unretired cohort");
    x.publish(SplitPipeCohort::B, be0, std::vector<bool>(b0.size(), false));
    x.complete_sample(SplitPipeCohort::A, ae1);
    x.complete_ids(SplitPipeCohort::A, ae1, pipe_ids(a1));
    check(!x.tail_scratch_free(), "final requested logits independently retain tail scratch after IDs");
    const uint64_t be1 = x.begin_head(SplitPipeCohort::B, b1);
    x.complete_d2h(SplitPipeCohort::B, be1);
    must_throw([&] { x.begin_tail(SplitPipeCohort::B, be1); }, "later tail cannot overtake delayed-logits A1");
    x.complete_logits(SplitPipeCohort::A, ae1);
    check(x.tail_scratch_free(), "final logits release tail scratch");
    x.publish(SplitPipeCohort::A, ae1, std::vector<bool>(a1.size(), false));
    x.begin_tail(SplitPipeCohort::B, be1);
    x.complete_h2d(SplitPipeCohort::B, be1);
    x.complete_sample(SplitPipeCohort::B, be1);
    x.complete_ids(SplitPipeCohort::B, be1, pipe_ids(b1));
    x.publish(SplitPipeCohort::B, be1, std::vector<bool>(b1.size(), false));
    check(x.submissions() == 4 && x.tail_submissions() == 4 && x.retired_tokens() == 64 &&
              x.outstanding_mask() == 0 && x.submitted_unretired_mask() == 0 &&
              x.carry_state(SplitPipeCohort::A) == SplitPipeCarryState::Free &&
              x.carry_state(SplitPipeCohort::B) == SplitPipeCarryState::Free,
          "overlap scenario retires all work and frees both carries");
}

static void test_split_pipe_drain_cancel_reuse() {
    SplitPipeExecution x(32, 1000, 256);
    const int firsts[4] = {0, 1, 1, 16}, lasts[4] = {31, 17, 16, 16};
    const int expected_batches[4] = {2, 2, 1, 1};
    for (int generation = 0; generation < 4; ++generation) {
        std::vector<int> active;
        for (int slot = firsts[generation]; slot <= lasts[generation]; ++slot) active.push_back(slot);
        const SplitPipeCohorts p = split_pipe_cohorts(active, 32);
        if (generation == 0) check(p.a.size() == 16 && p.b.size() == 16, "drain starts 16+16");
        if (generation == 1) check(p.a.size() == 16 && p.b.size() == 1, "drain reaches 16+1");
        if (generation == 2) check(p.a.size() == 16 && p.b.empty(), "drain stops launching B at 16");
        if (generation == 3) check(p.a.size() == 1 && p.b.empty(), "drain reaches one writer");
        std::array<std::vector<SplitPipeRow>, 2> rows{pipe_rows(p.a, generation), pipe_rows(p.b, generation)};
        auto terminal = pipe_terminals(rows);
        for (size_t k = 0; k < 2; ++k)
            for (size_t i = 0; i < rows[k].size(); ++i) {
                const int slot = rows[k][i].slot;
                terminal[k][i] = generation == 0 ? (slot == 0 || slot >= 18) :
                                 generation == 1 ? slot == 17 :
                                 generation == 2 ? slot != 16 : true;
            }
        const uint64_t before = x.submissions();
        run_pipe_round(x, rows, terminal, generation == 0);
        check(x.submissions() - before == (uint64_t)expected_batches[generation], "drain physical batch count");
    }
    check(x.retired_tokens() == 66 && x.outstanding_mask() == 0, "32 to 17 to 16 to 1 to 0 retires 66 tokens with mixed parity");
    const SplitPipeCohorts empty = split_pipe_cohorts(std::vector<int>{}, 32);
    std::array<std::vector<SplitPipeRow>, 2> empty_rows;
    run_pipe_round(x, empty_rows, pipe_terminals(empty_rows));
    check(x.retired_tokens() == 66 && empty.empty(), "all rows finishing early launches no extra work");

    SplitPipeExecution c(4, 1000, 64);
    SplitPipeRow r = pipe_row(2, 0, 50);
    check(c.request_cancel(2, r.slot_epoch), "stop before first submission registers current epoch");
    must_throw([&] { (void)c.begin_head(SplitPipeCohort::A, std::vector<SplitPipeRow>{r}); },
               "stop before submission prevents launch");
    r.slot_epoch = 60;
    const uint64_t e0 = c.begin_head(SplitPipeCohort::A, std::vector<SplitPipeRow>{r});
    check(c.request_cancel(2, 60), "stop after submission tags accepted epoch");
    c.complete_d2h(SplitPipeCohort::A, e0);
    c.begin_tail(SplitPipeCohort::A, e0);
    c.complete_h2d(SplitPipeCohort::A, e0);
    c.complete_sample(SplitPipeCohort::A, e0);
    c.complete_ids(SplitPipeCohort::A, e0, pipe_ids({r}));
    c.publish(SplitPipeCohort::A, e0, {false});
    check(!c.slot_outstanding(2) && c.slot_cancelled(2), "cancelled accepted row retires once");
    SplitPipeRow next = r; next.generation = 1; next.pre_position++; next.pre_cpar ^= 1; next.remaining_rounds--;
    must_throw([&] { (void)c.begin_head(SplitPipeCohort::A, std::vector<SplitPipeRow>{next}); },
               "cancelled epoch cannot launch another token");

    next = pipe_row(2, 0, 70);
    const uint64_t e1 = c.begin_head(SplitPipeCohort::A, std::vector<SplitPipeRow>{next});
    must_throw([&] { c.complete_d2h(SplitPipeCohort::A, e0); }, "delayed old event cannot complete reused slot epoch");
    check(!c.request_cancel(2, 60) && !c.slot_cancelled(2), "stale stop cannot cancel reused slot");
    c.complete_d2h(SplitPipeCohort::A, e1);
    c.begin_tail(SplitPipeCohort::A, e1);
    c.complete_h2d(SplitPipeCohort::A, e1);
    c.complete_sample(SplitPipeCohort::A, e1);
    c.complete_ids(SplitPipeCohort::A, e1, pipe_ids({next}));
    c.publish(SplitPipeCohort::A, e1, {true});
    must_throw([&] { c.publish(SplitPipeCohort::A, e1, {true}); }, "terminal publication is exactly once");
    SplitPipeRow after_eos = next; after_eos.generation = 1; after_eos.pre_position++; after_eos.pre_cpar ^= 1; after_eos.remaining_rounds--;
    must_throw([&] { (void)c.begin_head(SplitPipeCohort::A, std::vector<SplitPipeRow>{after_eos}); },
               "early EOS finishes its slot epoch");
    SplitPipeRow fresh = pipe_row(2, 0, 80);
    const uint64_t e2 = c.begin_head(SplitPipeCohort::A, std::vector<SplitPipeRow>{fresh});
    check(e2 != e1 && e2 != e0, "fresh request reuses retired slot with a new immutable epoch");
}

static void test_split_pipe_recovery() {
    const SplitPipeFailureStage stages[] = {SplitPipeFailureStage::WorkerStart, SplitPipeFailureStage::HeadSubmit,
        SplitPipeFailureStage::D2H, SplitPipeFailureStage::H2D, SplitPipeFailureStage::TailSubmit,
        SplitPipeFailureStage::Sample, SplitPipeFailureStage::Readback, SplitPipeFailureStage::Publication};
    std::vector<int> slots(32);
    std::iota(slots.begin(), slots.end(), 0);
    const SplitPipeCohorts p = split_pipe_cohorts(slots, 32);
    for (SplitPipeFailureStage stage : stages) {
        SplitPipeExecution x(32, 1000, 128);
        std::array<std::vector<SplitPipeRow>, 2> rows{pipe_rows(p.a), pipe_rows(p.b)};
        std::array<uint64_t, 2> epochs{};
        if (stage != SplitPipeFailureStage::WorkerStart) {
            epochs[0] = x.begin_head(SplitPipeCohort::A, rows[0]);
            x.complete_d2h(SplitPipeCohort::A, epochs[0]);
            epochs[1] = x.begin_head(SplitPipeCohort::B, rows[1]);
            if (stage != SplitPipeFailureStage::HeadSubmit && stage != SplitPipeFailureStage::D2H) {
                x.complete_d2h(SplitPipeCohort::B, epochs[1]);
                x.begin_tail(SplitPipeCohort::A, epochs[0]);
                if (stage != SplitPipeFailureStage::H2D) x.complete_h2d(SplitPipeCohort::A, epochs[0]);
                if (stage == SplitPipeFailureStage::Sample || stage == SplitPipeFailureStage::Readback ||
                    stage == SplitPipeFailureStage::Publication) {
                    x.complete_sample(SplitPipeCohort::A, epochs[0]);
                    if (stage == SplitPipeFailureStage::Readback || stage == SplitPipeFailureStage::Publication)
                        x.complete_ids(SplitPipeCohort::A, epochs[0], pipe_ids(rows[0]));
                }
            }
        }
        std::exception_ptr original;
        try { throw std::runtime_error("original injected failure"); } catch (...) { original = std::current_exception(); }
        x.fail(stage, original);
        x.fail(SplitPipeFailureStage::Publication);
        const uint32_t expected = stage == SplitPipeFailureStage::WorkerStart ? 0 : std::numeric_limits<uint32_t>::max();
        check(!x.dispatch_open() && x.waiters_released() && x.failure_stage() == stage && x.failure_error() == original &&
                  x.submitted_unretired_mask() == expected,
              "first failure closes dispatch, wakes waiters and latches union and original exception");
        must_throw([&] { x.complete_d2h(SplitPipeCohort::B, epochs[1]); }, "failed coordinator rejects later completion");
        x.notify_drained(SplitPipeWorker::Head);
        check(x.drained(SplitPipeWorker::Head) && !x.failure_drained() && x.poisoned_mask() == 0,
              "poison waits for both worker drains");
        x.notify_drained(SplitPipeWorker::Tail);
        check(x.failure_drained() && x.poisoned_mask() == expected && x.outstanding_mask() == 0,
              "both drains poison exactly submitted unretired participants");
        must_throw([&] { x.reset_after_failure(expected ^ 1); }, "reset requires every poisoned slot");
        x.reset_after_failure(expected);
        check(x.dispatch_open() && !x.waiters_released() && x.poisoned_mask() == 0 && x.outstanding_mask() == 0,
              "reset clears drained failure without stranded waiters");
        std::array<std::vector<SplitPipeRow>, 2> fresh{pipe_rows(p.a, 0, 100), pipe_rows(p.b, 0, 100)};
        run_pipe_round(x, fresh, pipe_terminals(fresh));
        check(x.retired_tokens() == 32 && x.outstanding_mask() == 0, "every failure stage resets and reuses successfully");
    }

    SplitPipeExecution x(32, 1000, 128);
    std::vector<int> active(17);
    std::iota(active.begin(), active.end(), 0);
    const SplitPipeCohorts q = split_pipe_cohorts(active, 32);
    std::array<std::vector<SplitPipeRow>, 2> rows{pipe_rows(q.a), pipe_rows(q.b)};
    const uint64_t ae = x.begin_head(SplitPipeCohort::A, rows[0]);
    x.complete_d2h(SplitPipeCohort::A, ae);
    const uint64_t be = x.begin_head(SplitPipeCohort::B, rows[1]);
    x.complete_d2h(SplitPipeCohort::B, be);
    x.begin_tail(SplitPipeCohort::A, ae);
    x.complete_h2d(SplitPipeCohort::A, ae);
    x.complete_sample(SplitPipeCohort::A, ae);
    x.complete_ids(SplitPipeCohort::A, ae, pipe_ids(rows[0]));
    x.publish(SplitPipeCohort::A, ae, std::vector<bool>(rows[0].size(), false));
    x.begin_tail(SplitPipeCohort::B, be);
    x.fail(SplitPipeFailureStage::TailSubmit);
    x.notify_drained(SplitPipeWorker::Head);
    x.notify_drained(SplitPipeWorker::Tail);
    check(x.poisoned_mask() == (uint32_t{1} << 16) && !x.slot_poisoned(0) && !x.slot_poisoned(31),
          "poison excludes completed A sibling and nonparticipating bound slot 31");
    x.reset_after_failure(uint32_t{1} << 16);
    std::vector<SplitPipeRow> next_a = pipe_rows(q.a, 1), fresh_b = pipe_rows(q.b, 0, 200);
    std::array<std::vector<SplitPipeRow>, 2> resumed{next_a, fresh_b};
    run_pipe_round(x, resumed, pipe_terminals(resumed));
    check(!x.slot_poisoned(0) && !x.slot_poisoned(16) && x.outstanding_mask() == 0,
          "healthy sibling continues and reset B slot reuses without retrying failed generation");
}

static void test_split_pipe_publication_boundary() {
    SplitPipeExecution x(17, 1000, 128);
    std::vector<int> active(17);
    std::iota(active.begin(), active.end(), 0);
    const SplitPipeCohorts p = split_pipe_cohorts(active, 17);
    std::array<std::vector<SplitPipeRow>, 2> rows{pipe_rows(p.a), pipe_rows(p.b)};
    const uint64_t ae = x.begin_head(SplitPipeCohort::A, rows[0]);
    x.complete_d2h(SplitPipeCohort::A, ae);
    const uint64_t be = x.begin_head(SplitPipeCohort::B, rows[1]);
    x.complete_d2h(SplitPipeCohort::B, be);
    x.begin_tail(SplitPipeCohort::A, ae);
    x.complete_h2d(SplitPipeCohort::A, ae);
    x.complete_sample(SplitPipeCohort::A, ae);
    x.complete_ids(SplitPipeCohort::A, ae, pipe_ids(rows[0]));
    check(x.request_cancel(0, rows[0][0].slot_epoch), "stop tags a just-retiring A row");
    std::vector<bool> terminal(rows[0].size(), false);
    terminal[0] = true;
    x.publish(SplitPipeCohort::A, ae, terminal);

    // Admission removes the stopped row before choosing the next wave: 17-1 leaves exactly one 16-row serial cohort.
    std::vector<int> survivors(active.begin() + 1, active.end());
    const SplitPipeCohorts boundary = split_pipe_cohorts(survivors, 17);
    check(boundary.a.size() == 16 && boundary.b.empty() && survivors.size() == 16,
          "17-to-16 stopped-writer boundary cannot launch another pipelined head");

    // A is already retired (including its terminal row). A later sibling failure may poison only submitted-unretired B.
    x.begin_tail(SplitPipeCohort::B, be);
    x.fail(SplitPipeFailureStage::TailSubmit);
    check(x.submitted_unretired_mask() == (uint32_t{1} << 16),
          "publication commits A before a later sibling failure");
    x.notify_drained(SplitPipeWorker::Head);
    check(x.poisoned_mask() == 0 && !x.failure_drained(), "one clean queue never completes a two-device recovery");
    x.notify_drained(SplitPipeWorker::Tail);
    check(x.poisoned_mask() == (uint32_t{1} << 16) && !x.slot_poisoned(0),
          "later failure cannot retroactively poison published terminal A rows");
    x.reset_after_failure(uint32_t{1} << 16);
    check(x.retired_tokens() == 16 && x.outstanding_mask() == 0,
          "recovery retains the retirement count of the delivered cohort");
}

static_assert(plan_flash_groups(32, 64, 1024).group_size == 16);
static_assert(plan_flash_groups(32, 64, 1024).group_count == 2);
static_assert(plan_flash_groups(32, 65, 1024).group_size == 15);
static_assert(!plan_flash_groups(32, 65, 64).direct);
static_assert(plan_flash_groups(32, 18, 544).group_size == 30);
static_assert(flash_group(plan_flash_groups(32, 18, 544), 1).rows == 2);
static_assert(plan_flash_groups(16, 3, 34).group_size == 11);
static_assert(flash_group(plan_flash_groups(16, 3, 34), 1).rows == 5);
static_assert(phase1a_slot_bytes(8192).swa == 335544320);
static_assert(phase1a_slot_bytes(8192).full == 268435456);
static_assert(phase1a_slot_bytes(8192).total == 611647488);
static_assert(phase1a_workspace(32, 8192, 611967416, false).total == 667308472);
static_assert(phase1a_workspace(32, 8192, 611967416, true).total == 667320760);

int main() {
    try {
        test_wide_config();
        test_ring9_memory_plan();
        test_swa_slab_plan();
        test_failed_handoff_recovery();
        test_split_wide_plan();
        test_split_pipe_plan();
        test_split_pipe_carry();
        test_split_pipe_execution();
        test_split_pipe_drain_cancel_reuse();
        test_split_pipe_recovery();
        test_split_pipe_publication_boundary();
        test_wide_dense_plan();
        test_wide_scratch();
        test_wide_xq_scratch();
        for (int s = 1; s <= 32; ++s) {
            validate_admission(s, 32);
            for (int b = 1; b <= 32; ++b) {
                std::vector<int> rows(b);
                std::iota(rows.begin(), rows.end(), 0);
                auto valid = [&] { validate_rows(rows.data(), b, s, 32, 4096, true, [](int x) { return x * 17; }); };
                if (b <= s) valid();
                else must_throw(valid, "B must not exceed S");
                if (b > 1) must_throw([&] { validate_rows(rows.data(), b, 32, b - 1, 4096, true, [](int) { return 0; }); },
                                      "B must not exceed T");
            }
        }
        for (int bad : {0, -1, 33, 65}) must_throw([&] { validate_slot_count(bad); }, "invalid slot count");
        must_throw([] { validate_admission(1, 0); }, "zero ubatch");

        const int one[1] = {0};
        validate_rows(one, 1, 1, 1, 1, true, [](int) { return 0; });
        must_throw([&] { validate_rows(one, 1, 1, 1, 1, true, [](int) { return 1; }); }, "full slot");
        must_throw([&] { validate_rows(one, 1, 1, 1, 1, false, [](int) { return 0; }); }, "missing descriptors");
        must_throw([&] { validate_rows(nullptr, 1, 1, 1, 1, true, [](int) { return 0; }); }, "null rows");
        const int dup[2] = {1, 1}, neg[1] = {-1}, outside[1] = {32};
        must_throw([&] { validate_rows(dup, 2, 32, 32, 4096, true, [](int) { return 0; }); }, "duplicate slot");
        must_throw([&] { validate_rows(neg, 1, 32, 32, 4096, true, [](int) { return 0; }); }, "negative slot");
        must_throw([&] { validate_rows(outside, 1, 32, 32, 4096, true, [](int) { return 0; }); }, "slot past S");
        must_throw([&] { validate_rows(one, 1, 1, 1, 1, true, [](int) { return -1; }); }, "negative position");

        for (int ring : {128, 1024, 2048, 4096}) check(phase1a_ring_supported(ring), "power-of-two ring");
        for (int ring : {-1, 0, 3, 1152, 2047}) {
            check(!phase1a_ring_supported(ring), "non-power-of-two ring");
            must_throw([&] { validate_phase1a_ring(ring); }, "unsupported Phase 1A ring");
        }

        const int block_cases[] = {1, 2, 7, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024, INT_MAX};
        const uint64_t cap_cases[] = {0, 1, 2, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256,
                                      1023, 1024, 1025, 2047, 2048, 2049, 65536, std::numeric_limits<uint64_t>::max()};
        for (int b = 1; b <= 32; ++b)
            for (int mb : block_cases)
                for (uint64_t cap : cap_cases) {
                    const FlashPlan p = plan_flash_groups(b, mb, cap);
                    const uint64_t room = cap / (uint64_t)mb;
                    const int expected_g = (int)std::min<uint64_t>(b, std::max<uint64_t>(1, room));
                    check(p.rows == b && p.group_size == expected_g, "group size equation");
                    check(p.group_count == (b - 1) / expected_g + 1, "group count equation");
                    check(p.direct == ((uint64_t)mb <= cap), "direct boundary");
                    int visited = 0;
                    for (int gi = 0; gi < p.group_count; ++gi) {
                        const FlashGroup g = flash_group(p, gi);
                        check(g.first == visited && g.rows >= 1 && g.rows <= p.group_size, "contiguous groups");
                        visited += g.rows;
                        if (p.direct) check(flash_group_fits(g.rows, mb, cap), "direct group must fit");
                        else check(!flash_group_fits(g.rows, mb, cap), "oversized row must chunk");
                    }
                    check(visited == b, "groups cover every row once");
                    must_throw([&] { flash_group(p, -1); }, "negative group index");
                    must_throw([&] { flash_group(p, p.group_count); }, "past-end group index");
                }
        must_throw([] { plan_flash_groups(0, 1, 1); }, "zero flash rows");
        must_throw([] { plan_flash_groups(33, 1, 100); }, "too many flash rows");
        must_throw([] { plan_flash_groups(1, 0, 1); }, "zero blocks");
        const FlashPlan edge = plan_flash_groups(32, 65, 32 * 65 - 1);
        check(edge.group_size == 31 && edge.group_count == 2, "capacity minus one");
        check(plan_flash_groups(32, 65, 32 * 65).group_count == 1, "exact capacity");
        const FlashPlan huge = plan_flash_groups(32, INT_MAX, std::numeric_limits<uint64_t>::max());
        check(huge.group_count == 1 && huge.direct, "overflow-free huge capacity");
        check(flash_group_fits(32, INT_MAX, std::numeric_limits<uint64_t>::max()), "division-based fit");

        const SlotBytes slot = phase1a_slot_bytes(8192);
        check(slot.swa == 40ull * 2048 * 4096 && slot.swa == 335544320, "SWA equation");
        check(slot.full == 16384ull * (8192 + 8192) && slot.full == 268435456, "full KV equation");
        check(slot.convolution == 7667712, "both convolution banks");
        check(slot.total == 611647488, "per-slot total");
        check(phase1a_slot_bytes(8191).full == 16384ull * (8191 + 8192), "unaligned V stride");
        check(phase1a_slot_bytes(8192, 512).swa == 83886080, "power-of-two 512 ring");
        must_throw([] { phase1a_slot_bytes(8192, 1152); }, "1152 ring belongs to Phase 1B");
        must_throw([] { phase1a_slot_bytes(0); }, "zero slot capacity");
        must_throw([] { phase1a_slot_bytes(std::numeric_limits<uint64_t>::max()); }, "slot byte overflow");

        const uint64_t increments[] = {21137408, 27686912, 41513984, 55341056};
        check(phase1a_workspace(1, 8192).logits == 8ull * 804096, "legacy eight-row logits floor");
        const int widths[] = {8, 16, 24, 32};
        for (int i = 0; i < 4; ++i) {
            const Workspace per_row = phase1a_workspace(widths[i], 8192, 0, false);
            const Workspace batched = phase1a_workspace(widths[i], 8192);
            check(per_row.total == increments[i], "blueprint incremental workspace");
            check(batched.total - per_row.total == (uint64_t)512 * std::max(0, widths[i] - 8), "batched argmax delta");
        }
        check(phase1a_workspace(8, 8192, 611967416, false).total + 8388608 == 641493432,
              "S8 blueprint staging reconciliation");
        const Workspace w = phase1a_workspace(32, 8192, 611967416);
        check(w.descriptors == 73728 && w.bias == 3145728 && w.logits == 25731072, "S32 metadata and logits");
        check(w.positions == 32768 && w.parts == 26357760 && w.argmax_delta == 12288, "S32 position, parts, argmax");
        check(w.dec_rows == 32 && w.total == 667320760, "S32 Phase 1A ledger");
        check(phase1a_workspace(32, 8192, 611967416, false).total + 8388608 == 675697080,
              "blueprint total includes Phase 1B staging");
        must_throw([] { phase1a_workspace(0, 8192); }, "zero workspace slots");
        must_throw([] { phase1a_workspace(33, 8192); }, "wide workspace overflow slots");
        must_throw([] { phase1a_workspace(32, 0); }, "zero workspace capacity");
        must_throw([] { phase1a_workspace(32, std::numeric_limits<uint64_t>::max()); }, "workspace overflow");

        // Phase 3B: INK_WIDE_PREP env + wide_prep_rows
        unsetenv("INK_WIDE_PREP");
        check(wide_config_from_env().wide_prep, "INK_WIDE_PREP default true");
        setenv("INK_WIDE_PREP", "0", 1);
        check(!wide_config_from_env().wide_prep, "INK_WIDE_PREP=0");
        setenv("INK_WIDE_PREP", "1", 1);
        check(wide_config_from_env().wide_prep, "INK_WIDE_PREP=1");
        for (const char *bad : {"", "2", "true", "auto", " 1"}) {
            setenv("INK_WIDE_PREP", bad, 1);
            must_throw([] { (void)wide_config_from_env(); }, "INK_WIDE_PREP invalid");
        }
        unsetenv("INK_WIDE_PREP");
        check(!wide_prep_rows(0) && !wide_prep_rows(8) && wide_prep_rows(9) && wide_prep_rows(16) && wide_prep_rows(32) &&
                  !wide_prep_rows(33),
              "wide_prep_rows bounds");
        must_throw([] { checked_mul(std::numeric_limits<uint64_t>::max(), 2); }, "multiply overflow");
        must_throw([] { checked_add(std::numeric_limits<uint64_t>::max(), 1); }, "add overflow");

        std::cout << "test_multi_plan: PASS (" << checks << " checks, B=1..32, S=1..32)\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
