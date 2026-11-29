#define INK_WIDE_MULTI 1
#include "../src/multi_plan.hpp"
#define INK_XQ_WIDE_HOST_ONLY
#include "../src/xmx_q_wide.hpp"

#include <climits>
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

    const char *const keys[] = {"INK_WIDE_MOE", "INK_WIDE_FULLK", "INK_WIDE_XQ", "INK_WIDE_OUT", "INK_RING9", "INK_SWA_CS1", "INK_WIDE_DENSE"};
    for (const char *k : keys) check(unsetenv(k) == 0, "unset wide env");
    WideConfig c = wide_config_from_env();
    check(c.wide_moe && c.wide_fullk && c.wide_xq && c.wide_out && c.ring9 == Ring9Mode::Auto && c.swa_cs1 && c.wide_dense == 2,
          "wide env defaults (MoE/FullK/XQ/Out/CS1 on, wide dense 2)");
    check(WideConfig{}.wide_fullk && WideConfig{}.wide_xq && WideConfig{}.wide_out && WideConfig{}.swa_cs1 && WideConfig{}.wide_dense == 2,
          "WideConfig member defaults");
    for (int n = -1; n <= 40; ++n) {
        check(wide_out_rows(n) == (n >= 9 && n <= 32), "INK_WIDE_OUT eligible row gate 9..32");
        check(wide_out_paired(n) == (n > 16), "INK_WIDE_OUT paired DenseT2 gate >16");
    }
    check(setenv("INK_WIDE_MOE", "0", 1) == 0 && setenv("INK_WIDE_FULLK", "0", 1) == 0 &&
              setenv("INK_WIDE_XQ", "0", 1) == 0 && setenv("INK_WIDE_OUT", "0", 1) == 0 &&
              setenv("INK_RING9", "1", 1) == 0 && setenv("INK_SWA_CS1", "0", 1) == 0 &&
              setenv("INK_WIDE_DENSE", "0", 1) == 0,
          "set wide env");
    c = wide_config_from_env();
    check(!c.wide_moe && !c.wide_fullk && !c.wide_xq && !c.wide_out && c.ring9 == Ring9Mode::On && !c.swa_cs1 && c.wide_dense == 0,
          "wide env values (MoE/FullK/XQ/Out off, CS2, wide dense off)");
    check(setenv("INK_WIDE_FULLK", "1", 1) == 0 && setenv("INK_WIDE_OUT", "1", 1) == 0 &&
              wide_config_from_env().wide_fullk && wide_config_from_env().wide_out,
          "explicit INK_WIDE_FULLK=1 and INK_WIDE_OUT=1");
    for (const char *bad_key : {"INK_WIDE_FULLK", "INK_WIDE_OUT"}) {
        for (const char *v : {"", "00", "01", "2", "-1", "true", "auto", " 1", "1 "}) {
            check(setenv(bad_key, v, 1) == 0, "set invalid wide fullk/out");
            must_throw([&] { (void)wide_config_from_env(); }, "environment-wide invalid INK_WIDE_FULLK/OUT");
        }
        check(unsetenv(bad_key) == 0, "clear wide fullk/out");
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
