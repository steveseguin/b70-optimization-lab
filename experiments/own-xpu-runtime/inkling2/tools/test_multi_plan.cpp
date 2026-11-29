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
    for (int seqs : {1, 16, 17, 32})
        for (int ctx : {4095, 4096, 4097, 9216}) {
            const bool automatic = seqs > 16 && ctx > 4096;
            check(ring9_enabled(Ring9Mode::Auto, seqs, ctx) == automatic, "ring9 auto boundary");
            check(ring9_enabled(Ring9Mode::Off, seqs, ctx) == false, "ring9 forced off");
            check(ring9_enabled(Ring9Mode::On, seqs, ctx), "ring9 forced on");
        }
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
