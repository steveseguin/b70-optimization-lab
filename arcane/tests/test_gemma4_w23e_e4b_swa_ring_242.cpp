// Wave-23E Track B: Gemma-4 E4B bounded SWA ring gate (#242) + batched VMM reset (#231).
//
// Two builds of this file (driven by test_gemma4_w23e_e4b_swa_ring_242.py):
// The mirrored ring (gemma4_ring) is Muse Glimmer's now; Gemma 4 runs the circular one (gemma4_ring::native).
//   * -DW23E_HOST (g++, ASan/UBSan): E4B address model of the mirrored ring (W=512, cap=1024, 20 SWA ring owners + 18 shared-KV readers,
//     15 of them SWA) over 24 schedules at 16K/32K, rewind refusals, the POISON_OLD stale-row predicate and the
//     kernel's own row mapping, and the REAL Gemma4Graph::reset() / report_swa_ring_vmm() / VmmKvPool release code
//     (extracted by the runner into w23e_*.inc) against a fake queue + driver.
//   * default (icpx -fsycl, AOT bmg-g31): Card-5 0-ULP parity of an owner + a shared SWA reader on the ring (FP16
//     and Q8_0, POISON_OLD off / nan / finite) vs full linear K/V through the unchanged launch_kv_write_* and
//     launch_gqa_attn_impl, a ring-content audit against the linear rows, reset + a second sequence.
#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <iterator>
#include <vector>

#ifdef W23E_HOST
#define B70_GEMMA4_RING_HOST_ONLY 1
#include "gemma4_swa_kv_ring.hpp"
#else
#include "xe2_ops.hpp"
#include "gemma4_swa_kv_ring.hpp"
#include <random>
#endif

namespace R = b70::gemma4_ring;

#ifdef W23E_HOST
// ======================================================================================= host: E4B address model
namespace e4b {
constexpr int kLayers = 42, kKvFrom = 24, W = 512;
constexpr bool is_swa(int l) { return l % 6 != 5; }
constexpr int kv_source(int l) {
    if (l < kKvFrom) return l;
    for (int j = kKvFrom - 1; j >= 0; --j)
        if (is_swa(j) == is_swa(l)) return j;
    return -1;
}
constexpr int count_owners() { int n = 0; for (int l = 0; l < kKvFrom; ++l) n += is_swa(l); return n; }
constexpr int count_swa_readers() { int n = 0; for (int l = kKvFrom; l < kLayers; ++l) n += is_swa(l); return n; }
static_assert(count_owners() == 20 && kLayers - kKvFrom == 18 && count_swa_readers() == 15);
static_assert(kv_source(24) == 22 && kv_source(29) == 23);
static_assert(R::ring_cap(W) == 1024 && R::ring_rows(W) == 2048 && R::ring_max_m(W) == 513);
static_assert(R::poison_bits(R::PoisonOld::Nan).kv16 == 0x7e00 && R::poison_bits(R::PoisonOld::Nan).kv8x2 == 0x7f7f &&
              R::poison_bits(R::PoisonOld::Nan).scale == 0x7e00);
static_assert(R::poison_bits(R::PoisonOld::Finite).kv8x2 == 0x6363);

constexpr uint32_t kPoison = 0xffffffffu;
inline uint32_t enc(int owner, int pos) { return static_cast<uint32_t>(owner) * 1000000u + static_cast<uint32_t>(pos) + 1u; }

struct Sched { int ctx; int kind; R::PoisonOld poison; };
// kind 0..8: requests of one size {1,255,256,511,512,513,1023,1024,1025}, engine chunks <= 256 (MAX_PREFILL_CHUNK);
// 9: mixed requests, engine chunks; 10: mixed requests, ring-max chunks <= 513; 11: decode with short rewinds.
constexpr int kSizes[] = {1, 255, 256, 511, 512, 513, 1023, 1024, 1025};
constexpr int kMix[] = {1, 17, 255, 256, 511, 512, 513, 1023, 1024, 1025};

struct Stats { long calls = 0, swa_translates = 0, rows_checked = 0, stale_written = 0, rewinds = 0; int max_m = 0; };

int fail(const char* what, int a = 0, int b = 0, int c = 0) {
    std::printf("FAIL %s (%d %d %d)\n", what, a, b, c);
    return 1;
}

// One engine call at (pos, M): every SWA layer translates (owners write + mirror [+ poison]); every SWA layer reads.
int call(R::Config& cfg, std::vector<uint32_t*>& ring, std::vector<char>& mark, int pos, int M, Stats& st) {
    const int cap = cfg.cap;
    int rp0 = -1;
    for (int l = 0; l < kLayers; ++l) {
        if (!is_swa(l)) continue;
        const int rp = R::translate(cfg, pos, M);
        ++st.swa_translates;
        if (rp0 < 0) rp0 = rp;
        if (rp != rp0) return fail("translate differs across layers", l, rp, rp0);
        const int shift = pos - rp;
        if (shift % cap != 0 || shift % 128 != 0 || rp < 0) return fail("shift", pos, shift, cap);
        if (l < kKvFrom) {
            uint32_t* g = ring[static_cast<size_t>(l)];
            for (int m = 0; m < M; ++m) g[rp + m] = enc(l, pos + m);                       // launch_kv_write at rp
            for (int m = 0; m < M; ++m) { const int r = rp + m; g[r < cap ? r + cap : r - cap] = g[r]; }  // mirror
            if (cfg.poison != R::PoisonOld::Off) {                                         // stale rows -> poison
                const R::StaleSpan s = R::stale_span(pos, M, cfg.window, cap);
                for (int i = 0; i < 2 * s.stale; ++i) g[R::stale_row(i, s.first, s.stale, cap)] = kPoison;
                st.stale_written += 2 * s.stale;
            }
        }
        // Attention of layer l: reads its source ring over [lo, pos0 + M) at the translated rows.
        const int src = kv_source(l);
        const uint32_t* g = ring[static_cast<size_t>(src)];
        const int lo = R::live_lo(pos, cfg.window);
        for (int r = lo - shift; r < pos + M - shift; ++r) {
            if (g[r] != enc(src, r + shift)) return fail("ring row holds wrong position", l, r, pos);
            ++st.rows_checked;
        }
    }
    // Per query: clamp and window length unchanged by the shift (split-K / straddle routing stays identical).
    const int shift = pos - rp0;
    for (int m = 0; m < M; ++m) {
        const long long qp = pos + m, qr = rp0 + m;
        const long long lo = qp + 1 - W > 0 ? qp + 1 - W : 0, lor = qr + 1 - W > 0 ? qr + 1 - W : 0;
        if (lo - shift != lor || (qp + 1 - lo) != (qr + 1 - lor) || lor < 0 || qr >= 2LL * cap)
            return fail("query clamp", pos, m, static_cast<int>(lor));
    }
    // Stale set: kernel enumeration == spec predicate, no duplicates, disjoint from every row any query reads.
    const R::StaleSpan s = R::stale_span(pos, M, cfg.window, cap);
    std::fill(mark.begin(), mark.end(), 0);
    for (int i = 0; i < 2 * s.stale; ++i) {
        const int r = R::stale_row(i, s.first, s.stale, cap);
        if (r < 0 || r >= 2 * cap || mark[static_cast<size_t>(r)]) return fail("stale_row range/dup", i, r, pos);
        mark[static_cast<size_t>(r)] = 1;
    }
    for (int r = 0; r < 2 * cap; ++r)
        if ((mark[static_cast<size_t>(r)] != 0) != R::row_is_stale(r, pos, M, cfg.window, cap))
            return fail("stale_row != predicate", r, pos, M);
    for (int r = R::live_lo(pos, cfg.window) - shift; r < pos + M - shift; ++r)
        if (mark[static_cast<size_t>(r)]) return fail("read row marked stale", r, pos, M);
    ++st.calls;
    if (M > st.max_m) st.max_m = M;
    return 0;
}

int run_schedule(int idx, const Sched& sc) {
    const int cap = R::ring_cap(W), rows = 2 * cap;
    std::vector<uint32_t*> ring(kKvFrom, nullptr);
    for (int l = 0; l < kKvFrom; ++l)
        if (is_swa(l)) { ring[static_cast<size_t>(l)] = new uint32_t[static_cast<size_t>(rows)]; std::memset(ring[static_cast<size_t>(l)], 0, sizeof(uint32_t) * rows); }
    R::Config cfg; cfg.active = true; cfg.window = W; cfg.cap = cap; cfg.poison = sc.poison;
    std::vector<char> mark(static_cast<size_t>(rows));
    Stats st;
    int pos = 0, k = 0, bad = 0;
    while (pos < sc.ctx && !bad) {
        int req, chunk;
        if (sc.kind <= 8)       { req = kSizes[sc.kind]; chunk = 256; }
        else if (sc.kind == 9)  { req = kMix[k % 10]; chunk = 256; }
        else if (sc.kind == 10) { req = kMix[(k * 7) % 10]; chunk = R::ring_max_m(W); }
        else                    { req = 1 + (k % 4); chunk = 256; }
        ++k;
        req = std::min(req, sc.ctx - pos);
        for (int done = 0; done < req && !bad; ) {
            const int M = std::min(chunk, req - done);
            bad |= call(cfg, ring, mark, pos, M, st);
            pos += M; done += M;
        }
        if (sc.kind == 11 && !bad && pos > 4 && (k % 5 == 0)) {   // speculative-style rewind by 1..3 (legal slack)
            const int back = 1 + (k % 3);
            pos -= back;
            ++st.rewinds;
        }
    }
    for (uint32_t* p : ring) delete[] p;
    const char* pm = sc.poison == R::PoisonOld::Nan ? "nan" : sc.poison == R::PoisonOld::Finite ? "finite" : "off";
    std::printf("SCHED %2d ctx=%d kind=%d poison=%s calls=%ld swa_translates=%ld rows_checked=%ld stale_rows_written=%ld "
                "rewinds=%ld max_M=%d %s\n", idx, sc.ctx, sc.kind, pm, st.calls, st.swa_translates, st.rows_checked,
                st.stale_written, st.rewinds, st.max_m, bad ? "FAIL" : "ok");
    return bad;
}

int refusals() {
    int bad = 0;
    const int cap = R::ring_cap(W);
    // Deep rewind refused (existing fence).
    {
        R::Config c; c.active = true; c.window = W; c.cap = cap;
        for (int p = 0; p < 5000; p += 250) (void)R::translate(c, p, 250);
        bool threw = false;
        try { (void)R::translate(c, 5000 - cap, 1); } catch (const std::exception&) { threw = true; }
        bad |= !threw;
        std::printf("REFUSE deep_rewind=%d", threw ? 1 : 0);
    }
    // Oversize chunk refused.
    {
        R::Config c; c.active = true; c.window = W; c.cap = cap;
        bool threw = false;
        try { (void)R::translate(c, 4096, R::ring_max_m(W) + 1); } catch (const std::exception&) { threw = true; }
        bad |= !threw;
        std::printf(" oversize_m=%d", threw ? 1 : 0);
    }
    // Under POISON_OLD a rewind below the previous lo is refused; a re-run at the same pos0 and pos0 = 0 are not.
    {
        R::Config c; c.active = true; c.window = W; c.cap = cap; c.poison = R::PoisonOld::Nan;
        for (int p = 0; p < 3000; ++p) (void)R::translate(c, p, 1);
        bool same_ok = true, threw = false, restart_ok = true;
        try { (void)R::translate(c, 2999, 1); (void)R::translate(c, 2999, 1); } catch (...) { same_ok = false; }
        try { (void)R::translate(c, 2990, 1); } catch (const std::exception&) { threw = true; }
        try { (void)R::translate(c, 0, 17); (void)R::translate(c, 17, 1); } catch (...) { restart_ok = false; }
        R::Config d; d.active = true; d.window = W; d.cap = cap;   // the same rewind without poison stays legal
        bool plain_ok = true;
        for (int p = 0; p < 3000; ++p) (void)R::translate(d, p, 1);
        try { (void)R::translate(d, 2990, 1); } catch (...) { plain_ok = false; }
        bad |= !(same_ok && threw && restart_ok && plain_ok);
        std::printf(" poison_rewind=%d poison_same_pos_ok=%d poison_restart_ok=%d plain_short_rewind_ok=%d",
                    threw ? 1 : 0, same_ok ? 1 : 0, restart_ok ? 1 : 0, plain_ok ? 1 : 0);
    }
    // Gemma 4's circular ring: native::decide() fences, on without an environment, slots > 1 accepted; poison parse.
    {
        namespace N = R::native;
        auto decide = [](const char* ring, const char* poison, int slots, int tp, int ctx, bool aligned = true) {
            return N::decide(N::parse_ring_on(ring), N::parse_poison_old_warn(poison), W, slots, tp, ctx, aligned);
        };
        const bool wide = decide(nullptr, nullptr, 12, 1, 32768).active, tp = !decide("1", nullptr, 1, 2, 32768).active;
        const bool small = !decide("1", nullptr, 1, 1, 768).active, align = !decide("1", nullptr, 1, 1, 32768, false).active;
        const N::Config on = decide(nullptr, nullptr, 1, 1, 32768);
        const N::Config pn = decide("1", "NaN", 1, 1, 32768);
        const N::Config pf = decide("1", "finite", 1, 1, 32768);
        const N::Config pb = decide("1", "bogus", 1, 1, 32768);
        const bool off_zero = !decide("0", nullptr, 1, 1, 32768).active;
        const bool parse = R::parse_poison_old("nan") == R::PoisonOld::Nan && R::parse_poison_old("FINITE") == R::PoisonOld::Finite &&
                           R::parse_poison_old(nullptr) == R::PoisonOld::Off && R::parse_poison_old("") == R::PoisonOld::Off &&
                           R::parse_poison_old("0") == R::PoisonOld::Off && R::parse_poison_old("nanx") == R::PoisonOld::Off &&
                           R::parse_poison_old("na") == R::PoisonOld::Off;
        const bool ok = wide && tp && small && align && on.active && on.cap == 768 && on.rows() == 768 &&
                        on.poison == R::PoisonOld::Off && pn.poison == R::PoisonOld::Nan &&
                        pf.poison == R::PoisonOld::Finite && pb.poison == R::PoisonOld::Off && off_zero && parse;
        bad |= !ok;
        std::printf(" wide_ok=%d fences(tp,small,align)=%d%d%d default_on=%d zero_off=%d poison_env=%d\n", wide, tp, small, align,
                    on.active ? 1 : 0, off_zero ? 1 : 0, ok ? 1 : 0);
    }
    // Poison constants as numbers.
    {
        const _Float16 f123 = 123.0f16, f16v = 16.0f16;
        uint16_t b123, b16;
        std::memcpy(&b123, &f123, 2); std::memcpy(&b16, &f16v, 2);
        const R::PoisonBits fb = R::poison_bits(R::PoisonOld::Finite), nb = R::poison_bits(R::PoisonOld::Nan);
        _Float16 nanv; std::memcpy(&nanv, &nb.kv16, 2);
        const bool ok = fb.kv16 == b123 && fb.scale == b16 && static_cast<int8_t>(fb.kv8x2 & 0xff) == 99 &&
                        static_cast<int8_t>(nb.kv8x2 & 0xff) == 127 && nanv != nanv;
        bad |= !ok;
        std::printf("POISON_BITS nan=0x%04x/int8 %d finite=0x%04x(123.0)/int8 %d scale=0x%04x(16.0) %s\n", nb.kv16,
                    static_cast<int8_t>(nb.kv8x2 & 0xff), fb.kv16, static_cast<int8_t>(fb.kv8x2 & 0xff), fb.scale,
                    ok ? "ok" : "FAIL");
    }
    return bad;
}

int run_all() {
    int bad = 0, n = 0;
    for (int ctx : {16384, 32768})
        for (int kind = 0; kind < 12; ++kind) {
            // 32K: every schedule but the rewind one poisons (nan / finite alternating); 16K: every third (nan).
            R::PoisonOld p = R::PoisonOld::Off;
            if (kind != 11 && ctx == 32768) p = kind % 2 ? R::PoisonOld::Finite : R::PoisonOld::Nan;
            if (kind != 11 && ctx == 16384 && kind % 3 == 0) p = R::PoisonOld::Nan;
            bad |= run_schedule(n++, Sched{ctx, kind, p});
        }
    std::printf("E4B schedules=%d layers=42 swa_ring_owners=%d shared_kv_readers=18 swa_shared_readers=%d W=%d cap=%d %s\n",
                n, count_owners(), count_swa_readers(), W, R::ring_cap(W), bad ? "FAIL" : "PASS");
    return bad;
}
}  // namespace e4b

#ifdef W23E_RESET_HARNESS
// ======================================================================= host: real reset code vs a fake driver
namespace sycl { struct half { uint16_t bits; }; }
namespace fake {
namespace vmm_detail {
inline void check(int rc, const char* op) { if (rc) throw std::runtime_error(std::string(op) + " failed (fake)"); }
inline size_t round_up(size_t n, size_t a) { return (n + a - 1) / a * a; }
}  // namespace vmm_detail
#include "w23e_env_flag.inc"

struct Queue {
    int waits = 0;
    bool fail = false, dirty = false;
    void wait_and_throw() { ++waits; if (fail) throw std::runtime_error("drain failed (fake)"); dirty = false; }
    void wait() { ++waits; dirty = false; }
};
struct UnmapLog { std::vector<size_t> addrs; int fail_after = -1; bool unmapped_dirty = false; };
struct Driver {
    Queue* queue = nullptr;
    UnmapLog* log = nullptr;
    int zeVirtualMemUnmap_fn(int, size_t address, size_t) {
        if (queue->dirty) log->unmapped_dirty = true;   // graph work still pending on the queue
        if (static_cast<int>(log->addrs.size()) == log->fail_after) return 7;
        log->addrs.push_back(address);
        return 0;
    }
};
struct State {
    using Handle = size_t;
    struct { int ctx = 0; size_t page = 1; } native;
    Queue& queue;
    Driver api;
    std::vector<std::vector<Handle>> slots;
    std::vector<Handle> free;
    size_t stride = 0;
    mutable std::mutex mutex;
    bool rollback_failed = false;
    State(Queue& q, UnmapLog& log) : queue(q) { api.queue = &q; api.log = &log; }
#include "w23e_vmm_lock.inc"
    size_t addr(size_t slot, size_t index = 0) const noexcept { return (static_cast<size_t>(id) << 32) + slot * 4096 + index; }
    int id = 0;
#include "w23e_vmm_unmap.inc"
};
struct VmmKvPool {
    State s;
    VmmKvPool(Queue& q, UnmapLog& log) : s(q, log) {}
    State& state() const { return const_cast<State&>(s); }
    size_t page_size() const { return s.native.page; }
    size_t slot_va_size() const { return s.stride; }
    size_t total_committed_bytes() const { size_t n = 0; for (const auto& m : s.slots) n += m.size(); return n * s.native.page; }
    size_t total_physical_allocated_bytes() const { return total_committed_bytes() + s.free.size() * s.native.page; }
#include "w23e_vmm_release.inc"
};

constexpr int MAX_WIDE_BATCH = 8;
struct P2p { bool bound() const { return false; } void reset() {} float* cur() { return nullptr; } };
struct Dev { Queue q; };
struct Base { virtual ~Base() = default; virtual void reset() = 0; };
struct Graph : Base {
    struct Layer { bool has_kv = false, is_swa = false, attn_skip = false; int n_kv_heads = 2, head_dim = 256; };
    struct { int n_layers = 42; } cfg;
    std::vector<Layer> layers;
    Dev& dev;
    std::vector<Dev> devs;
    struct Peer { P2p p2p_partial; float* d_partial = nullptr; };
    std::vector<Peer> peers;
    P2p p2p_partial;
    float* d_partial = nullptr;
    bool tp_p2p_req = false, q8_kv = false, vmm_stats_ = false;
    int cur_pos = 77, wide_slots = 1, slot_ctx = 32768;
    bool mtp_h_valid_ = true;
    std::vector<uint8_t> slot_mtp_h_valid_;
    int mtp_req_steps_ = 1, mtp_req_drafted_ = 1, mtp_req_accepted_ = 1, mtp_req_tokens_ = 1;
    std::array<int, MAX_WIDE_BATCH> wide_slot_len{};
    std::array<int, MAX_WIDE_BATCH> wide_slot_floor{};
    std::array<std::vector<std::pair<int, int>>, MAX_WIDE_BATCH> slot_pic_spans_{};
    struct PrefixStub { void reset() {} };
    std::array<PrefixStub, MAX_WIDE_BATCH> slot_prefix_{};
    struct { int resets = 0; void on_reset() { ++resets; } } hc;
    R::native::Config swa_ring_;
#include "w23e_vmm_group.inc"
    std::map<size_t, VmmGroup> vmm_groups;
    std::array<int, MAX_WIDE_BATCH> vmm_committed{};
    explicit Graph(Dev& d) : dev(d) {}
#include "w23e_report.inc"
#include "w23e_reset.inc"
};

// Capture what report_swa_ring_vmm prints (glibc: stderr is assignable).
struct Capture {
    char* buf = nullptr; size_t len = 0; FILE* saved = nullptr;
    Capture() { saved = stderr; stderr = open_memstream(&buf, &len); }
    std::string take() { std::fflush(stderr); std::fclose(stderr); stderr = saved; std::string s(buf ? buf : ""); std::free(buf); buf = nullptr; return s; }
};
long field(const std::string& s, const char* key) {
    const std::string k = std::string(" ") + key + "=";
    const size_t p = s.find(k);
    if (p == std::string::npos) return -1;
    return std::strtol(s.c_str() + p + k.size(), nullptr, 10);
}

// Build the E4B graph: ring on -> one VMM group (4 full-attention owners, dim 1024); ring off -> two groups.
void build(Graph& g, bool ring, std::vector<std::unique_ptr<UnmapLog>>& logs, int pages_per_slot, bool sparse) {
    g.layers.assign(42, {});
    for (int l = 0; l < 42; ++l) {
        auto& lw = g.layers[static_cast<size_t>(l)];
        lw.is_swa = e4b::is_swa(l);
        lw.has_kv = l < e4b::kKvFrom;
        lw.head_dim = lw.is_swa ? 256 : 512;
    }
    g.swa_ring_ = {};
    if (ring) { g.swa_ring_.active = true; g.swa_ring_.window = 512; g.swa_ring_.cap = 768; g.swa_ring_.hw.fill(9); g.swa_ring_.last_lo.fill(3); }
    logs.emplace_back(std::make_unique<UnmapLog>());
    int id = 0;
    for (int l = 0; l < e4b::kKvFrom; ++l) {
        const auto& lw = g.layers[static_cast<size_t>(l)];
        if (ring && lw.is_swa) continue;
        const size_t row = static_cast<size_t>(lw.n_kv_heads) * lw.head_dim * 2;
        g.vmm_groups[row].owners.push_back(l);
    }
    for (auto& [row, grp] : g.vmm_groups) {
        grp.pool = std::make_unique<VmmKvPool>(g.dev.q, *logs.back());
        grp.pool->s.id = ++id;
        grp.pool->s.stride = row * static_cast<size_t>(g.slot_ctx);
        grp.pool->s.slots.resize(static_cast<size_t>(grp.slot_count(g.wide_slots)));
        for (size_t s = 0; s < grp.pool->s.slots.size(); ++s) {
            if (sparse && s % 3 == 1) continue;
            const int np = sparse ? 1 + static_cast<int>(s % 3) : pages_per_slot;
            for (int p = 0; p < np; ++p) grp.pool->s.slots[s].push_back(grp.pool->s.addr(s, static_cast<size_t>(p)));
        }
    }
    g.vmm_committed.fill(0);
    g.vmm_committed[0] = 4096;
}

int reset_cases() {
    int bad = 0, cases = 0;
    struct Mode { const char* env; bool batched; };
    for (const Mode md : {Mode{nullptr, true}, Mode{"1", true}, Mode{"0", false}}) {
        if (md.env) setenv("B70_GEMMA4_BATCH_VMM_RESET", md.env, 1); else unsetenv("B70_GEMMA4_BATCH_VMM_RESET");
        for (bool ring : {true, false})
            for (int scenario = 0; scenario < 6; ++scenario) {
                // 0 all mapped, 1 sparse, 2 none mapped, 3 drain fails, 4 unmap #4 fails, 5 rollback-poisoned pool
                Dev dev;
                Graph g(dev);
                std::vector<std::unique_ptr<UnmapLog>> logs;
                build(g, ring, logs, scenario == 2 ? 0 : 2, scenario == 1);
                UnmapLog& log = *logs.back();
                std::vector<std::vector<size_t>> expect_order;   // per group, in map order: slot asc, page desc
                size_t mapped_slots = 0, mapped_pages = 0;
                std::vector<size_t> order;
                for (auto& [row, grp] : g.vmm_groups)
                    for (const auto& sl : grp.pool->s.slots) {
                        mapped_slots += !sl.empty(); mapped_pages += sl.size();
                        for (auto it = sl.rbegin(); it != sl.rend(); ++it) order.push_back(*it);
                    }
                const size_t n_groups = g.vmm_groups.size();
                // Ring off: B70_GEMMA4_VMM_STATS=1 prints the line (except the sparse case, which checks silence).
                g.vmm_stats_ = !ring && scenario != 1;
                const int want_reports = (ring || g.vmm_stats_) ? 1 : 0;
                dev.q.dirty = true;                     // graph work pending before reset
                if (scenario == 3) dev.q.fail = true;
                if (scenario == 4) log.fail_after = 3;
                if (scenario == 5) g.vmm_groups.begin()->second.pool->s.rollback_failed = true;
                g.slot_mtp_h_valid_.assign(static_cast<size_t>(MAX_WIDE_BATCH), uint8_t{1});
                for (size_t s = 0; s < g.wide_slot_len.size(); ++s) {
                    g.wide_slot_len[s] = 100 + static_cast<int>(s);
                    g.wide_slot_floor[s] = 7 + static_cast<int>(s);
                    g.slot_mtp_h_valid_[s] = static_cast<uint8_t>(1 + (s % 2));
                }
                std::string err;
                Capture cap;
                try { g.reset(); } catch (const std::exception& e) { err = e.what(); }
                const std::string out = cap.take();
                const bool threw = !err.empty();
                const bool wide_markers_zero =
                    std::all_of(g.wide_slot_len.begin(), g.wide_slot_len.end(), [](int v) { return v == 0; }) &&
                    std::all_of(g.wide_slot_floor.begin(), g.wide_slot_floor.end(), [](int v) { return v == 0; }) &&
                    std::all_of(g.swa_ring_.hw.begin(), g.swa_ring_.hw.end(), [](int v) { return v == 0; }) &&
                    std::all_of(g.swa_ring_.last_lo.begin(), g.swa_ring_.last_lo.end(), [](int v) { return v == 0; });
                const bool slot_mtp_h_valid_zero =
                    g.slot_mtp_h_valid_.size() == static_cast<size_t>(MAX_WIDE_BATCH) &&
                    std::all_of(g.slot_mtp_h_valid_.begin(), g.slot_mtp_h_valid_.end(), [](uint8_t v) { return v == 0; });
                bool ok = wide_markers_zero && slot_mtp_h_valid_zero && g.cur_pos == 0 && !g.mtp_h_valid_ &&
                          g.hc.resets == 1 && !log.unmapped_dirty;
                const bool committed_zero = std::all_of(g.vmm_committed.begin(), g.vmm_committed.end(), [](int v) { return v == 0; });
                const int reports = static_cast<int>(std::count(out.begin(), out.end(), '\n'));
                switch (scenario) {
                case 0: case 1: case 2:
                    ok &= !threw && committed_zero && log.addrs == order && reports == want_reports;
                    ok &= dev.q.waits == static_cast<int>(md.batched ? n_groups : 1 + mapped_slots);
                    if (!want_reports) break;
                    for (auto& [row, grp] : g.vmm_groups) for (const auto& sl : grp.pool->s.slots) ok &= sl.empty();
                    ok &= field(out, "vmm_mapped_bytes") == 0 && field(out, "vmm_physical_bytes") == static_cast<long>(mapped_pages);
                    ok &= field(out, "swa_ring_owners") == (ring ? 20 : 0) && field(out, "swa_shared_readers") == (ring ? 15 : 0) &&
                          field(out, "shared_kv_readers") == 18 && field(out, "swa_ring_rows") == (ring ? 768 : 0) &&
                          field(out, "swa_ring_kv_bytes") == (ring ? 20L * 2 * 768 * 512 * 2 : 0) &&
                          field(out, "swa_linear_equiv_bytes") == (ring ? 20L * 2 * 32768 * 512 * 2 : 0) &&
                          field(out, "vmm_groups") == static_cast<long>(n_groups);
                    break;
                case 3:   // drain fails: nothing unmapped; batched clears committed first (legacy drains before clearing)
                    ok &= threw && log.addrs.empty() && dev.q.waits == 1 && reports == 0;
                    ok &= md.batched ? committed_zero : g.vmm_committed[0] == 4096;
                    break;
                case 4:   // 4th unmap fails: three unmapped, committed invalidated, error propagates
                    ok &= threw && err.find("zeVirtualMemUnmap") != std::string::npos && log.addrs.size() == 3 &&
                          std::equal(log.addrs.begin(), log.addrs.end(), order.begin()) && committed_zero && reports == 0;
                    ok &= dev.q.waits == (md.batched ? 1 : 3);   // legacy: dev drain + slot 0 + slot 1
                    if (ok) {   // recovery: the next reset finishes the job
                        log.fail_after = -1;
                        Capture c2;
                        try { g.reset(); } catch (...) { ok = false; }
                        (void)c2.take();
                        for (auto& [row, grp] : g.vmm_groups) for (const auto& sl : grp.pool->s.slots) ok &= sl.empty();
                        ok &= log.addrs == order;
                    }
                    break;
                case 5:   // a pool poisoned by a failed rollback: drained, nothing unmapped, error propagates
                    if (md.batched) ok &= threw && err.find("rollback") != std::string::npos && log.addrs.empty() &&
                                          committed_zero && dev.q.waits == 1 && reports == 0;
                    else ok &= threw && log.addrs.empty() && committed_zero && reports == 0;
                    break;
                }
                ++cases;
                if (!ok) {
                    ++bad;
                    std::printf("RESET FAIL env=%s ring=%d scenario=%d threw=%d err='%s' waits=%d unmapped=%zu "
                                "groups=%zu mapped_slots=%zu reports=%d\n%s", md.env ? md.env : "(unset)", ring, scenario,
                                threw, err.c_str(), dev.q.waits, log.addrs.size(), n_groups, mapped_slots, reports, out.c_str());
                } else if (scenario == 0) {
                    std::printf("RESET env=%s ring=%d groups=%zu mapped_slots=%zu pages=%zu waits=%d (%s)\n",
                                md.env ? md.env : "(unset)", ring, n_groups, mapped_slots, mapped_pages, dev.q.waits,
                                md.batched ? "one drain per VmmGroup" : "legacy per-slot drains");
                    if (md.batched && !md.env) std::printf("TELEMETRY %s", out.c_str());
                }
            }
    }
    unsetenv("B70_GEMMA4_BATCH_VMM_RESET");
    std::printf("RESET cases=%d %s\n", cases, bad ? "FAIL" : "PASS");
    return bad;
}
}  // namespace fake
#endif  // W23E_RESET_HARNESS

int main() {
    int bad = e4b::refusals();
    bad |= e4b::run_all();
#ifdef W23E_RESET_HARNESS
    bad |= fake::reset_cases();
#endif
    std::printf("%s\n", bad ? "HOST FAIL" : "HOST PASS");
    return bad ? 1 : 0;
}

#else  // !W23E_HOST
// =========================================================================================== GPU: Card-5 parity
namespace {
using namespace b70;
constexpr int W = 512, NH = 8, NKV = 2, HD = 256, KVD = NKV * HD;
constexpr int kReq[] = {1, 17, 255, 256, 511, 512, 513, 1023, 1024, 1025};
constexpr int kDecodeTail = 64;
constexpr int kCtx = 1 + 17 + 255 + 256 + 511 + 512 + 513 + 1023 + 1024 + 1025 + kDecodeTail;   // 5201
bool g_neg_live = false;   // negative control: poison one LIVE residue; parity must then FAIL

template <class T> T* dev_alloc(sycl::queue& q, size_t n) {
    T* p = sycl::malloc_device<T>(n, q);
    if (!p) throw std::runtime_error("malloc_device");
    q.memset(p, 0, n * sizeof(T)).wait();
    return p;
}
struct Side {
    int rows = 0;
    sycl::half *k16 = nullptr, *v16 = nullptr, *ksc = nullptr, *vsc = nullptr;
    int8_t *k8 = nullptr, *v8 = nullptr;
    void alloc(sycl::queue& q, int r) {
        rows = r;
        const size_t e = size_t(r) * KVD, s = size_t(r) * (KVD / 32);
        k16 = dev_alloc<sycl::half>(q, e); v16 = dev_alloc<sycl::half>(q, e);
        k8 = dev_alloc<int8_t>(q, e); v8 = dev_alloc<int8_t>(q, e);
        ksc = dev_alloc<sycl::half>(q, s); vsc = dev_alloc<sycl::half>(q, s);
    }
    void free(sycl::queue& q) { for (void* p : {(void*)k16, (void*)v16, (void*)ksc, (void*)vsc, (void*)k8, (void*)v8}) sycl::free(p, q); }
    // Planes as 16-bit units per row: K, V, (Q8) k_sc, v_sc.
    std::vector<std::vector<uint16_t>> fetch(sycl::queue& q, bool q8) const {
        std::vector<std::vector<uint16_t>> out;
        const size_t u = q8 ? KVD / 2 : KVD, us = KVD / 32;
        auto get = [&](const void* p, size_t units) {
            std::vector<uint16_t> h(size_t(rows) * units);
            q.memcpy(h.data(), p, h.size() * 2).wait();
            out.push_back(std::move(h));
        };
        get(q8 ? (const void*)k8 : (const void*)k16, u);
        get(q8 ? (const void*)v8 : (const void*)v16, u);
        if (q8) { get(ksc, us); get(vsc, us); }
        return out;
    }
};

template <bool Q8> void write(sycl::queue& q, Side& s, const float* dk, const float* dv, int M, int pos) {
    if constexpr (!Q8) launch_kv_write_f16(q, dk, dv, s.k16, s.v16, M, pos, NKV, HD);
    else launch_kv_write_q8(q, dk, dv, s.k8, s.ksc, s.v8, s.vsc, M, pos, NKV, HD);
}
template <bool Q8> void attn(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, Side& s, const float* dq, float* out, int M, int pos) {
    if constexpr (!Q8) launch_gqa_attn_impl<false>(q, dq, s.k16, s.v16, nullptr, nullptr, nullptr, nullptr, out, M, pos, NH, NKV, HD, 1.0f, W, nullptr, 0, &splitk_ws);
    else launch_gqa_attn_impl<true>(q, dq, nullptr, nullptr, s.k8, s.ksc, s.v8, s.vsc, out, M, pos, NH, NKV, HD, 1.0f, W, nullptr, 0, &splitk_ws);
}

struct Totals { long calls = 0, compares = 0, mismatches = 0, nan_outputs = 0, audits = 0, audit_bad = 0, stale_rows = 0; };

// Ring rows vs linear rows after a call at (pos, M): live rows (both copies) equal the linear row of their position,
// stale rows hold the poison pattern in every plane (when poison is on).
template <bool Q8>
long audit(sycl::queue& q, const Side& lin, const Side& rng, R::PoisonOld mode, int pos, int M, int cap, Totals& t) {
    const auto L = lin.fetch(q, Q8), G = rng.fetch(q, Q8);
    const R::PoisonBits b = R::poison_bits(mode);
    const int lo = R::live_lo(pos, W);
    long bad = 0;
    for (int r = 0; r < 2 * cap; ++r) {
        const bool stale = R::row_is_stale(r, pos, M, W, cap);
        const int p = lo + (((r % cap) - (lo % cap)) % cap + cap) % cap;
        for (size_t pl = 0; pl < G.size(); ++pl) {
            const size_t u = G[pl].size() / size_t(2 * cap);
            const uint16_t want_poison = pl < 2 ? (Q8 ? b.kv8x2 : b.kv16) : b.scale;
            for (size_t i = 0; i < u; ++i) {
                const uint16_t g = G[pl][size_t(r) * u + i];
                if (stale) { if (mode != R::PoisonOld::Off && g != want_poison) ++bad; }
                else if (g != L[pl][size_t(p) * u + i]) ++bad;
            }
        }
        if (stale && mode != R::PoisonOld::Off) ++t.stale_rows;
    }
    ++t.audits;
    t.audit_bad += bad;
    return bad;
}

// One sequence: requests kReq (chunked at chunk_cap) + a decode tail; owner and shared-reader attention per call.
template <bool Q8>
int sequence(sycl::queue& q, Side& lin, Side& rng, R::Config& cfg, R::PoisonOld mode, int chunk_cap, uint32_t seed,
             float* dq, float* dq2, float* dk, float* dv, float* o1, float* o2, float* r1, float* r2, Totals& t) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::gqa_splitk_workspace_floats(8, W, NH, HD, W));
    std::mt19937 gen(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hq, hq2, hk, hv, a, b;
    int pos = 0, bad = 0;
    std::vector<int> reqs(std::begin(kReq), std::end(kReq));
    for (int i = 0; i < kDecodeTail; ++i) reqs.push_back(1);
    for (size_t ri = 0; ri < reqs.size(); ++ri) {
        int last_pos = 0, last_m = 0;
        for (int done = 0; done < reqs[ri]; ) {
            const int M = std::min(chunk_cap, reqs[ri] - done);
            hq.resize(size_t(M) * NH * HD); hq2.resize(hq.size()); hk.resize(size_t(M) * KVD); hv.resize(hk.size());
            for (float& x : hq) x = nd(gen);
            for (float& x : hq2) x = nd(gen);
            for (float& x : hk) x = nd(gen);
            for (float& x : hv) x = nd(gen);
            q.memcpy(dq, hq.data(), hq.size() * 4); q.memcpy(dq2, hq2.data(), hq2.size() * 4);
            q.memcpy(dk, hk.data(), hk.size() * 4); q.memcpy(dv, hv.data(), hv.size() * 4);
            // Linear reference: owner write + owner attention + shared-reader attention.
            write<Q8>(q, lin, dk, dv, M, pos);
            attn<Q8>(q, splitk_ws, lin, dq, o1, M, pos);
            attn<Q8>(q, splitk_ws, lin, dq2, r1, M, pos);
            // Ring: owner translate + write + mirror + poison; the shared reader translates again (same rp).
            const int rp = R::translate(cfg, pos, M);
            write<Q8>(q, rng, dk, dv, M, rp);
            if constexpr (!Q8) R::launch_mirror(q, false, rng.k16, rng.v16, nullptr, nullptr, rp, M, cfg.cap, KVD);
            else R::launch_mirror(q, true, rng.k8, rng.v8, rng.ksc, rng.vsc, rp, M, cfg.cap, KVD);
            const int ppos = g_neg_live ? pos + 1 : pos;
            if (!g_neg_live || R::ring_span_ok(ppos, M, W, cfg.cap)) {
                if constexpr (!Q8) R::launch_poison(q, mode, false, rng.k16, rng.v16, nullptr, nullptr, ppos, M, W, cfg.cap, KVD);
                else R::launch_poison(q, mode, true, rng.k8, rng.v8, rng.ksc, rng.vsc, ppos, M, W, cfg.cap, KVD);
            }
            attn<Q8>(q, splitk_ws, rng, dq, o2, M, rp);
            const int rp2 = R::translate(cfg, pos, M);
            if (rp2 != rp) { std::printf("reader translate %d != %d\n", rp2, rp); ++bad; }
            attn<Q8>(q, splitk_ws, rng, dq2, r2, M, rp2);
            q.wait_and_throw();
            for (auto [x, y, who] : {std::tuple{o1, o2, "owner"}, std::tuple{r1, r2, "reader"}}) {
                a.resize(size_t(M) * NH * HD); b.resize(a.size());
                q.memcpy(a.data(), x, a.size() * 4); q.memcpy(b.data(), y, b.size() * 4).wait();
                ++t.compares;
                for (float f : b) if (f != f) { ++t.nan_outputs; break; }
                if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) {
                    size_t n = 0; for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], 4) != 0;
                    if (t.mismatches < 6)
                        std::printf("MISMATCH %s %s poison=%d pos0=%d M=%d ring_pos0=%d diff_elems=%zu\n", Q8 ? "q8" : "f16",
                                    who, static_cast<int>(mode), pos, M, rp, n);
                    ++t.mismatches; ++bad;
                }
            }
            ++t.calls;
            last_pos = pos; last_m = M;
            pos += M; done += M;
        }
        // Audit the ring after each request of the prefill list and at the end of the decode tail.
        if (!g_neg_live && (ri < std::size(kReq) || ri + 1 == reqs.size()))
            bad += audit<Q8>(q, lin, rng, mode, last_pos, last_m, cfg.cap, t) ? 1 : 0;
    }
    return bad;
}

template <bool Q8>
int parity(sycl::queue& q, R::PoisonOld mode, Totals& t) {
    const int cap = R::ring_cap(W);
    Side lin, rng;
    lin.alloc(q, kCtx);
    rng.alloc(q, R::ring_rows(W));
    const int maxM = R::ring_max_m(W);
    float* dq = dev_alloc<float>(q, size_t(maxM) * NH * HD);
    float* dq2 = dev_alloc<float>(q, size_t(maxM) * NH * HD);
    float* dk = dev_alloc<float>(q, size_t(maxM) * KVD);
    float* dv = dev_alloc<float>(q, size_t(maxM) * KVD);
    float* o1 = dev_alloc<float>(q, size_t(maxM) * NH * HD);
    float* o2 = dev_alloc<float>(q, size_t(maxM) * NH * HD);
    float* r1 = dev_alloc<float>(q, size_t(maxM) * NH * HD);
    float* r2 = dev_alloc<float>(q, size_t(maxM) * NH * HD);
    R::Config cfg; cfg.active = true; cfg.window = W; cfg.cap = cap; cfg.poison = mode;
    const Totals before = t;
    // Sequence 1: engine chunks (<= 256). Reset (pos0 = 0, buffers NOT cleared). Sequence 2: ring-max chunks (<= 513).
    int bad = sequence<Q8>(q, lin, rng, cfg, mode, 256, Q8 ? 11u : 5u, dq, dq2, dk, dv, o1, o2, r1, r2, t);
    bad += sequence<Q8>(q, lin, rng, cfg, mode, maxM, Q8 ? 13u : 7u, dq, dq2, dk, dv, o1, o2, r1, r2, t);
    const char* pm = mode == R::PoisonOld::Nan ? "nan" : mode == R::PoisonOld::Finite ? "finite" : "off";
    std::printf("PARITY %s poison=%s seqs=2 ctx_per_seq=%d calls=%ld compares=%ld mismatches=%ld nan_outputs=%ld "
                "audits=%ld audit_bad_units=%ld stale_rows_audited=%ld\n", Q8 ? "q8" : "f16", pm, kCtx,
                t.calls - before.calls, t.compares - before.compares, t.mismatches - before.mismatches,
                t.nan_outputs - before.nan_outputs, t.audits - before.audits, t.audit_bad - before.audit_bad,
                t.stale_rows - before.stale_rows);
    lin.free(q); rng.free(q);
    for (float* p : {dq, dq2, dk, dv, o1, o2, r1, r2}) sycl::free(p, q);
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    g_neg_live = argc > 1 && std::string(argv[1]) == "--neg-live";
    const char* want_bdf = std::getenv("W23E_EXPECT_BDF");
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const auto d = q.get_device();
    std::string bdf = "?";
    if (d.has(sycl::aspect::ext_intel_pci_address)) bdf = d.get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("device %s pci=%s in_order=%d W=%d cap=%d rows=%d linear=%d maxM=%d NH=%d NKV=%d HD=%d\n",
                d.get_info<sycl::info::device::name>().c_str(), bdf.c_str(), q.is_in_order() ? 1 : 0, W, R::ring_cap(W),
                R::ring_rows(W), kCtx, R::ring_max_m(W), NH, NKV, HD);
    if (want_bdf && *want_bdf && bdf != want_bdf) {
        std::printf("FAIL wrong card: pci=%s expected %s (no kernel launched)\n", bdf.c_str(), want_bdf);
        return 2;
    }
    Totals t;
    int bad = 0;
    if (g_neg_live) {
        bad = parity<false>(q, R::PoisonOld::Nan, t);
        std::printf("NEG_LIVE nan_outputs=%ld mismatches=%ld %s\n", t.nan_outputs, t.mismatches, bad ? "FAIL (expected)" : "PASS (unexpected)");
        return bad ? 1 : 0;
    }
    for (R::PoisonOld m : {R::PoisonOld::Off, R::PoisonOld::Nan, R::PoisonOld::Finite}) {
        bad += parity<false>(q, m, t);
        bad += parity<true>(q, m, t);
    }
    std::printf("TOTAL calls=%ld compares=%ld mismatches=%ld nan_outputs=%ld audits=%ld audit_bad_units=%ld\n", t.calls,
                t.compares, t.mismatches, t.nan_outputs, t.audits, t.audit_bad);
    std::printf("%s\n", bad == 0 && t.nan_outputs == 0 ? "PASS 0-ULP" : "FAIL");
    return bad == 0 && t.nan_outputs == 0 ? 0 : 1;
}
#endif  // W23E_HOST
