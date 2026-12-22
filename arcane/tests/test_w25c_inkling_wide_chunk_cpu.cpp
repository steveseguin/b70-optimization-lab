// Wave-25C Track A: Inkling-2-Mini wide slot-addressed chunked prefill (WC, slot_chunk=1). CPU-only.
//
// 1. Source contract on src/models/inkling2_wide.hpp: the B70_INK_WIDE_XMX_PREFILL toggle, supports_slot_prefill,
//    prefill_slot_chunk (argument checks before any state change, slot restart through reset_seq(slot)), the shared
//    feed_slot loop (B70_WIDE_SKIP_UNUSED_LM head rule, plan.table = (m == 1)).
// 2. A host mirror of the feed_slot chunk loop and of the prefill_slot_chunk slot state machine.
// 3. A host simulation of a prompt step's windowed K/V traffic (the sequence's Ring9 history -> the shared 2,048-position
//    staging ring -> attention over [p - 1023, p] -> commit back), checking every read position holds that position's
//    own value, across pos0 = 0/256/1024/1152/2048, M = 1..2048, interleaved with one-token wide decode rows of other
//    slots (no slot ever sees another slot's value; the shared staging ring carries no meaning between steps).
//
// Build: g++ -std=c++20 -O2 tests/test_w25c_inkling_wide_chunk_cpu.cpp -o /tmp/t && /tmp/t [path/to/inkling2_wide.hpp]
//        g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined ... (same)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0, checks = 0;
#define CHECK(cond)                                                                                     \
    do {                                                                                                \
        ++checks;                                                                                       \
        if (!(cond)) {                                                                                  \
            ++failures;                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
        }                                                                                               \
    } while (0)

// ---- constants mirrored from inkling2_wide.hpp / xe2_swa_relpe.hpp (the contract test pins them) ----------------
constexpr int window = 1024, stage_ring = 2048, max_prompt_chunk = stage_ring - window - 15;
constexpr int PVB = 128, RING9 = 9 * PVB;
constexpr int ring9_slot(int pos) { return ((pos >> 7) % 9) * 128 + (pos & 127); }
constexpr int stage_slot(int pos) { return pos & (stage_ring - 1); }   // CacheMap::mask
static_assert(RING9 == 1152 && max_prompt_chunk == 1009);

// ---- 1. source contract ----------------------------------------------------------------------------------------
std::string read_file(const std::string &path) {
    std::ifstream f(path);
    if (!f) return {};
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
std::string header_path(int argc, char **argv) {
    if (argc > 1) return argv[1];
    std::string here = __FILE__;
    const auto cut = here.find_last_of('/');
    here = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    return here + "/../src/models/inkling2_wide.hpp";
}
// The body of the first function whose signature contains `sig` (brace matched).
std::string body_of(const std::string &src, const std::string &sig) {
    const auto at = src.find(sig);
    if (at == std::string::npos) return {};
    const auto open = src.find('{', at + sig.size());
    if (open == std::string::npos) return {};
    int depth = 0;
    for (size_t i = open; i < src.size(); ++i) {
        if (src[i] == '{') ++depth;
        else if (src[i] == '}' && --depth == 0) return src.substr(open, i - open + 1);
    }
    return {};
}
bool has(const std::string &s, const std::string &x) { return s.find(x) != std::string::npos; }
bool before(const std::string &s, const std::string &a, const std::string &b) {
    const auto i = s.find(a), j = s.find(b);
    return i != std::string::npos && j != std::string::npos && i < j;
}

void source_contract(const std::string &src) {
    CHECK(!src.empty());
    // the toggle: default on, 0/false/off/no (any case) off
    CHECK(has(src, "const bool wide_xmx_prefill_on"));
    CHECK(has(src, "std::getenv(\"B70_INK_WIDE_XMX_PREFILL\")"));
    CHECK(has(src, "if (!raw || !*raw) return true;"));
    CHECK(has(src, "std::tolower(static_cast<unsigned char>(c))"));
    CHECK(has(src, "mode != \"0\" && mode != \"false\" && mode != \"off\" && mode != \"no\""));
    CHECK(has(src, "#include <cctype>"));
    // capability
    CHECK(has(src, "bool supports_slot_prefill() const noexcept override { return wide_xmx_prefill_on && nslots > 1 && "
                   "chunk >= 2; }"));
    // prefill_slot_chunk: every check before any state change; restart via reset_seq(slot); continue-or-restart rule
    const auto wc = body_of(src, "int32_t prefill_slot_chunk(int slot, int pos0, const int32_t* tokens, int M, "
                                 "bool compute_logits) override");
    CHECK(!wc.empty());
    CHECK(has(wc, "if (!supports_slot_prefill()) throw std::runtime_error("));
    CHECK(has(wc, "check_slot(slot);"));
    CHECK(has(wc, "if (!tokens || M < 1) throw"));
    CHECK(has(wc, "if (pos0 < 0 || M > capacity - pos0) throw"));
    CHECK(has(wc, "check_tokens(tokens, M);"));
    CHECK(has(wc, "if (pos0 != 0 && pos0 != seq_position[size_t(slot)])"));
    CHECK(has(wc, "std::invalid_argument("));
    CHECK(has(wc, "if (pos0 == 0 && seq_position[size_t(slot)] != 0) reset_seq(slot);"));
    CHECK(has(wc, "return feed_slot(slot, tokens, M, compute_logits);"));
    for (const char *check : {"supports_slot_prefill()", "check_slot(slot)", "!tokens || M < 1", "capacity - pos0",
                              "check_tokens(tokens, M)", "pos0 != seq_position"})
        CHECK(before(wc, check, "reset_seq(slot)"));
    CHECK(before(wc, "reset_seq(slot)", "feed_slot("));
    // prefill_seq is the compute_logits = true case of the same loop
    const auto ps = body_of(src, "int32_t prefill_seq(int slot, const int32_t* tokens, int n)");
    CHECK(has(ps, "return feed_slot(slot, tokens, n, true);"));
    CHECK(!has(ps, "guarded("));
    // the shared loop
    const auto fs = body_of(src, "int32_t feed_slot(int slot, const int32_t* tokens, int n, bool compute_logits)");
    CHECK(!fs.empty());
    CHECK(has(fs, "static const bool skip_unused = env_flag(\"B70_WIDE_SKIP_UNUSED_LM\", true);"));
    CHECK(has(fs, "const int m = std::min(chunk, n - done);"));
    CHECK(has(fs, "const bool last = done + m == n;"));
    CHECK(has(fs, "const bool want = (compute_logits || !skip_unused) && last;"));
    CHECK(has(fs, "plan.rows = want ? 1 : 0;"));
    CHECK(has(fs, "plan.table = (m == 1);"));
    CHECK(has(fs, "plan.slot = slot; plan.pos0 = pos; plan.par = seq_parity[size_t(slot)]; plan.max_pos = pos;"));
    CHECK(has(fs, "staged_rows[0] = swa_relpe::WideRow{slot, pos, plan.par, 0};"));
    CHECK(has(fs, "guarded(tokens + done, plan, want ? &out : nullptr);"));
    CHECK(has(fs, "seq_parity[size_t(slot)] ^= 1;"));
    CHECK(has(fs, "valid_rows = 1;"));
    CHECK(has(fs, "return compute_logits ? id : -1;"));
    CHECK(has(src, "valid_rows = 0;\n        try {\n            run_step("));   // guarded() clears valid_rows first
    // the geometry this test simulates
    CHECK(has(src, "static constexpr int stage_ring = 2048;"));
    CHECK(has(src, "rel_width = 16, window = 1024"));
    CHECK(has(src, "static constexpr int max_prompt_chunk = stage_ring - window - 15;"));
    CHECK(has(src, "return std::min({ctx, chunk, max_prompt_chunk});"));
    CHECK(has(src, "const int read_lo = std::max(0, plan.pos0 - (window - 1)) & ~15;"));
    CHECK(has(src, "swa_relpe::launch_cache_copy(q, own, stage, read_lo, plan.pos0, kv_width);"));
    // Wave26A shares a single commit range across f16, Q8 and Q4 storage.
    // Keep the original Ring9 bound pinned, plus each format's slot-local route.
    CHECK(has(src, "const int end = plan.pos0 + m;  // the step's positions back to the sequence's ring"));
    CHECK(has(src, "const int lo = std::max(plan.pos0, end - swa_relpe::RING9);"));
    CHECK(has(src, "if (q4_kv) swa_relpe_q4::gather_q4_to_f16(q, h.q4, plan.slot, stage, read_lo, plan.pos0);"));
    CHECK(has(src, "swa_relpe_q8::launch_cache_gather_q8_to_f16(q, wide_cache_q8(il), plan.slot, kv_heads,\n"
                   "                                                               stage, read_lo, plan.pos0);"));
    CHECK(has(src, "if (q4_kv) swa_relpe_q4::commit_f16_to_q4(q, stage, h.q4, plan.slot, lo, end);"));
    CHECK(has(src, "swa_relpe_q8::launch_cache_commit_f16_to_q8(q, stage, wide_cache_q8(il), plan.slot, kv_heads, lo, end);"));
    CHECK(has(src, "swa_relpe::launch_cache_copy(q, stage, own, lo, end, kv_width);"));
    CHECK(before(src, "const int lo = std::max(plan.pos0, end - swa_relpe::RING9);",
                      "swa_relpe::launch_cache_copy(q, stage, own, lo, end, kv_width);"));
    CHECK(has(src, "h.ring9 = il % 6 != 5;"));
    CHECK(has(src, "h.vld = h.ring9 ? swa_relpe::RING9 : int(linear);"));
    // a prompt step addresses only its own slot (history offset, state blocks)
    CHECK(has(src, "Kc = h.key + size_t(plan.slot) * h.slot_halves, *Vc = h.value + size_t(plan.slot) * h.slot_halves;"));
    CHECK(has(src, "prep.st_in = state_block(plan.par, plan.slot)"));
    CHECK(has(src, "prep.st_out = state_block(plan.par ^ 1, plan.slot)"));
    CHECK(has(src, "conv.st_in = state_block(plan.par, plan.slot)"));
    // the per-row wide paths (row table) are decode-only or one-row steps
    CHECK(has(src, "if (plan.table && plan.m > 1) {"));
    CHECK(has(src, "if (m > 8 && plan.table && (jobs.jobs[0].compact"));
    CHECK(has(src, "m > 8 && m <= 32 && !std::getenv(\"B70_DISABLE_WO_ESIMD\") && plan.table"));
}

// ---- 2. feed_slot / prefill_slot_chunk mirror ----------------------------------------------------------------------
struct MPlan { int m, rows; bool table; int slot, pos0, par; bool ids_out; };
struct Slot { int pos = 0, par = 0; };

struct Mirror {
    int capacity, nslots, chunk;
    bool on = true, skip_unused = true;
    std::vector<Slot> s;
    std::vector<MPlan> log;
    int valid_rows = 0, resets = 0;
    Mirror(int ctx, int slots, int prompt_chunk)
        : capacity(ctx), nslots(slots), chunk(std::min({ctx, prompt_chunk, max_prompt_chunk})), s(size_t(slots)) {}
    bool supports() const { return on && nslots > 1 && chunk >= 2; }
    void reset_seq(int slot) { s[size_t(slot)] = {}; valid_rows = 0; ++resets; }
    int32_t feed(int slot, int n, bool compute_logits) {
        int &pos = s[size_t(slot)].pos;
        int32_t id = -1;
        for (int done = 0; done < n;) {
            const int m = std::min(chunk, n - done);
            const bool last = done + m == n;
            const bool want = (compute_logits || !skip_unused) && last;
            log.push_back({m, want ? 1 : 0, m == 1, slot, pos, s[size_t(slot)].par, want});
            valid_rows = 0;
            const int32_t out = 1000 + pos + m - 1;   // stand-in arg-max: the step's last position
            pos += m;
            s[size_t(slot)].par ^= 1;
            done += m;
            if (want) { valid_rows = 1; if (compute_logits) id = out; }
        }
        return compute_logits ? id : -1;
    }
    int32_t wc(int slot, int pos0, int M, bool compute_logits, bool null_tokens = false) {
        if (!supports()) throw std::runtime_error("slot prefill unsupported");
        if (slot < 0 || slot >= nslots) throw std::out_of_range("slot");
        if (null_tokens || M < 1) throw std::invalid_argument("empty");
        if (pos0 < 0 || M > capacity - pos0) throw std::invalid_argument("overflow");
        if (pos0 != 0 && pos0 != s[size_t(slot)].pos) throw std::invalid_argument("continue or restart");
        if (pos0 == 0 && s[size_t(slot)].pos != 0) reset_seq(slot);
        return feed(slot, M, compute_logits);
    }
    void decode(const std::vector<int> &slots) {   // decode_wide: one row per slot
        for (int x : slots) { ++s[size_t(x)].pos; s[size_t(x)].par ^= 1; }
        valid_rows = int(slots.size());
    }
};

template<class E, class F> bool throws(F &&f) {
    try { f(); } catch (const E &) { return true; } catch (...) { return false; }
    return false;
}

void chunk_loop_tests() {
    const int Ms[] = {1, 2, 8, 9, 32, 33, 256, 512, 513, 2048};
    const int P0[] = {0, 256, 1024, 1152, 2048};
    for (bool skip : {true, false})
        for (bool want : {false, true})
            for (int M : Ms)
                for (int p0 : P0) {
                    Mirror g(8192, 4, 512);
                    g.skip_unused = skip;
                    CHECK(g.chunk == 512 && g.supports());
                    if (p0) g.feed(2, p0, false);   // bring slot 2 to p0
                    g.log.clear();
                    const int par0 = g.s[2].par;
                    const int32_t r = g.wc(2, p0, M, want);
                    // chunks: contiguous, cover [p0, p0 + M), each <= chunk, all full but the last
                    int pos = p0, total = 0;
                    for (size_t i = 0; i < g.log.size(); ++i) {
                        const auto &pl = g.log[i];
                        const bool last = i + 1 == g.log.size();
                        CHECK(pl.slot == 2 && pl.pos0 == pos && pl.m >= 1 && pl.m <= g.chunk);
                        CHECK(last || pl.m == g.chunk);
                        CHECK(pl.table == (pl.m == 1));
                        CHECK(pl.par == ((par0 + int(i)) & 1));                 // parity alternates per step
                        CHECK(pl.rows == ((last && (want || !skip)) ? 1 : 0));  // head only on the last step
                        CHECK(pl.ids_out == (pl.rows == 1));
                        pos += pl.m; total += pl.m;
                    }
                    CHECK(total == M && int(g.log.size()) == (M + g.chunk - 1) / g.chunk);
                    CHECK(g.s[2].pos == p0 + M);
                    CHECK(g.s[2].par == ((par0 + int(g.log.size())) & 1));
                    CHECK(r == (want ? 1000 + p0 + M - 1 : -1));
                    CHECK(g.valid_rows == ((want || !skip) ? 1 : 0));
                    // no other slot moved
                    for (int x : {0, 1, 3}) CHECK(g.s[size_t(x)].pos == 0 && g.s[size_t(x)].par == 0);
                }
    // prefill_seq == the compute_logits = true case: same plans regardless of skip_unused
    for (int M : Ms) {
        Mirror a(8192, 2, 512), b(8192, 2, 512);
        b.skip_unused = false;
        a.feed(1, M, true); b.feed(1, M, true);
        CHECK(a.log.size() == b.log.size());
        for (size_t i = 0; i < a.log.size(); ++i) CHECK(a.log[i].rows == b.log[i].rows && a.log[i].m == b.log[i].m);
    }
    // the slot state machine
    {
        Mirror g(4096, 3, 512);
        CHECK(throws<std::out_of_range>([&] { g.wc(3, 0, 4, true); }));
        CHECK(throws<std::out_of_range>([&] { g.wc(-1, 0, 4, true); }));
        CHECK(throws<std::invalid_argument>([&] { g.wc(0, 0, 0, true); }));
        CHECK(throws<std::invalid_argument>([&] { g.wc(0, 0, 4, true, true); }));
        CHECK(throws<std::invalid_argument>([&] { g.wc(0, -1, 4, true); }));
        CHECK(throws<std::invalid_argument>([&] { g.wc(0, 0, 4097, true); }));
        CHECK(throws<std::invalid_argument>([&] { g.wc(0, 4096, 1, true); }));
        CHECK(throws<std::invalid_argument>([&] { g.wc(0, 5000, 1, true); }));
        CHECK(throws<std::invalid_argument>([&] { g.wc(0, 7, 4, true); }));   // pos0 != the slot's position
        CHECK(g.s[0].pos == 0 && g.resets == 0 && g.log.empty());           // nothing moved on a rejected call
        g.wc(0, 0, 300, false);
        g.decode({1, 0, 2});                                                 // a wide tick between chunks
        CHECK(throws<std::invalid_argument>([&] { g.wc(0, 300, 4, true); }));  // slot 0 is now at 301
        CHECK(g.wc(0, 301, 4, true) == 1000 + 304);
        CHECK(g.s[0].pos == 305 && g.s[1].pos == 1 && g.s[2].pos == 1);
        CHECK(g.wc(0, 0, 9, true) == 1000 + 8);                              // restart: reset_seq(0) first
        CHECK(g.resets == 1 && g.s[0].pos == 9 && g.s[0].par == 1 && g.s[1].pos == 1 && g.s[2].pos == 1);
        CHECK(g.wc(2, 1, 4095, false) == -1);                                // fills slot 2 to the context
        CHECK(g.s[2].pos == 4096);
        CHECK(throws<std::invalid_argument>([&] { g.wc(2, 4096, 1, true); }));
        g.on = false;
        CHECK(throws<std::runtime_error>([&] { g.wc(1, 1, 1, true); }));
        Mirror one(4096, 1, 512), tiny(4096, 4, 1);
        CHECK(!one.supports() && !tiny.supports());
        Mirror small(300, 4, 512);
        CHECK(small.chunk == 300 && small.supports());
        Mirror big(65536, 4, 4096);
        CHECK(big.chunk == max_prompt_chunk);
    }
}

// ---- 3. Ring9 / staging ring simulation of one windowed application ------------------------------------------------
// Values: slot s, position p -> s * 1,000,000 + p + 1 (0 = never written).
struct WindowSim {
    int nslots;
    std::vector<std::vector<int64_t>> own;   // [slot][RING9]
    std::vector<int64_t> stage;              // [stage_ring], shared by every slot
    std::vector<int> pos, gen;
    explicit WindowSim(int slots)
        : nslots(slots), own(size_t(slots), std::vector<int64_t>(RING9, 0)), stage(stage_ring, 0),
          pos(size_t(slots), 0), gen(size_t(slots), 0) {}
    int64_t val(int s, int p) const { return int64_t(gen[size_t(s)]) * 100000000LL + int64_t(s) * 1000000 + p + 1; }
    void reset(int s) { pos[size_t(s)] = 0; ++gen[size_t(s)]; }   // reset_seq keeps history bits: reads are position-bounded
    // a prompt step (non-table): the attention_product !plan.table windowed path
    bool prompt_step(int s, int m) {
        bool ok = true;
        const int pos0 = pos[size_t(s)], end = pos0 + m;
        const int read_lo = std::max(0, pos0 - (window - 1)) & ~15;
        // launch_cache_copy spans fit both caches (need(hi - lo <= vld)) and the staging ring holds the step + window
        ok &= pos0 - read_lo <= RING9 && pos0 - read_lo <= stage_ring;
        ok &= end - read_lo <= stage_ring;
        ok &= pos0 - read_lo <= RING9;   // positions copied out of the ring are still resident there
        // the staging ring means nothing between steps (other slots' steps, earlier chunks): poison it so a read
        // outside [read_lo, end) can never pass by stale luck
        std::fill(stage.begin(), stage.end(), int64_t(-1));
        for (int p = read_lo; p < pos0; ++p) stage[size_t(stage_slot(p))] = own[size_t(s)][size_t(ring9_slot(p))];
        for (int p = pos0; p < end; ++p) stage[size_t(stage_slot(p))] = val(s, p);   // prep writes the step's K/V
        for (int p = pos0; p < end; ++p)                                            // window attention reads
            for (int k = std::max(0, p - (window - 1)); k <= p; ++k)
                ok &= stage[size_t(stage_slot(k))] == val(s, k);
        const int lo = std::max(pos0, end - RING9);
        for (int p = lo; p < end; ++p) own[size_t(s)][size_t(ring9_slot(p))] = stage[size_t(stage_slot(p))];
        pos[size_t(s)] = end;
        return ok;
    }
    // a one-row step (wide decode row, or a one-token prompt chunk: plan.table): writes and reads the ring directly
    bool row_step(int s) {
        bool ok = true;
        const int p = pos[size_t(s)];
        own[size_t(s)][size_t(ring9_slot(p))] = val(s, p);
        for (int k = std::max(0, p - (window - 1)); k <= p; ++k) ok &= own[size_t(s)][size_t(ring9_slot(k))] == val(s, k);
        pos[size_t(s)] = p + 1;
        return ok;
    }
    bool resident(int s) const {   // the ring holds the last min(pos, RING9) positions of its own slot
        bool ok = true;
        const int p = pos[size_t(s)];
        for (int k = std::max(0, p - RING9); k < p; ++k) ok &= own[size_t(s)][size_t(ring9_slot(k))] == val(s, k);
        return ok;
    }
    bool feed(int s, int M, int chunk) {
        bool ok = true;
        for (int done = 0; done < M;) {
            const int m = std::min(chunk, M - done);
            ok &= m == 1 ? row_step(s) : prompt_step(s, m);
            done += m;
        }
        return ok && resident(s);
    }
};

void ring_tests() {
    for (int p = 0; p < 5 * RING9; ++p) CHECK(ring9_slot(p) == p % RING9);
    const int Ms[] = {1, 2, 8, 9, 32, 33, 256, 512, 513, 2048};
    const int P0[] = {0, 256, 1024, 1152, 2048};
    // read_lo / spans at the Ring9 wrap points, for every legal step size
    for (int p0 = 0; p0 <= 4 * RING9 + 300; ++p0) {
        const int read_lo = std::max(0, p0 - (window - 1)) & ~15;
        CHECK(read_lo <= std::max(0, p0 - (window - 1)) && read_lo % 16 == 0);
        CHECK(p0 - read_lo <= window - 1 + 15 && p0 - read_lo < RING9);
        CHECK(p0 + max_prompt_chunk - read_lo <= stage_ring);   // never aliases within the staging ring
    }
    for (int chunk : {512, max_prompt_chunk})
        for (int M : Ms)
            for (int p0 : P0) {
                WindowSim w(3);
                // slot 1 and slot 2 hold other sequences; slot 1 reaches p0 by prompt + decode mix
                CHECK(w.feed(2, 700, chunk));
                if (p0) {
                    CHECK(w.feed(1, p0 - std::min(p0, 3), chunk));
                    for (int i = 0; i < std::min(p0, 3); ++i) CHECK(w.row_step(1));
                }
                CHECK(w.pos[1] == p0);
                CHECK(w.feed(1, M, chunk));
                CHECK(w.pos[1] == p0 + M);
                // another slot's prompt step after ours, then a wide tick over all: everyone still reads their own
                CHECK(w.feed(0, 37, chunk));
                for (int s = 0; s < 3; ++s) CHECK(w.row_step(s) && w.resident(s));
                // slot reuse: restart slot 1 at 0 across both Ring9 and staging wraps (distinct generation catches stale data)
                w.reset(1);
                CHECK(w.feed(1, std::max(M, 2 * RING9), chunk));
                CHECK(w.resident(0) && w.resident(2));
            }
}

// ---- kernel-path census per step size (documents which paths a WC chunk reaches; mirrors the header's guards) -------
void path_census() {
    constexpr int verify_max = 8;
    int table = 0, verify = 0, pe = 0, compact_prefill = 0, wide_tail = 0;
    for (int m = 1; m <= 512; ++m) {
        const bool is_table = m == 1;                 // prompt plan.table
        table += is_table;
        verify += m > 1 && m <= verify_max;           // split + verify projection parts
        pe += m > 8 && m <= 32;                       // use_dense_esimd candidate (no table requirement)
        compact_prefill += m > 8;                     // compact NVFP4 prefill MoE (physical < 20)
        wide_tail += m > 8 && is_table;               // row-table tails: decode only, never a prompt chunk
    }
    CHECK(table == 1 && verify == 7 && pe == 24 && compact_prefill == 504 && wide_tail == 0);
}

} // namespace

int main(int argc, char **argv) {
    const auto path = header_path(argc, argv);
    source_contract(read_file(path));
    chunk_loop_tests();
    ring_tests();
    path_census();
    std::printf("w25c inkling wide chunk: %d checks, %d failures (%s)\n", checks, failures, path.c_str());
    return failures ? 1 : 0;
}
