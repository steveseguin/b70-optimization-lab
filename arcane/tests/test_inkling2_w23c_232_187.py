#!/usr/bin/env python3
"""Wave-23C Track B: Inkling-2-Mini #232 (selective table save) and #187 (decode steps skip the tap ring).

Host checks (always):
  * #232 schedule replay: ink_wide_save (extracted verbatim from src/models/inkling2_wide.hpp) is compiled with g++
    (ASan/UBSan) and must give the Inkling-2-Mini masks embedding=0x7f, boundary[0]=0x7e, boundary[1]=0x38,
    boundary[3]=0x38, boundary[5]=0x78, boundary[6]=0x60 (25 of 42 groups per token) and nothing for boundary 2, 4, 7
    or the rolling rows. An independent Python walk of forward_blocks / attention_inputs / block_mix_args (both
    feedback-message branches, the bank save / restore, the lazy saves) must agree, and the forward_blocks lines the
    replay mirrors are tripwired.
  * #187: taps_written / state_tap_rows (extracted verbatim from inkling2_graph.hpp) and PrefillTapRingGuard (extracted
    from inkling2_tu.cpp) in a host model: fuzzed prompt chunks, decode steps, checks + accepts, restores and resets;
    every capture claims only ring rows that hold their own position's taps, prompt states claim the same rows with
    the skip on or off, decode steps write no ring rows; the guard clears and restores the flag (also on a throw,
    nested, null graph, B70_INK_SKIP_DECODE_TAP_RING=0). Text checks on every ring_put / taps_written call site.
  * icpx -fsyntax-only of src/models/inkling2_tu.cpp and tools/b70_engine.cpp (BMG-G31, build.sh flags) and
    tools/analyze_arcane_tu_coupling.py --check (0 violations). Explicit SKIPPED line without oneAPI.

--gpu (Card 4 only: ZE_AFFINITY_MASK=4, Neo 26.44 when staged): the spir64 JIT gate of test_inkling2_w23c_232_187.cpp
(NaN-poisoned skipped scores, memcmp 0-ULP mixes / scales / kept scores), the interleaved ABBA timing of one decode
step's six saves (unless --no-bench), a .ze_info audit of every cached JIT kernel (grf 128, SIMD 16, 0 spill /
private / scratch, no per-thread memory buffers) and TOTAL_NEW_GPU_FAULTS from the kernel journal.
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve()
SOURCE = HERE.with_suffix(".cpp")
ARCANE = HERE.parents[1]
REPO = ARCANE.parent
WIDE = ARCANE / "src/models/inkling2_wide.hpp"
GRAPH = ARCANE / "src/models/inkling2_graph.hpp"
TU = ARCANE / "src/models/inkling2_tu.cpp"
FACTORIES = ARCANE / "src/models/model_factories.hpp"
DMIX = ARCANE / "include/kernels/norm_hc/xe2_depth_mix.hpp"
DF2 = ARCANE / "src/models/inkling2_dflash2.hpp"
SETVARS = Path("/opt/intel/oneapi/setvars.sh")
NEO = Path("/mnt/fast-ai/neo-26.44/root/usr")
ONEAPI = ["bash", "-c", 'source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; exec "$@"', "w23c"]
# the GPU process: oneAPI's runtime, with the staged Neo 26.44 libraries first when W23C_NEO_LIB is set
RUNTIME = ["bash", "-c", 'source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; '
           'if [ -n "${W23C_NEO_LIB:-}" ]; then export LD_LIBRARY_PATH="$W23C_NEO_LIB:$LD_LIBRARY_PATH"; fi; '
           'exec "$@"', "w23c"]
HOST = ["g++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
        "-fno-sanitize-recover=all"]
SYCL_FLAGS = ["-fsycl", "-O2", "-std=c++20", "-Wall", "-Wextra", "-fp-model=precise", "-ffp-contract=off",
              "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt", "-Wno-overriding-option"]
INCLUDES = [f"-I{ARCANE / 'include'}", f"-I{ARCANE / 'include/runtime'}", f"-I{ARCANE / 'include/loaders'}"] + [
    f"-I{ARCANE / 'include/kernels' / s}" for s in ("dpas", "moe", "attention", "ssm", "norm_hc", "quant", "sampling")]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|coredump", re.I)
CARD4_BDF = "0000:a3:00.0"
GPU = "--gpu" in sys.argv
BENCH = GPU and "--no-bench" not in sys.argv
for flag in ("--gpu", "--no-bench"):
    while flag in sys.argv:
        sys.argv.remove(flag)

EXPECTED_MASKS = {0: 0x7F, 1: 0x7E, 2: 0x38, 4: 0x38, 6: 0x78, 7: 0x60}   # ids: 0 embedding, 1 + k boundary k
SOURCE_NAMES = {0: "embedding", **{1 + k: f"bs.boundary[{k}]" for k in range(8)}, 9: "bs.rolling[0]",
                10: "bs.rolling[1]"}


def find(pattern, text, flags=0):
    """re.search that fails the test instead of returning None."""
    m = re.search(pattern, text, flags)
    if m is None:
        raise AssertionError(f"no match for {pattern!r}")
    return m


def brace_block(text, start):
    """text[start:] from `start` through the brace that closes its first `{`."""
    i = text.index(start)
    depth = 0
    for k in range(text.index("{", i), len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[i:k + 1]
    raise AssertionError(f"unbalanced block {start!r}")


def run(args, cwd, env=None, timeout=600):
    r = subprocess.run([str(a) for a in args], cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=timeout)
    print(r.stdout, end="", flush=True)
    if r.returncode:
        raise AssertionError(f"{args[0]} exited {r.returncode}")
    return r.stdout


def python_schedule(batch_messages):
    """Independent walk of Inkling2WideGraph::forward_blocks: (source -> query rows read, saved order, tinv reads)."""
    index, rows = {}, 0
    for p in range(24):                       # init_mix_tables: visit p's attention query (p > 0), its FFN query
        if p > 0:
            index[("attn", p)] = rows
            rows += 3 if p % 6 == 5 else 1
        index[("ffn", p)] = rows
        rows += 1
    index[("final",)] = rows
    rows += 1
    reads, saved_order, inv_reads = {}, [], []

    def block_mix_args(saved, key, queries):  # a table mix when saved is non-empty and the query has table rows
        if saved and key in index:
            q0 = index[key]
            for s in saved:
                if s not in saved_order:      # the lazy save at the first table read
                    saved_order.append(s)
                reads.setdefault(s, set()).update(range(q0, q0 + queries))

    saved, prelude, bank = [], [], []
    cur, prelude_cur = "embedding", None
    for il in range(48):
        p = il if il < 6 else (6 + (il - 6) % 12 if il < 42 else il - 24)
        feedback = 18 <= il < 42
        if il == 6:
            prelude, prelude_cur = list(saved), cur
        if il in (18, 30):
            bank = saved[len(prelude) + 1:]
            saved, cur = list(prelude), prelude_cur
            if batch_messages:                # prepare_decode_messages: bank[0]'s saved scale only
                assert len(bank) == 1 and bank[0] in saved_order
                inv_reads.append(bank[0])
        messages = None
        if feedback and batch_messages:
            messages = "decode"
        elif feedback:                        # the loop mixes: loop_res_query rows have no table rows
            block_mix_args(bank, ("loop", p), 2)
            block_mix_args(bank, ("loop_kv", p), 2)
            messages = "loop"
        queries = 3 if il % 6 == 5 else 1     # attention_inputs
        query = ("attn", p) if p > 0 else None
        if query and not messages:
            block_mix_args(saved, query, queries)
        elif messages:
            block_mix_args(saved, query, queries)
        if p % 6 == 0:
            saved.append(cur)
        block_mix_args(saved, ("ffn", p), 1)
        cur = f"bs.boundary[{il // 6}]" if il % 6 == 5 else f"bs.rolling[{il % 2}]"
    block_mix_args(saved, ("final",), 1)
    masks = {s: sum(1 << g for g in {q // 8 for q in qs}) for s, qs in reads.items()}
    return masks, saved_order, inv_reads, rows


class Wave23CTrackB(unittest.TestCase):
    def setUp(self):
        base = os.environ.get("TMPDIR")
        tmp = tempfile.TemporaryDirectory(prefix="w23c-232-187-", dir=base if base and Path(base).is_dir() else None)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    # ---- #232 ------------------------------------------------------------------------------------------------------
    def test_232_schedule_replay(self):
        wide = WIDE.read_text()
        start = wide.index("namespace ink_wide_save {")
        end = wide.index("} // namespace ink_wide_save") + len("} // namespace ink_wide_save")
        harness = self.root / "replay.cpp"
        harness.write_text("#include <array>\n#include <cstdint>\n#include <cstdio>\nnamespace b70 {\n" +
                           wide[start:end] + "\n}\n" + r"""
int main() {
    namespace ws = b70::ink_wide_save;
    constexpr ws::Reads c = ws::replay();      // compile time: any UB is a compile error
    static_assert(c.ok);
    const ws::Reads r = ws::replay();          // and at run time under the sanitizers
    if (r.groups != c.groups || r.nqa != c.nqa || r.mixes != c.mixes) { std::printf("RUNTIME_MISMATCH\n"); return 1; }
    std::printf("NQA %d MIXES %d OK %d STATES %d\n", r.nqa, r.mixes, int(r.ok), ws::states);
    for (int i = 0; i < ws::states; ++i) std::printf("GROUPS %d 0x%x\n", i, unsigned(r.groups[size_t(i)]));
    int rows = 0;
    ws::for_each_query([&](int, int, int n) { rows += n; });
    std::printf("ROWS %d\n", rows);
    return 0;
}
""")
        exe = self.root / "replay"
        run([*HOST, harness, "-o", exe], self.root)
        out = run([exe], self.root)
        nqa = int(find(r"^NQA (\d+)", out, re.M).group(1))
        self.assertEqual(nqa, 56)
        self.assertIn("ROWS 56", out)
        groups = {int(i): int(v, 16) for i, v in re.findall(r"^GROUPS (\d+) (0x[0-9a-f]+)$", out, re.M)}
        self.assertEqual(len(groups), 11)
        for sid, mask in groups.items():
            self.assertEqual(mask, EXPECTED_MASKS.get(sid, 0), SOURCE_NAMES[sid])
        ngq = (nqa + 7) // 8
        active = sum(bin(m).count("1") for m in groups.values())
        full = ngq * len(EXPECTED_MASKS)
        self.assertEqual((active, full), (25, 42))
        b6 = groups[7]
        print("REPLAY_232 masks " + " ".join(f"{SOURCE_NAMES[s]}=0x{groups[s]:02x}" for s in sorted(EXPECTED_MASKS)) +
              f" active={active}/{full} skipped={full - active}/{full}={100 * (full - active) / full:.1f}% "
              f"boundary6_skipped={ngq - bin(b6).count('1')}/{ngq}={100 * (ngq - bin(b6).count('1')) / ngq:.1f}%",
              flush=True)
        # the independent walk, both feedback-message branches
        cxx = {SOURCE_NAMES[s]: m for s, m in groups.items() if m}
        for batch_messages in (True, False):
            masks, order, inv_reads, rows = python_schedule(batch_messages)
            self.assertEqual(rows, 56)
            self.assertEqual(masks, cxx, f"batch_messages={batch_messages}")
            self.assertEqual(order, ["embedding", "bs.boundary[0]", "bs.boundary[1]", "bs.boundary[3]",
                                     "bs.boundary[5]", "bs.boundary[6]"])
            self.assertLessEqual(len(order), 9)   # saved_boundaries capacity
            if batch_messages:   # the feedback messages read the bank's saved scale, always written (qg_idx == 0)
                self.assertEqual(inv_reads, ["bs.boundary[1]", "bs.boundary[3]"])
            # the feedback save / restore: boundary[0] is the current state (live) for query 13 in all three passes
            self.assertFalse(masks["bs.boundary[0]"] & 1)
        print("PYTHON_WALK_232 batch_messages=1,0 agree with ink_wide_save::replay()", flush=True)

    def test_232_source_tripwires(self):
        wide = WIDE.read_text()
        fwd = brace_block(wide, "float *forward_blocks(float *embedding_rows, const Plan &plan) {")
        for line in ("const int p = il < 6 ? il : il < 42 ? 6 + (il - 6) % 12 : il - 24;",
                     "const bool feedback = il >= 18 && il < 42;",
                     "if (il == 6) { prelude = saved; prelude_cur = cur; }",
                     "if (il == 18 || il == 30) {",
                     "bank_last = cur; saved = prelude; cur = prelude_cur;",
                     "block_mix(bank, bank_last, loop_query + row, 2, m, bs.loop_messages);",
                     "attention_inputs(saved, w, cur, il % 6 == 5, messages, m, inputs);",
                     "const bool boundary = p % 6 == 0;",
                     "if (boundary) saved.push_back(cur);",
                     "auto mix = block_mix_args(saved, ffn_input, w.ffn_query, 1, m);",
                     "float *next = il % 6 == 5 ? bs.boundary[size_t(il / 6)] : bs.rolling[il % 2];",
                     "auto mix = block_mix_args(saved, cur, final_query, 1, m);"):
            self.assertIn(line, fwd, "forward_blocks changed: update ink_wide_save::replay()")
        self.assertEqual(fwd.count("block_mix_args("), 2)
        self.assertEqual(fwd.count("block_mix("), 2)
        att = brace_block(wide, "void attention_inputs(")
        self.assertIn("if (w.query && !feedback) {", att)
        self.assertIn("auto mix = block_mix_args(saved, cur, w.query, queries, m);", att)
        self.assertIn("block_mix(saved, cur, w.query, queries, m, bs.mixed);", att)
        self.assertIn("const int queries = full ? 3 : 1;", att)
        bma = brace_block(wide, "depth_mix::MixArgs block_mix_args(")
        self.assertIn("ink_wide_save::query_groups(mix.qi0, queries)", bma)
        self.assertIn("if ((kept & reads) != reads)", bma)
        self.assertIn("throw std::logic_error(", bma)
        self.assertIn("save.save_qg_mask = kept;", bma)
        self.assertIn('env_flag("B70_INK_WIDE_SELECTIVE_SAVE", true)', wide)
        self.assertIn("ink_wide_save::for_each_query(", brace_block(wide, "void init_mix_tables() {"))
        self.assertIn("feedback_mix.launch(dc.q, bank[0], last, loop_query, loop_kv_query, inv_a,",
                      brace_block(wide, "void prepare_decode_messages("))
        # the kernel: the row's first kept group writes the scale; no group index array in the kernel
        dmix = DMIX.read_text()
        self.assertIn("if (l == 0 && qg_idx == 0) a.tinv[row] = cis;", dmix)
        self.assertIn("const int qg = static_cast<int>((qg_packed >> (4 * qg_idx)) & 0xFu);", dmix)
        self.assertNotIn("if (l == 0 && qg == 0)", dmix)
        self.assertIn("uint32_t save_qg_mask = 0;", dmix)
        # Inkling2Graph keeps saving every group
        self.assertNotIn("save_qg_mask", GRAPH.read_text())
        print("TRIPWIRES_232 ok", flush=True)

    # ---- #187 ------------------------------------------------------------------------------------------------------
    def test_187_tap_ring_model(self):
        graph = GRAPH.read_text()
        taps_written = brace_block(graph, "void taps_written(int p0, int p1) {")
        state_tap_rows = brace_block(graph, "int state_tap_rows() const {")
        setter = find(r"void set_keep_tap_ring\(bool v\) noexcept \{[^}]*\}", graph).group(0)
        getter = find(r"bool keeps_tap_ring\(\) const noexcept \{[^}]*\}", graph).group(0)
        win = int(find(r"\bWIN = (\d+)", DF2.read_text()).group(1))
        tu = TU.read_text()
        guard = brace_block(tu, "class PrefillTapRingGuard {") + ";"
        harness = self.root / "taps.cpp"
        harness.write_text(r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>
namespace ink_df2 { inline constexpr int WIN = """ + str(win) + r"""; }
inline bool env_flag(const char* name, bool default_val = false) {   // platform.hpp
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    return std::atoi(v) != 0;
}
struct Rank { float* tap_ring = nullptr; };
// The members the extracted Inkling2Graph code reads; step / accept / restore mirror the graph's tap bookkeeping
// (their gating lines are text-checked by the driver).
struct Inkling2Graph {
    const void* df2 = this;
    Rank rank;
    std::vector<Rank*> ranks{&rank};
    float ring_storage = 0.0f;
    int position = 0;
    int tap_lo = 0, tap_hi = 0;
    bool keep_tap_ring_ = true;
    std::vector<int64_t> ring = std::vector<int64_t>(size_t(ink_df2::WIN), -1);   // position whose taps a slot holds
    long ring_rows = 0;
    Inkling2Graph() { rank.tap_ring = &ring_storage; }
""" + "    " + taps_written + "\n    " + state_tap_rows + "\n    " + setter + "\n    " + getter + r"""
    void ring_put(int pos0, int n) {   // slot_runs(pos0, pos0 + n, WIN - 1): slot = position & (WIN - 1)
        for (int p = pos0; p < pos0 + n; ++p) { ring[size_t(p & (ink_df2::WIN - 1))] = p; ++ring_rows; }
    }
    void step(int m, int future_tokens) {   // step(..., is_check = false)
        int ring_from = m;
        const bool keep_ring = keep_tap_ring_;
        const int64_t end_est = int64_t(position) + m + future_tokens;
        const int skip = int(std::clamp(end_est - ink_df2::WIN, int64_t(position), int64_t(position) + m) - position);
        ring_from = std::min(m, std::max(skip, m - ink_df2::WIN));
        if (keep_ring) {   // the inject callback
            const int from = std::max(skip, m - ink_df2::WIN);
            ring_put(position + from, m - from);
        }
        if (keep_ring) taps_written(position + ring_from, position + m);
        position += m;
    }
    void check_accept(int m, int k) {   // check(m) then accept(k)
        position += m;
        const int pos0 = position - m;
        if (keep_tap_ring_) ring_put(pos0, k);
        if (keep_tap_ring_) taps_written(pos0, pos0 + k);
        position = pos0 + k;
    }
    void restore(int n, bool with_taps) {   // restore_state: a ring is kept, so the file's taps go into it
        position = n;
        tap_lo = tap_hi = n;
        const int tc = with_taps ? std::min(n, ink_df2::WIN - 1) : 0;
        if (tc) { for (int p = n - tc; p < n; ++p) ring[size_t(p & (ink_df2::WIN - 1))] = p; tap_lo = n - tc; }
    }
    void reset() { position = 0; tap_lo = tap_hi = 0; }   // the ring keeps the previous request's rows
    // a state taken now: the rows it claims must hold their own positions' taps
    int capture(long& unsound) const {
        const int tc = state_tap_rows();
        for (int p = position - tc; p < position; ++p)
            if (ring[size_t(p & (ink_df2::WIN - 1))] != p) ++unsound;
        return tc;
    }
};
""" + guard + r"""
int main() {
    const bool skip = env_flag("B70_INK_SKIP_DECODE_TAP_RING", true);
    long unsound = 0, captures = 0, claimed = 0, decode_ring_rows = 0, prompt_diff = 0;
    // 1. a prompt under PrefillTapRingGuard, then decode without it: the prompt state claims every row, a state
    //    after decode claims none (skip) or every row (no skip), never a row the ring lacks
    {
        Inkling2Graph g;
        if (skip) g.set_keep_tap_ring(false);
        {
            PrefillTapRingGuard ring(&g);
            for (int done = 0; done < 3000;) { const int m = std::min(512, 3000 - done); g.step(m, 3000 - done - m); done += m; }
        }
        const int prompt_rows = g.capture(unsound);
        const long before = g.ring_rows;
        for (int i = 0; i < 40; ++i) g.step(1, 0);
        for (int i = 0; i < 10; ++i) g.check_accept(8, 1 + i % 8);
        decode_ring_rows = g.ring_rows - before;
        const int after = g.capture(unsound);
        std::printf("PROMPT_STATE rows=%d (min(3000, WIN-1)=%d) after_decode_rows=%d decode_ring_rows=%ld keep=%d\n",
                    prompt_rows, std::min(3000, ink_df2::WIN - 1), after, decode_ring_rows, int(g.keeps_tap_ring()));
        if (prompt_rows != std::min(3000, ink_df2::WIN - 1) || g.keeps_tap_ring() != !skip) return 1;
        if (skip ? (after != 0 || decode_ring_rows != 0) : (after != std::min(g.position, ink_df2::WIN - 1))) return 1;
    }
    // 2. fuzz: prompt chunks (under PrefillTapRingGuard), decode steps and check + accept (ungarded), restores, resets
    std::mt19937 rng(187);
    for (int trial = 0; trial < 400; ++trial) {
        Inkling2Graph g, ref;   // ref: the same requests with every step keeping the ring (the incumbent)
        if (skip) g.set_keep_tap_ring(false);
        bool decoded = false;   // a decode step since the last reset / restore (the engine captures prompt states only)
        long prompt_states = 0;
        for (int op = 0; op < 300; ++op) {
            const int kind = int(rng() % 10);
            if (kind == 0) { g.reset(); ref.reset(); decoded = false; }
            else if (kind == 1) {
                const int n = int(rng() % 5000);
                const bool t = rng() % 2;
                g.restore(n, t); ref.restore(n, t); decoded = false;
            } else if (kind <= 4) {   // a prompt chunk (ring kept in both)
                const int m = 1 + int(rng() % 600), fut = int(rng() % 3000);
                { PrefillTapRingGuard ring(&g); g.step(m, fut); } ref.step(m, fut);
                long u = 0;
                if (!decoded) {   // a prompt state (fresh or restored prompt, no decode yet): the same claims
                    ++prompt_states;
                    if (g.capture(u) != ref.capture(u)) ++prompt_diff;
                }
                unsound += u;
            } else if (kind <= 7) { g.step(1, 0); ref.step(1, 0); decoded = true; }
            else { const int m = 2 + int(rng() % 7), k = 1 + int(rng() % m);
                   g.check_accept(m, k); ref.check_accept(m, k); decoded = true; }
            if (g.keeps_tap_ring() != !skip) return 1;
            const int tc = g.capture(unsound);
            ++captures;
            claimed += tc;
            ref.capture(unsound);
        }
        if (prompt_states == 0) return 1;
    }
    // 3. the guard: enables for its scope, restores the previous value (also on a throw), nests, ignores null
    long guard_bad = 0;
    {
        Inkling2Graph g;
        g.set_keep_tap_ring(false);
        { PrefillTapRingGuard ring(&g); guard_bad += !g.keeps_tap_ring(); }
        guard_bad += g.keeps_tap_ring();
        try { PrefillTapRingGuard ring(&g); throw std::runtime_error("step"); } catch (const std::runtime_error&) {}
        guard_bad += g.keeps_tap_ring();
        g.set_keep_tap_ring(true);
        { PrefillTapRingGuard ring(&g); guard_bad += !g.keeps_tap_ring(); }
        guard_bad += !g.keeps_tap_ring();   // a kept flag stays kept
        g.set_keep_tap_ring(false);
        { PrefillTapRingGuard outer(&g); { PrefillTapRingGuard inner(&g); } guard_bad += !g.keeps_tap_ring(); }
        guard_bad += g.keeps_tap_ring();
        { PrefillTapRingGuard none(nullptr); }
    }
    std::printf("TAPS187 skip=%d captures=%ld claimed_rows=%ld unsound=%ld prompt_state_diff=%ld guard_bad=%ld\n",
                int(skip), captures, claimed, unsound, prompt_diff, guard_bad);
    return unsound || prompt_diff || guard_bad ? 1 : 0;
}
""")
        exe = self.root / "taps"
        run([*HOST, harness, "-o", exe], self.root)
        for value, skip in ((None, 1), ("1", 1), ("0", 0)):
            env = dict(os.environ)
            env.pop("B70_INK_SKIP_DECODE_TAP_RING", None)
            if value is not None:
                env["B70_INK_SKIP_DECODE_TAP_RING"] = value
            out = run([exe], self.root, env=env)
            m = find(r"^TAPS187 skip=(\d) captures=(\d+) claimed_rows=(\d+) unsound=(\d+) "
                          r"prompt_state_diff=(\d+) guard_bad=(\d+)$", out, re.M)
            self.assertIsNotNone(m)
            self.assertEqual(int(m.group(1)), skip)
            self.assertGreater(int(m.group(3)), 0)
            self.assertEqual(m.group(4, 5, 6), ("0", "0", "0"))
        print("MODEL_187 ok (B70_INK_SKIP_DECODE_TAP_RING unset / 1 / 0)", flush=True)

    def test_187_call_sites(self):
        graph = GRAPH.read_text()
        self.assertIn("bool keep_tap_ring_ = true;", graph)
        self.assertIn("void set_keep_tap_ring(bool v) noexcept { keep_tap_ring_ = v; }", graph)
        # every ring_put / taps_written call (not the definitions) is gated; the drafter's inject is not
        calls = [m.start() for m in re.finditer(r"(?<!void )\bring_put\(", graph)]
        self.assertEqual(len(calls), 2)
        accept = brace_block(graph, "void accept(int k) {")
        self.assertIn("df2->inject(r0().taps, pos0, k);\n            if (keep_tap_ring_) ring_put(pos0, k, r0().taps);",
                      accept)
        self.assertIn("if (keep_tap_ring_) taps_written(pos0, pos0 + k);", accept)
        step = brace_block(graph, "void step(const int32_t* tokens, int m, int rows, bool is_check,")
        self.assertIn("const bool keep_ring = keep_tap_ring_;", step)
        self.assertRegex(step, r"df2->inject\(r0\(\)\.taps, position, m, skip\);\s*if \(!keep_ring\) return;\s*"
                               r"const int from = std::max\(skip, m - ink_df2::WIN\);\s*ring_put\(")
        self.assertIn("if (df2 && !is_check && keep_ring) taps_written(position + ring_from, position + m);", step)
        writes = [m.start() for m in re.finditer(r"(?<!void )\btaps_written\(", graph)]
        self.assertEqual(len(writes), 2)
        # the engine: constructor disables the tap ring for decode; prefill and feed re-enable it under the guard
        tu = TU.read_text()
        self.assertIn('if (env_flag("B70_INK_SKIP_DECODE_TAP_RING", true)) g->set_keep_tap_ring(false);', tu)
        for sig in ("int32_t NativeInklingEngine::prefill(", "int32_t NativeInklingEngine::feed("):
            self.assertIn("const PrefillTapRingGuard ring(", brace_block(tu, sig), sig)
        self.assertEqual(tu.count("PrefillTapRingGuard ring("), 2)
        fac = FACTORIES.read_text()
        self.assertIn("    int32_t decode_step(int32_t tok) { return forward_chunk(&tok, 1, true); }\n", fac)
        self.assertIn("    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,", fac)
        print("CALLSITES_187 ok", flush=True)

    # ---- the TU ----------------------------------------------------------------------------------------------------
    def test_tu_syntax_and_coupling(self):
        out = run([sys.executable, "-B", REPO / "tools/analyze_arcane_tu_coupling.py", "--check"], REPO)
        self.assertRegex(out, r"Boundary violations \(0\)")
        print("COUPLING violations=0", flush=True)
        if not SETVARS.is_file():
            print("SKIPPED icpx -fsyntax-only (no /opt/intel/oneapi/setvars.sh)", flush=True)
            self.skipTest("no oneAPI")
        env = dict(os.environ, TMPDIR=str(self.root))
        for src in ("src/models/inkling2_tu.cpp", "tools/b70_engine.cpp"):
            run([*ONEAPI, "icpx", *SYCL_FLAGS, "-fsycl-targets=intel_gpu_bmg_g31", *INCLUDES, "-fsyntax-only",
                 ARCANE / src], ARCANE, env=env, timeout=900)
            print(f"SYNTAX_OK {src} (intel_gpu_bmg_g31)", flush=True)

    # ---- Card 4 ----------------------------------------------------------------------------------------------------
    @unittest.skipUnless(GPU, "SKIPPED Card 4 JIT gate (use --gpu)")
    def test_gpu_card4(self):
        cursor = kernel_journal_cursor()
        cache = self.root / "cache"
        env = dict(os.environ, TMPDIR=str(self.root), ZE_AFFINITY_MASK="4", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                   ONEAPI_DEVICE_SELECTOR="level_zero:0", SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                   SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0", ZES_ENABLE_SYSMAN="1")
        if (NEO / "lib/x86_64-linux-gnu/libze_intel_gpu.so.1").is_file():
            env["W23C_NEO_LIB"] = f"{NEO}/lib/x86_64-linux-gnu:{NEO}/local/lib"
            env["ZE_ENABLE_ALT_DRIVERS"] = f"{NEO}/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"
            print(f"NEO 26.44 {NEO}", flush=True)
        else:
            print("NEO system driver (no /mnt/fast-ai/neo-26.44)", flush=True)
        exe = self.root / "jit"
        run([*ONEAPI, "icpx", *SYCL_FLAGS, "-Werror", "-fsycl-targets=spir64", "-fsycl-device-code-split=per_kernel",
             *INCLUDES, SOURCE, "-o", exe], self.root, env=env, timeout=900)
        out = run([*RUNTIME, "timeout", "1500", exe, *(["bench"] if BENCH else [])], self.root, env=env, timeout=1600)
        dev = find(r"^DEVICE name=(.*) bdf=(\S*) ZE_AFFINITY_MASK=(\S*)$", out, re.M)
        self.assertIsNotNone(dev)
        self.assertEqual(dev.group(2), CARD4_BDF)
        self.assertEqual(dev.group(3), "4")
        gates = re.findall(r"^GATE n=(\d+) nqa=(\d+) cases=(\d+) exact=(\d+) .* mismatches=(\d+) nonfinite=(\d+) "
                           r"pass=(\d)$", out, re.M)
        self.assertEqual({(g[0], g[1]) for g in gates},
                         {("2304", "56"), ("2560", "56"), ("3072", "56"), ("4096", "56"), ("2304", "53"), ("2304", "128")})
        for n, nqa, cases, exact, mism, nonf, ok in gates:
            self.assertEqual((cases, mism, nonf, ok), (exact, "0", "0", "1"), f"n={n} nqa={nqa}")
        self.assertIn("REFUSE ok=2/2", out)
        self.assertIn("GPU PASS w23c 232", out)
        if BENCH:
            rows = re.findall(r"^ABBA m=(\d+) .*dev_speedup=([\d.]+)x", out, re.M)
            self.assertEqual([r[0] for r in rows], ["1", "2", "4", "8", "16", "32"])
        audit = zeinfo_audit(cache, "MixLiveK")
        self.assertGreaterEqual(len(audit), 40)
        bad = [a for a in audit if not a[1]]
        for name, ok, desc in audit:
            print(f"  ZEINFO {'ok ' if ok else 'BAD'} {name} {desc}", flush=True)
        print(f"ZEINFO_AUDIT kernels={len(audit)} bad={len(bad)} (grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0)",
              flush=True)
        self.assertEqual(bad, [])
        faults = [line for line in kernel_journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
        for line in faults:
            print("FAULT:", line, flush=True)
        print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(len(faults), 0)


def kernel_journal(*args):
    r = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args], text=True,
                       capture_output=True, timeout=60)
    if r.returncode or r.stderr.strip():
        raise AssertionError(f"could not read the kernel journal: {r.stderr.strip() or r.returncode}")
    return r.stdout


def kernel_journal_cursor():
    cursors = re.findall(r"^-- cursor: (\S+)$", kernel_journal("-n", "1", "--show-cursor"), re.M)
    if len(cursors) != 1:
        raise AssertionError("expected one kernel journal cursor")
    return cursors[0]


def zebin_sections(raw):
    """Every .ze_info section (YAML text) of the zebin ELFs inside raw."""
    out, pos = [], 0
    while (i := raw.find(b"\x7fELF\x02\x01\x01", pos)) >= 0:
        pos = i + 4
        if i + 64 > len(raw) or int.from_bytes(raw[i + 18:i + 20], "little") != 205:   # e_machine Intel GT
            continue
        shoff = int.from_bytes(raw[i + 40:i + 48], "little")
        shentsize = int.from_bytes(raw[i + 58:i + 60], "little")
        shnum = int.from_bytes(raw[i + 60:i + 62], "little")
        shstrndx = int.from_bytes(raw[i + 62:i + 64], "little")
        if shentsize != 64 or not shnum or shstrndx >= shnum or i + shoff + shnum * 64 > len(raw):
            continue
        sh = lambda k, a, b: int.from_bytes(raw[i + shoff + k * 64 + a:i + shoff + k * 64 + b], "little")
        stro, strs = sh(shstrndx, 24, 32), sh(shstrndx, 32, 40)
        names = raw[i + stro:i + stro + strs]
        for k in range(shnum):
            nm = sh(k, 0, 4)
            if names[nm:names.find(b"\0", nm)] == b".ze_info":
                out.append(raw[i + sh(k, 24, 32):i + sh(k, 24, 32) + sh(k, 32, 40)].decode("utf-8", "replace"))
    return out


def zeinfo_audit(cache, pattern):
    """(kernel, ok, description) for every cached JIT kernel whose name contains pattern."""
    seen = {}
    for path in sorted(Path(cache).rglob("*.bin")):
        for text in zebin_sections(path.read_bytes()):
            blocks = re.split(r"^  - name:\s*", text, flags=re.M)[1:]
            for block in blocks:
                block = block.split("\0", 1)[0]
                if "execution_env:" not in block:
                    continue
                name = block.split("\n", 1)[0].strip()
                if pattern not in name:
                    continue
                kv = dict(re.findall(r"^\s+(\w+):\s*(\S+)\s*$", block, re.M))
                grf, simd = kv.get("grf_count"), kv.get("simd_size")
                spills = {k: v for k, v in kv.items()
                          if re.search(r"spill|private|scratch", k) and v.isdigit() and int(v)}
                ptmb = "per_thread_memory_buffers" in block
                ok = grf == "128" and simd == "16" and not spills and not ptmb
                seen[name] = (name, ok, f"grf={grf} simd={simd} spill/private/scratch={spills or 0} ptmb={int(ptmb)}")
    return sorted(seen.values())


if __name__ == "__main__":
    unittest.main(verbosity=2)
