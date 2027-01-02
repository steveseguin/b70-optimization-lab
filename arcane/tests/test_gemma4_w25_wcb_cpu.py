#!/usr/bin/env python3
"""Source-level CPU checks for Gemma 4 wide-slot prefill batching (WCB) and ring wide-chunk support.

Pure Python unittest: no GPU, no build. Formatting-tolerant checks (brace-matched scopes and regexes)
because the C++ headers and server are edited concurrently.
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "arcane/src/models"
MODEL_GRAPH = MODELS / "model_graph.hpp"
RING_HDR = MODELS / "gemma4_swa_kv_ring.hpp"
GEMMA4 = MODELS / "gemma4_graph.hpp"
ENGINE = ROOT / "arcane/tools/b70_engine.cpp"


def strip_comments(text):
    """Remove // and /* */ comments while keeping string/char literals and line structure."""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '"' or ch == "'":
            quote = ch
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == quote:
                    j += 1
                    break
                j += 1
            out.append(text[i:j])
            i = j
        elif ch == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i + 2)
            if j < 0:
                j = n
            out.append(" " * (j - i))
            i = j
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            seg = text[i:j]
            out.append("".join("\n" if c == "\n" else " " for c in seg))
            i = j
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def match_pair(text, open_idx, op="(", cl=")"):
    assert text[open_idx] == op, (open_idx, text[open_idx])
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"' or ch == "'":
            quote = ch
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == quote:
                    break
                i += 1
        elif ch == op:
            depth += 1
        elif ch == cl:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise AssertionError(f"unmatched {op} at {open_idx}")


def split_args(argstr):
    args, cur, depth = [], [], 0
    i = 0
    while i < len(argstr):
        ch = argstr[i]
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        if ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def function_bodies(text, name):
    """Bodies of every function definition whose name is `name` (returns list of (signature, body))."""
    out = []
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", text):
        open_p = text.index("(", m.start())
        close_p = match_pair(text, open_p)
        # Skip trailing qualifiers (const, noexcept, override, final) up to the body `{`; calls end in `;`.
        k = close_p + 1
        limit = min(len(text), close_p + 400)
        while k < limit and text[k] not in "{;":
            k += 1
        if k < limit and text[k] == "{":
            sig_start = text.rfind("\n", 0, m.start()) + 1
            sig = text[sig_start:k]
            close_b = match_pair(text, k, "{", "}")
            out.append((sig, text[k + 1:close_b]))
    return out


def cmd_branch(text, required, forbidden=()):
    """Find the `if (...)` / `else if (...)` branch dispatching on `cmd == "<name>"`."""
    for m in re.finditer(r"(?:else\s+)?if\s*\(", text):
        open_p = text.index("(", m.start())
        close_p = match_pair(text, open_p)
        cond = text[open_p + 1:close_p]
        found_cmds = set(re.findall(r'\bcmd\s*==\s*"(\w+)"', cond))
        if found_cmds == set(required) and not (found_cmds & set(forbidden)):
            k = close_p + 1
            while k < len(text) and text[k].isspace():
                k += 1
            if k < len(text) and text[k] == "{":
                close_b = match_pair(text, k, "{", "}")
                return cond, text[k + 1:close_b]
    return None


def catch_bodies(block):
    out = []
    for m in re.finditer(r"\bcatch\s*\(", block):
        open_p = block.index("(", m.start())
        close_p = match_pair(block, open_p)
        cond = block[open_p + 1:close_p]
        k = close_p + 1
        while k < len(block) and block[k].isspace():
            k += 1
        if k < len(block) and block[k] == "{":
            close_b = match_pair(block, k, "{", "}")
            out.append((cond, block[k + 1:close_b]))
    return out


class Gemma4W25WcbCpuTest(unittest.TestCase):
    def test_model_graph_abi_tail(self):
        text = strip_comments(MODEL_GRAPH.read_text(encoding="utf-8"))
        cm = re.search(r"\bclass\s+ModelGraphBase\b[^{]*\{", text)
        self.assertIsNotNone(cm, "ModelGraphBase class not found")
        open_b = text.index("{", cm.start())
        cls_body = text[open_b + 1:match_pair(text, open_b, "{", "}")]

        labels = list(re.finditer(r"\b(public|protected|private)\s*:", cls_body))
        self.assertTrue(labels, "no access labels in ModelGraphBase")
        prot = next((l for l in labels if l.group(1) == "protected"), None)
        self.assertIsNotNone(prot, "ModelGraphBase must have protected: section")
        before_prot = [l for l in labels if l.end() <= prot.start() and l.group(1) == "public"]
        self.assertTrue(before_prot, "no public: block before protected:")
        pub_segment = cls_body[before_prot[-1].end():prot.start()]

        # New struct/type and virtuals must be appended at the end of the public block, after legacy virtuals.
        self.assertRegex(text, r"\bstruct\s+SlotPrefillItem\b")
        self.assertRegex(pub_segment, r"\bSlotPrefillItem\b")
        m_sup = re.search(r"virtual\s+bool\s+supports_prefill_slots_batch\s*\(", pub_segment)
        m_pf = re.search(r"virtual\s+[^;{}]*\bprefill_slots_batch\s*\([^;{}]*\)", pub_segment)
        self.assertIsNotNone(m_sup, "virtual supports_prefill_slots_batch missing in tail public block")
        self.assertIsNotNone(m_pf, "virtual prefill_slots_batch missing in tail public block")

        legacy_virtuals = [
            "forward_wide_batch_mtp", "supports_wide_mtp", "prefill_slot_chunk",
            "supports_slot_prefill", "forward_wide_batch_masked",
        ]
        positions = [pub_segment.find(name) for name in legacy_virtuals]
        positions = [p for p in positions if p >= 0]
        self.assertTrue(positions, "legacy virtual anchor not found in public block")
        self.assertGreater(m_sup.start(), max(positions),
                           "supports_prefill_slots_batch must follow existing virtuals (ABI safety)")
        self.assertGreater(m_pf.start(), max(positions),
                           "prefill_slots_batch must follow existing virtuals (ABI safety)")
        # Nothing from the legacy tail virtual list may sit after the new methods.
        after_new = pub_segment[m_pf.end():]
        for name in legacy_virtuals:
            self.assertNotIn(name, after_new, f"{name} declared after new tail virtuals (vtable reorder)")

    def test_ring_wide_kmax_chunk_and_no_getenv(self):
        text = strip_comments(RING_HDR.read_text(encoding="utf-8"))
        self.assertNotIn("getenv", text, "ring header must not read environment directly")

        km = re.search(r"\bkMaxChunk\s*=\s*(\d+)\b", text)
        self.assertIsNotNone(km, "native::kMaxChunk constant not found")
        self.assertEqual(int(km.group(1)), 256)

        for fn in ("launch_kv_write_wide_ring_f16", "launch_kv_write_wide_ring_q8"):
            bodies = [b for _, b in function_bodies(text, fn)]
            self.assertTrue(bodies, f"{fn} definition not found")
            body = bodies[0]
            self.assertNotRegex(body, r"\bB\s*<=\s*kMaxSlots\b", f"{fn} still caps B at kMaxSlots (64)")
            # Locate check_write args inside body.
            cwm = re.search(r"\bcheck_write\s*\(", body)
            if cwm is not None:
                op = body.index("(", cwm.start())
                args = split_args(body[op + 1:match_pair(body, op)])
                self.assertGreaterEqual(len(args), 5, f"{fn} check_write args")
                self.assertIn("kMaxChunk", args[4],
                              f"{fn} check_write max_rows should be kMaxChunk, got {args[4]!r}")
            else:
                self.assertRegex(body, r"\bB\s*<=\s*(?:kMaxChunk|256)\b",
                                 f"{fn} must allow B up to kMaxChunk")

        attn_bodies = [b for _, b in function_bodies(text, "launch_gqa_attn_ring") if "if constexpr (WIDE)" in b]
        self.assertTrue(attn_bodies, "launch_gqa_attn_ring implementation not found")
        abody = attn_bodies[0]
        wm = re.search(r"if\s+constexpr\s*\(\s*WIDE\s*\)\s*require\s*\(", abody)
        self.assertIsNotNone(wm, "wide batch require() not found in launch_gqa_attn_ring")
        op = wm.end() - 1  # the '(' of require(
        wreq = abody[op + 1:match_pair(abody, op)]
        self.assertRegex(wreq, r"\bM\s*<=\s*(?:kMaxChunk|256)\b")
        self.assertNotRegex(wreq, r"\bM\s*<=\s*kMaxSlots\b")

    def test_gemma4_graph_slots_batch(self):
        text = strip_comments(GEMMA4.read_text(encoding="utf-8"))
        self.assertRegex(text, r"\bMAX_PREFILL_CHUNK\s*=\s*256\b")

        for var in ("d_slots", "d_pos"):
            allocs = re.findall(rf"\b{var}\s*=\s*([^;]*\balloc_dev\s*<[^;]+);", text)
            self.assertTrue(allocs, f"{var} alloc_dev assignment not found")
            # The member allocation (ignore local variables of same name) uses MAX_PREFILL_CHUNK.
            member_allocs = [a for a in allocs if "MAX_WIDE_BATCH" not in a]
            self.assertTrue(member_allocs, f"{var} still allocated at MAX_WIDE_BATCH instead of MAX_PREFILL_CHUNK")
            self.assertTrue(any("MAX_PREFILL_CHUNK" in a for a in member_allocs),
                            f"{var} allocation must size to MAX_PREFILL_CHUNK (256)")

        sup = function_bodies(text, "supports_prefill_slots_batch")
        sup_override = [(sig, b) for sig, b in sup if "override" in sig]
        self.assertTrue(sup_override, "Gemma4Graph must override supports_prefill_slots_batch()")
        sig, body = sup_override[0]
        self.assertIn("const", sig)
        self.assertIn("return", body)
        self.assertNotEqual(body.strip(), "return false;", "supports_prefill_slots_batch must not stub to false")

        pf = function_bodies(text, "prefill_slots_batch")
        pf_override = [(sig, b) for sig, b in pf if "override" in sig]
        self.assertTrue(pf_override, "Gemma4Graph must override prefill_slots_batch(...)")
        psig, pbody = pf_override[0]
        self.assertRegex(psig, r"\bSlotPrefillItem\b")

        # Item parameter name for loop checks.
        im = re.search(r"\bSlotPrefillItem\b\s*(?:const\s*)?(?:\*|&)?\s*(\w+)", psig)
        iname = im.group(1) if im and im.group(1) not in ("const", "noexcept") else "items"

        mutators = [
            r"\brewind_slot\s*\(", r"\brun_layers\s*\(", r"\bprefill_slot_chunk\s*\(",
            r"\bforward_chunk\s*\(", r"\bwide_prefix::begin_chunk\s*\(", r"\bensure_vmm_kv\s*\(",
        ]
        mut_positions = [m.start() for pat in mutators for m in re.finditer(pat, pbody)]
        self.assertTrue(mut_positions, "prefill_slots_batch body shows no execution calls")
        pre = pbody[:min(mut_positions)]

        # All items validated (loop over items + refusal checks) before the first state mutation.
        self.assertIn(iname, pre, f"items ({iname}) must be validated before mutation")
        self.assertRegex(pre, r"\bfor\s*\(", "validation loop over items must precede mutation")
        has_refusal = ("throw " in pre) or bool(
            re.search(r"check_slot_floor|validate_token_ids|wide_request_error|\.check\s*\(", pre)
        )
        self.assertTrue(has_refusal, "up-front item validation refusals must precede mutation")

        # sampling_ saved and cleared (or delegated to SlotView/RAII guard) for greedy multi-slot prefill.
        explicit_save_clear = False
        for cm in re.finditer(r"\bsampling_\s*=\s*(?:\{\}|sampler::SamplingParams\s*\{\s*\}|sampler::SamplingParams\s*\(\s*\))", pbody):
            saved_before = pbody[:cm.start()]
            after = pbody[cm.end():]
            rest = re.search(r"\bsampling_\s*=\s*(\w+)\s*;", after)
            if rest:
                var = rest.group(1)
                if re.search(rf"\b{re.escape(var)}\b[^;={{]*(?:=|\()\s*sampling_", saved_before) or \
                   re.search(rf"\b{re.escape(var)}\s*\(\s*sampling_\s*\)", saved_before):
                    explicit_save_clear = True
        # RAII scope guard taking sampling_ by reference: constructor saves & clears, destructor restores.
        ctor = re.search(r"\(\s*(?:sampler::)?SamplingParams\s*&\s*(\w+)\s*\)\s*:\s*([^{]+)\{([^}]*)\}", pbody)
        dtor = re.search(r"~\w+\s*\(\s*\)\s*\{([^}]*)\}", pbody)
        local_raii_guard = bool(
            ctor and dtor
            and re.search(r"\b\w+\s*[({]\s*sampling_\s*[)}]\s*;", pbody)
            and re.search(r"\w+\s*=\s*(?:\{|(?:sampler::)?SamplingParams\s*\()", ctor.group(3))
            and re.search(r"\w+\s*=\s*\w+\s*;", dtor.group(1))
        )
        self.assertTrue(
            explicit_save_clear or local_raii_guard or "SlotView" in pbody
            or re.search(r"\b\w*(?:Sampling)?Guard\w*\b", pbody),
            "prefill_slots_batch must save/clear/restore sampling_ (directly, via SlotView, or an RAII scope guard)",
        )

    def test_b70_engine_wcb_protocol(self):
        text = strip_comments(ENGINE.read_text(encoding="utf-8"))

        # @@CAP advertises wc_batch=1 (literal or %d capability field).
        cap_idx = text.find('"@@CAP ')
        self.assertGreaterEqual(cap_idx, 0, "@@CAP printf not found")
        pstart = text.rfind("printf", 0, cap_idx)
        popen = text.index("(", pstart)
        pclose = match_pair(text, popen)
        cap_stmt = text[popen + 1:pclose]
        self.assertRegex(cap_stmt, r"wc_batch=(?:1\b|%d)")

        # WCB -> @@WCBOK branch with non-fatal ring slot refusals.
        wcb = cmd_branch(text, ["WCB"])
        self.assertIsNotNone(wcb, "cmd == \"WCB\" branch not found")
        _, wcb_body = wcb
        self.assertIn("@@WCBOK", wcb_body)
        self.assertIn("prefill_slots_batch", wcb_body)

        ring_catches = [(c, b) for c, b in catch_bodies(wcb_body) if "Gemma4 SWA ring: slot " in b]
        self.assertTrue(ring_catches, "WCB must catch 'Gemma4 SWA ring: slot ' refusals")
        nonfatal = False
        for _, cb in ring_catches:
            if not re.search(r"\bneeds_reset\s*=\s*true\b", cb) and "reply(" in cb:
                # Ensure the ring-refusal branch itself does not call failed() (which sets needs_reset).
                idx = cb.index("Gemma4 SWA ring: slot ")
                window = cb[max(0, idx - 120):idx + 240]
                if "needs_reset" not in window and "failed(" not in window.split("else")[0]:
                    nonfatal = True
        self.assertTrue(nonfatal, "WCB ring-slot refusal must reply without needs_reset / failed()")

        # Legacy WC, W / WM / WN branches remain intact.
        wc = cmd_branch(text, ["WC"], forbidden=["WCB", "W", "WM", "WN"])
        self.assertIsNotNone(wc, "WC branch missing or merged away")
        self.assertIn("@@WCOK", wc[1])
        self.assertIn("prefill_slot_chunk", wc[1])

        w = cmd_branch(text, ["W", "WM", "WN"], forbidden=["WCB", "WC"])
        self.assertIsNotNone(w, "combined W / WM / WN branch missing")
        self.assertIn("@@W", w[1])
        self.assertTrue("decode_wide" in w[1] or "forward_wide" in w[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
