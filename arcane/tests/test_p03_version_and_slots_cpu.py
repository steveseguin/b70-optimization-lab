#!/usr/bin/env python3
"""Pure-CPU P0-3 checks: --version / ARCANE_VERSION and single-card --slots > 1 support.

Source checks are comment-stripped, brace/paren-matched and whitespace/formatting-tolerant.
No GPU and no build is invoked. Binary --version checks skip gracefully until a supporting
b70_engine binary exists.
"""

import glob
import os
import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_CPP = REPO_ROOT / "arcane" / "tools" / "b70_engine.cpp"
MTP_HPP = REPO_ROOT / "arcane" / "src" / "models" / "gemma4_mtp.hpp"
GRAPH_HPP = REPO_ROOT / "arcane" / "src" / "models" / "gemma4_graph.hpp"

BINARY_CANDIDATES = [
    Path("/tmp/b70-engine-build/b70_engine"),
    REPO_ROOT / "arcane" / "build" / "b70_engine",
]

EXIT0_RE = re.compile(r"\b(?:return\s+0\b|return\s+EXIT_SUCCESS\b|(?:std::)?exit\s*\(\s*0\s*\))")
THROW_RE = re.compile(r"\bthrow\b")
EXIT_RE = re.compile(r"\b(?:return|throw)\b")


def raw_string_end(src: str, i: int):
    """If a raw string literal starts at index i (src[i:i+2] == 'R\"'), return end offset past closing quote."""
    if src[i:i + 2] != 'R"' or (i > 0 and (src[i - 1].isalnum() or src[i - 1] == "_")):
        return None
    open_paren = src.find("(", i + 2, i + 20)
    if open_paren == -1:
        return None
    delim = src[i + 2:open_paren]
    closer = ")" + delim + '"'
    close_pos = src.find(closer, open_paren + 1)
    if close_pos == -1:
        return len(src)
    return close_pos + len(closer)


def strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments, preserving string/char literals and newlines."""
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        rs_end = raw_string_end(src, i) if c == "R" else None
        if rs_end is not None:
            out.append(src[i:rs_end])
            i = rs_end
            continue
        if c in ('"', "'"):
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == quote:
                    break
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: set) -> bool:
    expr = re.sub(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)", lambda m: "1" if m.group(1) in defs else "0", expr)
    expr = re.sub(r"defined\s+([A-Za-z_]\w*)", lambda m: "1" if m.group(1) in defs else "0", expr)
    expr = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: "1" if m.group(0) in defs else "0", expr)
    expr = expr.replace("&&", "&").replace("||", "|")
    expr = re.sub(r"!(?!=)", "~", expr)
    if not re.match(r"^[\d\s&|~^()<>!=+\-*/%]+$", expr):
        return True
    try:
        return bool(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307 - sanitized arithmetic/bitwise only
    except Exception:
        return True


def strip_preproc(src: str, extra_defs=()) -> str:
    """Resolve #if/#ifdef/#ifndef/#elif/#else/#endif down to active lines, keeping line count."""
    defs = set(extra_defs)
    out = []
    stack = []
    active = True
    cont_directive = False
    for line in src.splitlines(True):
        nl = "\n" if line.endswith("\n") else ""
        stripped = line.strip()
        continues = line.rstrip("\r\n").endswith("\\")
        if cont_directive:
            out.append(nl)
            cont_directive = continues
            continue
        cont_directive = continues
        if stripped.startswith("#"):
            m = re.match(r"#\s*(\w+)\b(.*)", stripped)
            directive = m.group(1) if m else ""
            rest = m.group(2).strip() if m else ""
            if directive in ("if", "ifdef", "ifndef"):
                if directive == "ifdef":
                    cond = bool(rest) and rest.split()[0] in defs
                elif directive == "ifndef":
                    cond = bool(rest) and rest.split()[0] not in defs
                else:
                    cond = _eval_pp_expr(rest, defs)
                stack.append([active, cond, active and cond])
                active = active and cond
            elif directive == "elif" and stack:
                parent_active, taken, _ = stack[-1]
                cond = (not taken) and _eval_pp_expr(rest, defs)
                cur = parent_active and cond
                stack[-1] = [parent_active, taken or cond, cur]
                active = cur
            elif directive == "else" and stack:
                parent_active, taken, _ = stack[-1]
                cur = parent_active and not taken
                stack[-1] = [parent_active, True, cur]
                active = cur
            elif directive == "endif" and stack:
                stack.pop()
                active = stack[-1][2] if stack else True
            elif directive == "define" and active and rest:
                name = rest.split()[0].split("(")[0]
                if name:
                    defs.add(name)
            out.append(nl)
            continue
        out.append(line if active else nl)
    return "".join(out)


def match_delim(text: str, open_pos: int, op: str, cl: str) -> int:
    """Return index of the matching close delimiter, ignoring string/char literals."""
    assert text[open_pos] == op
    depth = 0
    i, n = open_pos, len(text)
    in_str = None
    while i < n:
        ch = text[i]
        if in_str is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "R":
            rs_end = raw_string_end(text, i)
            if rs_end is not None:
                i = rs_end
                continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == op:
            depth += 1
        elif ch == cl:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise AssertionError(f"unmatched {op} at offset {open_pos}")


def iter_if_statements(text: str, start: int = 0, end: int | None = None):
    """Yield (pos, cond_text, body_text) for if statements in [start, end), inner ones included."""
    if end is None:
        end = len(text)
    region = text[start:end]
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", region):
        pos = start + m.start()
        cond_open = text.index("(", pos)
        cond_close = match_delim(text, cond_open, "(", ")")
        i = cond_close + 1
        while i < end and text[i].isspace():
            i += 1
        if i >= end or text[i] == ";":
            continue
        if text[i] == "{":
            body_close = match_delim(text, i, "{", "}")
            yield pos, text[cond_open + 1:cond_close], text[i + 1:body_close]
        else:
            semi = text.find(";", i)
            if semi != -1 and semi < end:
                yield pos, text[cond_open + 1:cond_close], text[i:semi]


def find_named_bodies(text: str, name: str):
    """Find function/method definitions `name(...) <qualifiers> { ... }` -> list of (pos, body)."""
    res = []
    pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(text):
        # Skip declarations/qualified calls that are not definitions.
        paren_open = text.index("(", m.start())
        paren_close = match_delim(text, paren_open, "(", ")")
        i = paren_close + 1
        limit = min(len(text), i + 160)
        while i < limit:
            ch = text[i]
            if ch == "{":
                body_close = match_delim(text, i, "{", "}")
                res.append((m.start(), text[i + 1:body_close]))
                break
            if ch == ";" or ch == "=":
                break
            i += 1
    return res


def find_aggregate_body(text: str, kind: str, name: str) -> str:
    m = re.search(r"\b" + kind + r"\s+" + re.escape(name) + r"\b[^;{]*\{", text)
    if not m:
        raise AssertionError(f"{kind} {name} not found")
    open_pos = text.rindex("{", m.start(), m.end())
    close_pos = match_delim(text, open_pos, "{", "}")
    return text[open_pos + 1:close_pos]


def extract_main_body(engine_clean: str) -> str:
    bodies = [b for _, b in find_named_bodies(engine_clean, "main") if "argc" in b or "argv" in b]
    if not bodies:
        raise AssertionError("main(...) definition not found in b70_engine.cpp")
    return max(bodies, key=len)


class _State(dict):
    def __missing__(self, key):
        return False


def _extract_bool_aliases(text: str) -> dict:
    aliases = {}
    for m in re.finditer(r"\bbool\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", text):
        aliases[m.group(1)] = m.group(2)
    return aliases


def _expand_aliases(expr: str, aliases: dict, seen=()) -> str:
    def sub(m):
        name = m.group(0)
        if name in aliases and name not in seen:
            return "(" + _expand_aliases(aliases[name], aliases, seen + (name,)) + ")"
        return name

    return re.sub(r"\b[A-Za-z_]\w*\b", sub, expr)


def eval_cpp_cond(cond: str, values: dict, aliases: dict) -> bool:
    """Evaluate a simple C++ boolean condition with numeric/string state and local bool aliases."""
    expanded = _expand_aliases(cond, aliases)
    expanded = re.sub(r"std::(max|min)\s*\(", r"\1(", expanded)
    expanded = expanded.replace("cards.size()", "cards_size").replace("cards.empty()", "cards_empty")
    expanded = re.sub(r"\b([A-Za-z_]\w*)\.size\(\s*\)", r"\1_size", expanded)
    expanded = re.sub(r"\b([A-Za-z_]\w*)\.empty\(\s*\)", r"\1_empty", expanded)
    expanded = expanded.replace("&&", " and ").replace("||", " or ")
    expanded = re.sub(r"!(?!=)", " not ", expanded)
    expanded = re.sub(r"\btrue\b", "True", expanded)
    expanded = re.sub(r"\bfalse\b", "False", expanded)
    env = _State(values)
    env.update({"max": max, "min": min, "True": True, "False": False})
    if not re.match(r"^[\w\s\(\)\"'\.<>=!+\-*/&|^%]+$", expanded):
        raise AssertionError(f"unrecognized tokens in guard condition: {cond!r} -> {expanded!r}")
    return bool(eval(expanded, {"__builtins__": {}}, env))


def _wide_slots_guards_ok(func_body: str) -> bool:
    for _, cond, body in iter_if_statements(func_body):
        if "wide_slots" not in cond or "throw" not in body:
            continue
        restricts_to_one = re.search(
            r"(?:\bwide_slots\s*(?:!=\s*1\b|<=\s*1\b|<\s*2\b|>\s*1\b)|\b1\s*!=\s*wide_slots)", cond
        )
        if not restricts_to_one:
            continue
        # Restriction to one slot must apply to TP > 1 only (never on tp == 1).
        if "tp" not in cond:
            return False
        if re.search(r"\btp\s*==\s*1\b", cond):
            return False
    return True


class HelperSelfTests(unittest.TestCase):
    def test_comment_strip_and_brace_matching_with_literals(self):
        src = r'''
            // fake { brace in comment
            const char* s = "}{ not a brace"; /* also } */
            void f(int x) {
                if (x == 1) { const char* t = "}"; throw std::runtime_error("no"); }
                if (x == 2 || x == 3) {
                    /* nested { comment */ do_it();
                }
            }
        '''
        clean = strip_cpp_comments(src)
        bodies = find_named_bodies(clean, "f")
        self.assertEqual(len(bodies), 1)
        ifs = list(iter_if_statements(bodies[0][1]))
        self.assertEqual(len(ifs), 2)
        self.assertIn("x == 1", ifs[0][1])
        self.assertIn("throw", ifs[0][2])
        self.assertIn("do_it()", ifs[1][2])


class VersionSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = ENGINE_CPP.read_text(encoding="utf-8")
        cls.clean = strip_cpp_comments(strip_preproc(cls.raw))
        cls.main = extract_main_body(cls.clean)

    def test_arcane_version_defined(self):
        ok = re.search(r"^\s*#\s*define\s+ARCANE_VERSION\b", self.raw, re.M) or re.search(
            r"\b(?:constexpr|const)\b[^;=\n]*\bARCANE_VERSION\b\s*(?:=|\()", self.clean
        )
        self.assertTrue(ok, "b70_engine.cpp must define ARCANE_VERSION")

    def _version_ifs(self):
        found = []
        for _, cond, body in iter_if_statements(self.clean):
            if '"--version"' in cond or '"-V"' in cond:
                found.append((cond, body))
        return found

    def test_version_flags_exit_zero(self):
        vifs = self._version_ifs()
        self.assertTrue(vifs, "no if-branch handling --version / -V found")
        for flag in ('"--version"', '"-V"'):
            matching = [(c, b) for c, b in vifs if flag in c]
            self.assertTrue(matching, f"no branch handles {flag}")
            self.assertTrue(
                any(EXIT0_RE.search(b) for _, b in matching),
                f"{flag} branch does not return 0",
            )

    def test_version_handled_before_gpu_or_model_load(self):
        pos_in_main = self.main.find('"--version"')
        if pos_in_main != -1:
            ver_pos = pos_in_main
        else:
            # Version handled in a helper called from main: find helper definitions and a call site in main.
            helper_call_pos = None
            for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", self.clean):
                nm = m.group(1)
                if nm in ("if", "for", "while", "switch"):
                    continue
                paren_open = self.clean.index("(", m.start())
                paren_close = match_delim(self.clean, paren_open, "(", ")")
                i = paren_close + 1
                limit = min(len(self.clean), paren_close + 160)
                while i < limit and self.clean[i] not in "{;":
                    i += 1
                if i < len(self.clean) and self.clean[i] == "{":
                    body_close = match_delim(self.clean, i, "{", "}")
                    if '"--version"' in self.clean[i:body_close]:
                        call = re.search(r"(?<![\w:])" + re.escape(nm) + r"\s*\(", self.main)
                        if call:
                            helper_call_pos = call.start()
                            break
            self.assertIsNotNone(helper_call_pos, "version branch not found in main or a helper called by main")
            ver_pos = helper_call_pos

        loads = [m.start() for m in re.finditer(r"\bUniversalEngine\s+\w+\s*\(", self.main)]
        self.assertTrue(loads, "UniversalEngine construction not found in main")
        self.assertLess(ver_pos, min(loads), "--version must be handled before engine/model construction")

        # Also verify the version branch itself does not construct or load an engine / device.
        for cond, body in self._version_ifs():
            if EXIT0_RE.search(body):
                self.assertNotIn("UniversalEngine", body)
                self.assertNotIn("GGUFFile", body)


class MtpRingSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = MTP_HPP.read_text(encoding="utf-8")
        cls.raw = raw
        cls.clean = strip_cpp_comments(strip_preproc(raw))

    def test_target_info_has_swa_ring_cap(self):
        body = find_aggregate_body(self.clean, "struct", "Gemma4MtpTargetInfo")
        self.assertRegex(body, r"\bswa_ring_cap\b")

    def test_includes_ring_header(self):
        self.assertRegex(self.raw, r"#\s*include\s*[<\"][^>\"\n]*gemma4_swa_kv_ring\.hpp[>\"]")

    def test_draft_uses_read_span_and_ring_attention(self):
        cls_body = find_aggregate_body(self.clean, "class", "Gemma4Mtp")
        self.assertRegex(cls_body, r"\bread_span\s*\(")
        self.assertRegex(cls_body, r"\blaunch_gqa_attn_ring_auto\b")
        self.assertRegex(cls_body, r"\.\s*wraps\b")
        drafts = [b for _, b in find_named_bodies(cls_body, "draft") if "swa_window" in b or "pre_proj" in b]
        self.assertTrue(drafts, "Gemma4Mtp::draft definition not found")
        self.assertRegex("\n".join(drafts), r"\bwin\b|swa_window")


class GraphSlotsSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = strip_cpp_comments(strip_preproc(GRAPH_HPP.read_text(encoding="utf-8")))

    def test_attach_mtp_slots_and_ring(self):
        bodies = [b for _, b in find_named_bodies(self.clean, "attach_mtp")]
        real = [b for b in bodies if "Gemma4MtpTargetInfo" in b or "kMaxMtpDraft" in b]
        if not real and bodies:
            real = [max(bodies, key=len)]
        self.assertTrue(real, "real Gemma4Graph::attach_mtp definition not found")
        body = "\n".join(real)

        for _, cond, ibody in iter_if_statements(body):
            if "swa_ring_" in cond and "active" in cond and "throw" in ibody:
                self.fail(f"attach_mtp still rejects swa_ring_.active: if ({cond.strip()})")

        self.assertRegex(body, r"\bswa_ring_cap\b")
        self.assertTrue(_wide_slots_guards_ok(body), "attach_mtp must allow wide_slots > 1 on tp == 1")

    def test_attach_vision_slots_and_ring(self):
        bodies = [b for _, b in find_named_bodies(self.clean, "attach_vision")]
        self.assertTrue(bodies, "Gemma4Graph::attach_vision definition not found")
        body = max(bodies, key=len)

        has_ring_reject = any(
            "swa_ring_" in cond and "active" in cond and "throw" in ibody
            for _, cond, ibody in iter_if_statements(body)
        )
        self.assertTrue(has_ring_reject, "attach_vision must still reject swa_ring_.active")
        self.assertTrue(_wide_slots_guards_ok(body), "attach_vision must allow wide_slots > 1 on tp == 1")


class EngineSlotsSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = strip_cpp_comments(strip_preproc(ENGINE_CPP.read_text(encoding="utf-8")))
        cls.main = extract_main_body(cls.clean)
        cls.ifs = list(iter_if_statements(cls.main))

    def _check_feature(self, pred, label: str, arch: str, extra_state: dict):
        matches = [(pos, cond, body) for pos, cond, body in self.ifs if pred(cond, body)]
        self.assertTrue(matches, f"{label} configuration block not found in main()")
        combined_body = "\n".join(b for _, _, b in matches)
        aliases = _extract_bool_aliases(self.main)

        guards = []
        seen_conds = set()
        for _, cond, body in iter_if_statements(combined_body):
            if EXIT_RE.search(body) and ("slots" in cond or "wide_bench" in cond) and cond not in seen_conds:
                seen_conds.add(cond)
                guards.append(cond)
        self.assertTrue(guards, f"{label}: no slot/wide_bench guards found")

        def rejects(values):
            return [c for c in guards if eval_cpp_cond(c, values, aliases)]

        base = {
            "detected_arch": arch,
            "cards_size": 1,
            "wide_bench": 0,
            "slots": 1,
            "draft_path_empty": False,
            "vision_path_empty": True,
            "force_wide": False,
        }
        base.update(extra_state)

        # 1) Single card, --slots > 1, wide_bench == 0 must not be rejected.
        for s in (2, 3, 4, 8, 16):
            vals = dict(base, slots=s, requested_slots=s, wide_bench=0, cards_size=1)
            bad = rejects(vals)
            self.assertFalse(bad, f"{label}: single-card --slots {s} rejected by guard(s): {bad}")

        # 2) wide_bench > 0 must still be rejected.
        for wb, sl in ((1, 1), (1, 2), (2, 2), (3, 4)):
            vals = dict(base, slots=sl, requested_slots=sl, wide_bench=wb, cards_size=1)
            self.assertTrue(rejects(vals), f"{label}: wide_bench={wb} (slots={sl}) is not rejected by any guard {guards}")

    def test_gemma4_draft_single_card_multi_slots(self):
        def pred(cond, body):
            if re.search(r"\bgemma_mtp_k\s*=", body):
                return True
            return "draft_path" in cond and ("Gemma-4 MTP" in body or "Gemma-4 --draft" in body) and "gemma_mtp_k" in body

        self._check_feature(pred, "Gemma 4 --draft", "gemma4", {"draft_path_empty": False})

    def test_gemma4_vision_single_card_multi_slots(self):
        def pred(cond, body):
            neg_empty = re.search(r"!\s*vision_path\.empty\s*\(\s*\)", cond) is not None
            return neg_empty and "wide_bench" in body and ("gemma4" in body or "--vision" in body or "slots" in body)

        self._check_feature(pred, "Gemma 4 --vision", "gemma4", {"vision_path_empty": False})

    def test_qwen35_mtp_single_card_multi_slots(self):
        def pred(cond, body):
            if re.search(r"\bqwen35_mtp_k\s*=", body):
                return True
            return "is_qwen35_family" in cond and "draft_path" in cond and "wide_bench" in body

        for arch in ("qwen35", "qwen35moe"):
            self._check_feature(pred, f"Qwen3.5 MTP ({arch})", arch, {"is_qwen35_family": True})


class EngineBinaryVersionTests(unittest.TestCase):
    @staticmethod
    def _env():
        env = os.environ.copy()
        lib_dirs = []
        for d in sorted(glob.glob("/opt/intel/oneapi/compiler/*/lib")):
            if os.path.exists(os.path.join(d, "libsycl.so.9")) and d not in lib_dirs:
                lib_dirs.append(d)
        prev = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
        for p in prev:
            if p not in lib_dirs:
                lib_dirs.append(p)
        if lib_dirs:
            env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
        return env

    def _run_version(self, binary: Path, flag: str, env):
        return subprocess.run(
            [str(binary), flag], capture_output=True, text=True, timeout=15, env=env, check=False
        )

    def _test_one_binary(self, binary: Path):
        env = self._env()
        try:
            r = self._run_version(binary, "--version", env)
        except subprocess.TimeoutExpired:
            self.fail(f"{binary} --version timed out (must not load model or touch GPU)")

        combined = (r.stdout or "") + (r.stderr or "")
        if r.returncode != 0:
            stale = binary.stat().st_mtime < ENGINE_CPP.stat().st_mtime
            unsupported = (
                "unknown option" in combined
                or "unknown argument" in combined.lower()
                or "unrecognized" in combined.lower()
            )
            loader_missing = "error while loading shared libraries" in combined
            if stale or loader_missing:
                self.skipTest(f"{binary} does not support --version yet (pre-build or stale binary)")
            self.fail(f"{binary} --version exited {r.returncode}: {combined.strip()[:400]}")

        self.assertTrue(r.stdout.startswith("Arcane "), f"unexpected --version stdout: {r.stdout!r}")
        rv = self._run_version(binary, "-V", env)
        self.assertEqual(rv.returncode, 0, f"-V exit code {rv.returncode}: {rv.stderr!r}")
        self.assertTrue(rv.stdout.startswith("Arcane "), f"unexpected -V stdout: {rv.stdout!r}")

    def test_tmp_build_binary_version(self):
        if not BINARY_CANDIDATES[0].exists():
            self.skipTest(f"{BINARY_CANDIDATES[0]} not built yet")
        self._test_one_binary(BINARY_CANDIDATES[0])

    def test_arcane_build_binary_version(self):
        if not BINARY_CANDIDATES[1].exists():
            self.skipTest(f"{BINARY_CANDIDATES[1]} not built yet")
        self._test_one_binary(BINARY_CANDIDATES[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
