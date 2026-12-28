"""End-to-end suite accounting with fake worker data. Never invoke hardware or journal tools."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench_muse_suite as suite


def generated(ids, limit):
    tokens = [7] * limit
    sha = suite.sha_ids(tokens)
    return dict(prompt_sha256=suite.sha_ids(ids), sha256=sha, sha12=sha[:12], gen_tokens=limit, gen_limit=limit,
                gen_ids=tokens, eos=False, prefill_tok_s=101, decode_tok_s=20, distinct_2=0.1)


class Matrix(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root/"UD-Q4_K_XL.gguf"
        self.draft = self.root/"draft.gguf"
        self.model.write_text("model")
        self.draft.write_text("draft")
        self.manifest = self.root/"reference.json"
        self.prompt = [1, 2, 3]
        self.oom = set()
        self.drift = False
        self.early = False
        self.empty = False
        self.fail = False
        self.receipt = self.root/"run.json"
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.cursor = stack.enter_context(patch.object(suite, "journal_cursor", return_value="cursor"))
        stack.enter_context(patch.multiple(suite, check_idle=lambda: None, check_health=lambda c: None,
                                            count_journal_faults=lambda c: (0, []), tokenize=lambda *a, **k: self.prompt,
                                            decode_tokens=lambda *a, **k: "BLUE-FALCON-7429",
                                            validate_toolcall_output=lambda *a: (True, True)))
        self.runner = stack.enter_context(patch.object(suite, "run_worker_arm", side_effect=self.worker))
        stack.enter_context(patch.object(suite.tempfile, "mkdtemp", return_value=str(self.root)))

    def worker(self, binary, model, draft, ctx, kv, mode, cards, env, jobs, *args):
        oom = ctx in self.oom
        out = {} if self.empty or oom else {label: generated(ids, n) for label, ids, n in jobs}
        if self.drift and draft and "math" in out:
            out["math"]["gen_ids"][0] = 8
        if self.early and "math" in out:
            row = out["math"]
            ids = [7] * 3 + [99]
            row.update(gen_tokens=3, eos=True, gen_ids=ids, sha256=suite.sha_ids(ids), sha12=suite.sha_ids(ids)[:12])
        return dict(ok=not (self.fail or oom), oom_skip=oom, jobs=out, fault_hits=0, error="fake")

    def invoke(self, *args):
        argv = ["bench", "--model", self.model, "--binary", self.model, "--out-json", self.receipt,
                "--out-md", self.root/"run.md", *args]
        with patch.object(sys, "argv", list(map(str, argv))), contextlib.redirect_stderr(io.StringIO()), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = suite.main()
        report = json.loads(self.receipt.read_bytes())
        self.assertEqual(rc, 0 if report["pass"] else 1)
        return report

    def test_invalid_options_before_probe(self):
        for key, values in [
            ("sections", ["", "goldne", "ood,ood", "golden,"]),
            ("modes", ["", ",", "flash", "speed,speed"]),
            ("kv-arms", ["", ",", "fake", "f16,fp16"]),
            ("longctx-lens", ["", "oops", "0", "1024,1024"]),
            ("sampled-top-k", [",", "0,0", "257"]),
            ("cards", ["", "0,0"]),
        ]:
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(SystemExit):
                    self.invoke("--"+key, value)
        with patch.object(suite, "OOD_PROMPTS", []), self.assertRaises(SystemExit):
            self.invoke("--sections", "ood")
        self.cursor.assert_not_called()
        self.runner.assert_not_called()

    def test_default_and_subset(self):
        report = self.invoke()
        self.assertTrue(report["pass"])
        self.assertEqual(set(report["sections"]), set(suite.SECTIONS))
        for s, n in zip(suite.SECTIONS, (8, 36, 48, 4, 6)):
            self.assertEqual(report["sections"][s]["coverage"],
                             dict(planned=n, evaluated=n, qualified=n, oom=0, unsupported=0))
        golden = report["sections"]["golden"]
        self.assertIsNone(golden["independent_match"])
        self.assertTrue(all(golden["repeatable"].values()))
        report = self.invoke("--sections", "ood", "--modes", "balanced")
        self.assertTrue(report["pass"])
        self.assertEqual(report["sections"]["ood"]["coverage"]["qualified"], 12)
        self.empty = True
        self.assertFalse(self.invoke("--sections", "sampled")["pass"])
        self.empty, self.fail = False, True
        self.assertFalse(self.invoke("--sections", "ood")["pass"])

    def test_unsupported_oom_and_partial(self):
        report = self.invoke("--sections", "longctx", "--longctx-lens", "524288")
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual(report["sections"]["longctx"]["f16"][0]["status"], "UNSUPPORTED")
        self.runner.assert_not_called()
        self.oom = {8192}
        for lengths, measured in [("8192", 0), ("8192,32768", 1)]:
            report = self.invoke("--sections", "longctx", "--longctx-lens", lengths)
            self.assertFalse(report["pass"])
            self.assertEqual(report["sections"]["longctx"]["status"], "PARTIAL")
            self.assertEqual(report["sections"]["longctx"]["coverage"],
                             dict(planned=1+measured, qualified=measured, evaluated=measured, oom=1, unsupported=0))

    def test_eos_and_joint_golden_scope(self):
        self.early = True
        golden = self.invoke("--sections", "golden", "--draft", self.draft)["sections"]["golden"]
        self.assertTrue(golden["pass"] and golden["df2_math_prefix_match"])
        row = golden["df2_ll"]["jobs"]["math"]
        self.assertEqual((row["gen_limit"], row["gen_tokens"], row["eos"]), (128, 3, True))
        self.assertIsNone(golden["independent_match"])

    def test_manifest(self):
        args = ["--sections", "golden", "--draft", self.draft, "--golden-manifest", self.manifest]
        for text in (None, "{", "{}", '{"schema":"a","schema":"b"}'):
            if text is not None:
                self.manifest.write_text(text)
            with self.assertRaises(SystemExit):
                self.invoke(*args)
        expected = {}
        entry = dict(model_sha256=suite.file_sha256_prefix(self.model),
                     draft_sha256=suite.file_sha256_prefix(self.draft), expected=expected)
        def write():
            self.manifest.write_text(json.dumps(dict(schema="arcane.muse-goldens.v1", models=[entry])))
        for key, n in suite.GOLDEN_LIMITS.items():
            ids = suite.unique_long(self.prompt, int(key[1:5]), int(key[1:5])) if key.startswith("P") else self.prompt
            expected[key] = self.ref(ids, n)
        write()
        with self.assertRaises(SystemExit):
            self.invoke(*args)  # missing draft expectation
        expected[suite.DF2_LABEL] = self.ref(self.prompt, 128)
        for item, key in [(entry, "model_sha256"), (entry, "draft_sha256"), (expected["code"], "prompt_sha256")]:
            old, item[key] = item[key], "0"*64
            write()
            with self.assertRaises(SystemExit):
                self.invoke(*args)
            item[key] = old
        self.runner.assert_not_called()
        write()
        golden = self.invoke(*args)["sections"]["golden"]
        self.assertTrue(golden["pass"] and golden["df2_math_prefix_match"] and golden["independent_match"])
        self.drift = True
        self.assertFalse(self.invoke(*args)["pass"])
        self.drift = False
        expected["math"]["sha256"] = "a"*64
        write()
        self.assertFalse(self.invoke(*args)["pass"])

    @staticmethod
    def ref(ids, n):
        row = generated(ids, n)
        return {k: row[k] for k in ("prompt_sha256", "sha256", "gen_limit", "gen_tokens", "eos")}


if __name__ == "__main__":
    unittest.main()
