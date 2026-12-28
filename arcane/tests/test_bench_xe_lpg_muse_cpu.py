"""No subprocess, worker, GGUF or GPU. Exercise the actual Xe-LPG collector and reference loader."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench_xe_lpg_muse as bench


class Collector(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("engine", "model", "draft", "candidate"):
            (self.root/name).write_text(name)

    def collect(self, arms, name="run", options=(), answers=None, prompts=None):
        def trial(exe, args, case, arm, i):
            return dict(case=case, arm=arm, name=f"{case}-{arm}-{i}", answer="63", wall_s=1,
                        tokens=answers[i] if answers else [7, 8], prefill=dict(tokens=3, tps=1),
                        decode=dict(tokens=2, tps=1, details="test"))
        args = ["test", self.root/"engine", self.root/"model", self.root/name, "--draft", self.root/"draft",
                "--cases", "arithmetic", "--arms", *arms.split(), *options]
        with patch.object(bench, "tokenize", return_value=[1, 2, 3], side_effect=prompts), \
                patch.object(bench, "sample", side_effect=trial), \
                patch.object(sys, "argv", list(map(str, args))), contextlib.redirect_stdout(io.StringIO()):
            bench.main()
        return self.rows(name)

    def rows(self, name="run"):
        return [json.loads(x) for x in (self.root/name/"runs.jsonl").read_text().splitlines()]

    def test_exploratory(self):
        for row in self.collect("draft1 lookup2 draft1"):
            self.assertIsNone(row["matches"])
            self.assertEqual(row["parity"], "unavailable")
            self.assertIs(row["repeatable"], True if row["arm"] == "draft1" else None)
        self.assertEqual(json.loads((self.root/"run/plan.json").read_text())["candidate"]["draftSha256"],
                         bench.sha(self.root/"draft"))
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.collect("candidate", "new", ["--reference", self.root/"run/runs.jsonl"])
        with self.assertRaises(FileNotFoundError):
            self.collect("candidate", "new", ["--reference", self.root/"run/missing.jsonl"])

    def test_paired(self):
        rows = self.collect("candidate control candidate control")
        self.assertEqual([r["matches"] for r in rows], [True, None, True, None])
        with self.assertRaisesRegex(RuntimeError, "differs"):
            self.collect("draft2 control", "bad", answers=[[7, 8], [7, 9]])
        self.assertIs(self.rows("bad")[0]["matches"], False)
        with self.assertRaisesRegex(RuntimeError, "differs"):
            self.collect("control control", "drift", answers=[[7, 8], [8, 9]])
        self.assertIs(self.rows("drift")[0]["repeatable"], False)

    def test_prior(self):
        self.collect("control control")
        path = self.root/"run/runs.jsonl"
        opts = ["--reference", path]
        self.assertIs(self.collect("draft1", "yes", [*opts, "--candidate", self.root/"candidate"])[0]["matches"], True)
        for option in (["--limit", "10"], ["--control-set", "B70_TEST=1"]):
            with self.assertRaisesRegex(ValueError, "workload"):
                self.collect("candidate", "new", [*opts, *option])
        with self.assertRaisesRegex(ValueError, "prompt"):
            self.collect("candidate", "new", opts, prompts=[[1, 2, 5]])
        with self.assertRaisesRegex(ValueError, "Candidate prompt"):
            self.collect("candidate", "new", [*opts, "--candidate", self.root/"candidate"],
                         prompts=[[1, 2, 3], [1, 2, 5]])
        rows = self.rows()
        rows[1]["tokens"] = [7, 9]
        path.write_text("\n".join(map(json.dumps, rows)))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.collect("candidate", "new", opts)
        (self.root/"model").write_text("different")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.collect("candidate", "new", opts)


if __name__ == "__main__":
    unittest.main()
