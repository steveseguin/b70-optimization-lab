import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import replay_qwen35_prompt_ids as verify
from test_qwen35_framing_profile import corpus_1024, official_prompt


def byte_ids(text, allow_special):
    # Synthetic, but distinguishes E from E0 at the same bytes.
    return [int(allow_special) + 1, *text.encode()] if text else []


class ByteReference:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("test expects unwrapped record IDs")
        return SimpleNamespace(ids=byte_ids(text, not self.encode_special_tokens))


def synthetic_helper(_args, *, input, **kwargs):
    rows = ["@@READY tokenizer"]
    for line in input.splitlines():
        if line == "Q":
            rows.append("@@BYE")
        else:
            cmd, payload = line.split()
            if cmd not in ("E", "E0"):
                raise AssertionError(cmd)
            result = byte_ids(bytes.fromhex(payload).decode(), cmd == "E")
            rows.append("@@IDS " + " ".join(map(str, result)))
    return SimpleNamespace(returncode=0, stdout="\n".join(rows), stderr="")


class PromptIdReplayTest(unittest.TestCase):
    def setUp(self):
        self.template = SimpleNamespace(render=lambda **k: official_prompt(k["messages"], k["enable_thinking"]))

    def run_replay(self, cases):
        with patch.object(verify.subprocess, "run", side_effect=synthetic_helper):
            return verify.replay(Path("fake"), Path("."), ByteReference(), self.template, ("<|im_end|>",), cases)

    def test_seeded_segments_match_in_both_profiles(self):
        report = self.run_replay(list(corpus_1024()))
        self.assertEqual(report["cases_per_profile"], 1024)
        self.assertEqual(report["mismatches"], {"preserve": 0, "official_trim": 0})
        self.assertIsNone(report["first_mismatch"])
        counts = report["flat_official_hf_ids_diagnostic"]
        self.assertEqual(sum(c["total"] for c in counts.values()), 1024)
        self.assertGreater(counts["literal_special_marker"]["total"], 0)
        for hashes in report["ordered_vector_sha256"].values():
            self.assertEqual(hashes["actual"], hashes["reference"])
        self.assertNotEqual(report["ordered_vector_sha256"]["preserve"]["actual"],
                            report["ordered_vector_sha256"]["official_trim"]["actual"])

    def test_marker_permission_divergence_fails_even_if_text_matches(self):
        actual = verify.server.format_chat_segments

        def bad(*args, **kwargs):
            segments, stops, thinking = actual(*args, **kwargs)
            return [(text, allow or text == "lit <|im_end|>") for text, allow in segments], stops, thinking

        case = ("qwen35", [{"role": "user", "content": "lit <|im_end|>"}], {}, False)
        with patch.object(verify.server, "format_chat_segments", side_effect=bad):
            report = self.run_replay([case])
        self.assertEqual(report["mismatches"], {"preserve": 1, "official_trim": 1})
        self.assertEqual(report["first_mismatch"]["case"], 0)
        self.assertNotEqual(report["first_mismatch"]["arcane_ids"], report["first_mismatch"]["reference_ids"])

    def test_bad_reference_text_and_invalid_helper_reply_fail_closed(self):
        self.template.render = lambda **_: "wrong reference"
        with self.assertRaisesRegex(ValueError, "does not reproduce pinned Jinja"):
            self.run_replay(list(corpus_1024())[:1])
        replies = ("@@READY tokenizer\n@@ERR unknown\n@@BYE", "@@READY tokenizer\n@@IDS 9")
        for reply in replies:
            proc = SimpleNamespace(returncode=0, stdout=reply, stderr="")
            with self.subTest(reply=reply), patch.object(verify.subprocess, "run", return_value=proc):
                with self.assertRaises(ValueError):
                    verify.native_ids(Path("fake"), Path("."), [("test", False)])

    def test_missing_or_wrong_artifact_exits_nonzero_before_inference(self):
        with patch("sys.argv", ["probe", "--model", "/missing-qwen497", "--helper", "/missing-helper"]), \
             contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as exc:
                verify.main()
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("tokenizer.json", err.getvalue())
        with patch.object(Path, "read_bytes", return_value=b"wrong"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify.pinned(Path("tokenizer.json"), verify.TOKENIZER_SHA256)


if __name__ == "__main__":
    unittest.main()
