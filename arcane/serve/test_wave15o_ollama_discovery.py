"""Wave-15O: Ollama/Open WebUI discovery fields and chatml_qwen tool calls on /api/chat."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

import universal_server as server
import test_ollama_compat
from test_tool_calling import QUESTION


def string(data):
    return struct.pack("<Q", len(data)) + data


def field(key, kind, data):
    return string(key) + struct.pack("<I", kind) + data


def write_gguf(path, *fields):
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) + b"".join(fields))


WORDS = [b"w%d" % i for i in range(600)]
VOCAB = field(b"tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(WORDS)) + b"".join(map(string, WORDS)))
TEMPLATE = field(b"tokenizer.chat_template", 8, string(b"{{ tools }}<tool_call>"))


class GgufDetailsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_metadata_labels_and_template_share_one_walker(self):
        path = self.dir / "model.gguf"
        write_gguf(path, field(b"general.architecture", 8, string(b"qwen3")),
                   field(b"general.size_label", 8, string(b"27B")),
                   field(b"general.file_type", 4, struct.pack("<I", 7)), VOCAB, TEMPLATE)
        self.assertEqual(server._gguf_chat_template(path), "{{ tools }}<tool_call>")
        details, size, digest = server.ollama_model_details(path, "qwen3")
        self.assertEqual(details, {"format": "gguf", "family": "qwen3", "families": ["qwen3"],
                                   "parameter_size": "27B", "quantization_level": "Q8_0"})
        self.assertEqual(size, path.stat().st_size)
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(server.ollama_model_details(path, "qwen3")[2], digest)
        write_gguf(path, field(b"general.size_label", 8, string(b"27B")))
        self.assertNotEqual(server.ollama_model_details(path, "qwen3")[2], digest)

    def test_file_name_quant_tag_wins_and_labels_fall_back_to_name(self):
        path = self.dir / "Qwen3.8-35B-A3B-UD-Q4_K_XL.gguf"
        write_gguf(path, field(b"general.file_type", 4, struct.pack("<I", 15)), VOCAB)
        details, _, _ = server.ollama_model_details(path, "qwen35moe")
        self.assertEqual((details["parameter_size"], details["quantization_level"]), ("35B", "UD-Q4_K_XL"))
        plain = self.dir / "plain.gguf"
        write_gguf(plain, field(b"general.file_type", 4, struct.pack("<I", 30)))
        self.assertEqual(server.ollama_model_details(plain, "x")[0]["quantization_level"], "IQ4_XS")

    def test_missing_or_malformed_files_degrade_to_empty_fields(self):
        bad = self.dir / "broken.gguf"
        bad.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 4) + string(b"general.size_label"))
        for path in (bad, self.dir / "absent.gguf", ""):
            with self.subTest(path=path):
                details, size, digest = server.ollama_model_details(path, "llama")
                self.assertEqual((details["family"], details["format"]), ("llama", "gguf"))
                self.assertIsInstance(details["parameter_size"], str)
                self.assertIsInstance(details["quantization_level"], str)
                if path != bad:
                    self.assertEqual((size, digest), (0, ""))


class OllamaDiscoveryHttpTest(test_ollama_compat.OllamaCompatTests):
    """Reuses the CPU-only fixture server; only the new tests below run here."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_split_gguf_and_non_utf8_paths(self):
        s1 = self.dir / "Model-Q4-00001-of-00002.gguf"
        s2 = self.dir / "Model-Q4-00002-of-00002.gguf"
        write_gguf(s1, field(b"general.file_type", 4, struct.pack("<I", 15)))
        s2.write_bytes(b"SHARD2_BYTES")
        _, sz1, dig1 = server.ollama_model_details(s1, "llama")
        self.assertEqual(sz1, s1.stat().st_size + s2.stat().st_size)
        s2.write_bytes(b"SHARD2_BYTES_CHANGED")
        _, sz2, dig2 = server.ollama_model_details(s1, "llama")
        self.assertGreater(sz2, sz1)
        self.assertNotEqual(dig1, dig2)
        import os
        raw_path = os.fsdecode(os.fsencode(self.dir) + b"/bad-\xff.gguf")
        write_gguf(Path(raw_path), field(b"general.file_type", 4, struct.pack("<I", 7)))
        _, sz_u, dig_u = server.ollama_model_details(raw_path, "llama")
        self.assertGreater(sz_u, 0)
        self.assertRegex(dig_u, r"^[0-9a-f]{64}$")

    def test_tags_and_show_publish_details_size_digest_and_context(self):
        path = self.dir / "Gemma-4-12B-Q8_0.gguf"
        write_gguf(path, field(b"general.file_type", 4, struct.pack("<I", 7)),
                   field(b"llama.context_length", 4, struct.pack("<I", 131072)))
        from test_worker_capabilities import worker_with_handshake
        engine = worker_with_handshake(b"@@CAP vision=0\n")
        engine.model_path = str(path)
        self.start(engine)
        tag, = json.loads(self.request("GET", "/api/tags")[2])["models"]
        self.assertEqual(tag["size"], path.stat().st_size)
        self.assertRegex(tag["digest"], r"^[0-9a-f]{64}$")
        self.assertEqual({k: tag["details"][k] for k in ("format", "family", "parameter_size", "quantization_level")},
                         {"format": "gguf", "family": "llama", "parameter_size": "12B", "quantization_level": "Q8_0"})
        status, _, raw = self.request("POST", "/api/show", {"model": "fixture"})
        self.assertEqual(status, 200, raw)
        show = json.loads(raw)
        self.assertEqual(show["details"], tag["details"])
        self.assertEqual(show["model_info"]["general.architecture"], "llama")
        self.assertEqual(show["model_info"]["llama.context_length"], 131072)
        self.assertIn(f"num_ctx {engine.ctx}", show["parameters"])
        health = json.loads(self.request("GET", "/health")[2])
        self.assertEqual(health["version"], json.loads(self.request("GET", "/api/version")[2])["version"])

    def test_chatml_qwen_name_tag_calls_reach_ollama_stream_and_json(self):
        engine = self.start(dialect="chatml_qwen", template="<tool_call>")
        output = ("Looking.<tool_call>\n<function=weather>\n<parameter=city>\nMontréal\n</parameter>\n"
                  "</function>\n</tool_call>").encode()

        def generate(ids, limit, stops, on_token, on_flush=None, **kwargs):
            for tid in output:
                on_token(tid)
                if on_flush:
                    on_flush()
            return len(output), "stop"

        engine.generate_with_reason = generate
        tools = [{"type": "function", "function": {
            "name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, _, raw = self.request("POST", "/api/chat", {
                    "model": "fixture", "messages": QUESTION, "tools": tools, "stream": stream})
                self.assertEqual(status, 200, raw)
                rows = [json.loads(line) for line in raw.splitlines()] if stream else [json.loads(raw)]
                self.assertEqual("".join(r["message"]["content"] for r in rows).strip(), "Looking.")
                self.assertTrue(rows[-1]["done"])
                self.assertEqual(rows[-1]["done_reason"], "stop")
                call, = rows[-1]["message"]["tool_calls"]
                self.assertEqual(call, {"function": {"name": "weather", "arguments": {"city": "Montréal"}}})
                self.assertFalse(any("tool_calls" in r["message"] for r in rows[:-1]))


# Inherited tests already run in test_ollama_compat; keep only the new ones here.
for _name in [n for n in vars(test_ollama_compat.OllamaCompatTests) if n.startswith("test_")]:
    setattr(OllamaDiscoveryHttpTest, _name, None)


if __name__ == "__main__":
    unittest.main()
