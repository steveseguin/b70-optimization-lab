"""Image request-to-wire contract exercised entirely with a synthetic worker."""
import base64
from collections import deque
import io
import json
import os
from pathlib import Path
import shlex
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import audio_helper_server as asr_helper
    from . import universal_server as server
else:
    import audio_helper_server as asr_helper
    import universal_server as server


PIXELS = bytes((255, 0, 0, 0, 123, 255))
PPM = b"P6\n2 1\n255\n" + PIXELS
DATA_URL = "data:image/x-portable-pixmap;base64," + base64.b64encode(PPM).decode()


class ByteTokenizer:
    def encode(self, text, parse_special=True):
        return list(text.encode())

    def piece_bytes(self, tid):
        return bytes([tid]) if 0 <= tid <= 255 else b""


class ImagePipe(server.EngineWorker):
    arch, ctx, eos_id = "qwen2", 8192, -1

    def __init__(self, caps, vision="", reject=False):
        self.capabilities, self.vision, self.reject = caps, vision, reject
        self.lock = threading.Lock()
        self.pending, self.images, self.prompts = deque(), [], []

    def _write_all(self, wire):
        if wire.startswith(b"I "):
            _, key, w, h, filename = wire.decode().split()
            path = Path(filename)
            self.images.append((w, h, path, path.read_bytes()))
            first = 9000 + 2 * len(self.images)
            reply = b"@@ERR no_vision" if self.reject else f"@@IMG {key} 2 {first} 0.001".encode()
            self.pending.append(reply)
        else:
            reset, prefill, generate = wire.decode().splitlines()
            assert reset == "R" and prefill.startswith("F ") and generate.startswith("G ")
            self.prompts.append(list(map(int, prefill.split()[1:])))
            self.pending.extend((b"@@OK", b"@@FED"))

    def _readline_bytes(self):
        return self.pending.popleft()

    def _read_lines_batch(self):
        return [b"@@TOK 65", b"@@DONE"]


class VisionRoutingTest(unittest.TestCase):
    def post(self, engine, parts):
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", engine, None)])
        handler = server.make_http_handler(pool, ByteTokenizer(), "test", "renamed-model", ["0"], 0)
        request = handler.__new__(handler)
        payload = {"max_tokens": 1, "messages": [{"role": "user", "content": parts}]}
        raw = json.dumps(payload).encode()
        request.path, request.rfile, request.wfile = "/v1/chat/completions", io.BytesIO(raw), io.BytesIO()
        request.headers = {"Content-Length": str(len(raw))}
        request.send_response, request.send_header, request.end_headers = Mock(), Mock(), Mock()
        request.do_POST()
        return request.send_response.call_args.args[0], json.loads(request.wfile.getvalue())

    def image(self, url=DATA_URL):
        return {"type": "image_url", "image_url": {"url": url}}

    def test_capable_non_inkling_worker_splices_two_images_in_order(self):
        engine = ImagePipe({"vision": "1"})
        parts = [{"type": "text", "text": "A"}, self.image(), {"type": "text", "text": "B"},
                 self.image(), {"type": "text", "text": "C"}]
        status, body = self.post(engine, parts)
        self.assertEqual(status, 200, body)
        expected = [65, 9002, 9003, 66, 9004, 9005, 67]
        prompt = engine.prompts[0]
        self.assertTrue(any(prompt[i:i + len(expected)] == expected for i in range(len(prompt))))
        for w, h, path, pixels in engine.images:
            self.assertEqual((w, h, pixels), ("2", "1", PIXELS))
            self.assertFalse(path.exists())

    def test_capability_overrides_projector_argument(self):
        for caps, projector, status in [({"vision": "0"}, "old.gguf", 400), ({}, "", 400),
                                        ({"g2": "1"}, "old.gguf", 200)]:
            with self.subTest(caps=caps, projector=projector):
                engine = ImagePipe(caps, projector)
                code, body = self.post(engine, [self.image()])
                self.assertEqual(code, status, body)
                self.assertEqual(bool(engine.images), status == 200)
                self.assertEqual(bool(engine.prompts), status == 200)

    def test_rejected_image_cleans_up_file_and_returns_400(self):
        engine = ImagePipe({"vision": "1"}, reject=True)
        code, body = self.post(engine, [self.image()])
        self.assertEqual(code, 400, body)
        self.assertFalse(engine.images[0][2].exists())
        self.assertEqual(engine.prompts, [])

    def test_bad_base64_has_no_engine_side_effects(self):
        engine = ImagePipe({"vision": "1"})
        status, body = self.post(engine, [self.image("data:image/png;base64,**")])
        self.assertEqual(status, 400, body)
        self.assertFalse(engine.images or engine.prompts)

    def test_ppm_works_without_pillow_and_unknown_formats_have_a_client_error(self):
        with patch.dict(sys.modules, {"PIL": None}):
            self.assertEqual(server._read_image(DATA_URL), (2, 1, PIXELS))
            with self.assertRaisesRegex(server.ChatRequestError, "Pillow"):
                server._read_image("data:image/png;base64,AAAA")

    def test_png_grayscale_decodes_to_three_channels(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("PNG decoding uses the optional Pillow package")
        with io.BytesIO() as buf:
            Image.new("L", (1, 1), 123).save(buf, "PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        self.assertEqual(server._read_image(url), (1, 1, b"{{{"))

    def test_local_images_require_safe_directory_open(self):
        with patch.object(os, "supports_dir_fd", set()), patch.object(Path, "resolve") as resolve:
            for url in ("test.ppm", "file:///test.ppm"):
                with self.subTest(url=url), self.assertRaisesRegex(server.ChatRequestError, "Local image files are unsupported"):
                    server._read_image(url)
            resolve.assert_not_called()

    def test_local_file_and_http_url_decode_to_same_rgb(self):
        if server._supports_local_image_open():
            self._check_local_image_root()
        else:
            with self.assertRaisesRegex(server.ChatRequestError, "Local image files are unsupported"):
                server._read_image("test.ppm")
        self._check_http_image()

    def _check_local_image_root(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"ARCANE_IMAGE_ROOT": root}):
            source = Path(root) / "test.ppm"
            source.write_bytes(PPM)
            self.assertEqual(server._read_image("test.ppm"), (2, 1, PIXELS))
            self.assertEqual(server._read_image(source.as_uri()), (2, 1, PIXELS))
            (source.parent / "escape.ppm").symlink_to(source.parent.parent / "outside.ppm")
            for name in ("../outside.ppm", "escape.ppm"):
                with self.subTest(name=name), self.assertRaisesRegex(server.ChatRequestError, "ARCANE_IMAGE_ROOT"):
                    server._read_image(name)

    def _check_http_image(self):
        address = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))
        with (patch.object(server.socket, "getaddrinfo", return_value=[address]) as dns,
              patch.object(server.socket, "socket") as conn_socket,
              patch.object(server.http.client, "HTTPConnection") as http):
            response = http.return_value.getresponse.return_value.__enter__.return_value
            response.status, response.read.return_value = 200, PPM
            self.assertEqual(server._read_image("http://example.test/x.ppm"), (2, 1, PIXELS))
            dns.assert_called_once()
            conn_socket.return_value.connect.assert_called_once_with(address[-1])
            self.assertIs(http.return_value.sock, conn_socket.return_value)

    def test_private_image_hosts_and_redirects_are_rejected_before_connect(self):
        def addresses(ip):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 80))]
        for ip in ("127.0.0.1", "10.23.4.2", "169.254.169.254"):
            with (self.subTest(ip=ip), patch.object(server.socket, "getaddrinfo", return_value=addresses(ip)),
                  patch.object(server.socket, "socket") as conn_socket,
                  self.assertRaisesRegex(server.ChatRequestError, "public Internet")):
                try:
                    server._read_image("http://internal.test/secret")
                finally:
                    conn_socket.assert_not_called()
        with (patch.object(server.socket, "getaddrinfo", side_effect=[addresses("1.1.1.1"), addresses("10.0.0.1")]),
              patch.object(server.socket, "socket") as conn_socket,
              patch.object(server.http.client, "HTTPConnection") as http):
            response = http.return_value.getresponse.return_value.__enter__.return_value
            response.status, response.getheader.return_value = 302, "http://internal.test/secret"
            with self.assertRaisesRegex(server.ChatRequestError, "public Internet"):
                server._read_image("http://public.test/image")
            conn_socket.assert_called_once()

    def test_inkling_picture_part_uses_native_content_image_marker(self):
        engine = ImagePipe({"vision": "1"})
        engine.arch = "inkling2"
        status, body = self.post(engine, [self.image()])
        self.assertEqual(status, 200, body)
        prefix = list(b"<|message_user|><|content_image|>")
        i = engine.prompts[0].index(9002)
        self.assertEqual(engine.prompts[0][i - len(prefix):i], prefix)

    def test_native_template_splices_across_bpe_boundary_with_split_utf8(self):
        tok = ByteTokenizer()
        raw = {301: b"", 302: b"\xc3", 303: b"\xa9\x00pid", 304: b"\x00!", 305: b""}
        tok.piece_bytes = raw.__getitem__
        ids = [301, 302, 303, 304, 305]
        replacement = server._splice_native_markers(tok, ids, None, {"\x00pid\x00": "picture"}, lambda _: [9001])
        self.assertEqual(replacement, [301, *"é".encode(), 9001, ord("!"), 305])


def ppm_url(width, height, fill=(10, 20, 30)):
    data = f"P6\n{width} {height}\n255\n".encode() + bytes(fill) * (width * height)
    return "data:image/x-portable-pixmap;base64," + base64.b64encode(data).decode()


class MultimodalApiTest(unittest.TestCase):
    """Wave-16N Track B: detail, Anthropic /v1/messages, Ollama /api/generate, helpers, audio and video."""

    def handler(self, engine, **kwargs):
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", engine, None)])
        return pool, server.make_http_handler(pool, ByteTokenizer(), "test", "renamed-model", ["0"], 0, **kwargs)

    def raw_post(self, engine, path, payload, **kwargs):
        _, handler = self.handler(engine, **kwargs)
        request = handler.__new__(handler)
        raw = json.dumps(payload).encode()
        request.path, request.rfile, request.wfile = path, io.BytesIO(raw), io.BytesIO()
        request.headers = {"Content-Length": str(len(raw))}
        request.send_response, request.send_header, request.end_headers = Mock(), Mock(), Mock()
        request.do_POST()
        return request.send_response.call_args.args[0], request.wfile.getvalue()

    def post(self, engine, path, payload, **kwargs):
        status, raw = self.raw_post(engine, path, payload, **kwargs)
        return status, json.loads(raw)

    def chat(self, engine, parts, **kwargs):
        payload = {"max_tokens": 1, "messages": [{"role": "user", "content": parts}]}
        return self.post(engine, "/v1/chat/completions", payload, **kwargs)

    @staticmethod
    def prompt_text(engine):
        return bytes(t for t in engine.prompts[0] if t < 256).decode("utf-8", errors="replace")

    # -- image_url.detail ---------------------------------------------------------------------------
    def test_detail_caps_longest_side_without_pillow(self):
        with patch.dict(sys.modules, {"PIL": None}):
            url = ppm_url(1024, 10)
            self.assertEqual(server._read_image(server._ImageSource(url, "low"))[:2], (512, 5))
            self.assertEqual(server._read_image(server._ImageSource(url, "high"))[:2], (1024, 10))
            self.assertEqual(server._read_image(url)[:2], (1024, 10))
            wide = ppm_url(2000, 4)
            self.assertEqual(server._read_image(server._ImageSource(wide, "auto"))[:2], (1920, 4))
            width, height, pixels = server._read_image(server._ImageSource(url, "low"))
            self.assertEqual(len(pixels), width * height * 3)
            self.assertEqual(pixels[:3], bytes((10, 20, 30)))

    def test_detail_reaches_the_engine_and_invalid_detail_is_400(self):
        engine = ImagePipe({"vision": "1"})
        part = {"type": "image_url", "image_url": {"url": ppm_url(1024, 8), "detail": "low"}}
        status, body = self.chat(engine, [part])
        self.assertEqual(status, 200, body)
        self.assertEqual(engine.images[0][:2], ("512", "4"))
        engine = ImagePipe({"vision": "1"})
        part = {"type": "image_url", "image_url": {"url": DATA_URL, "detail": "ultra"}}
        status, body = self.chat(engine, [part])
        self.assertEqual(status, 400, body)
        self.assertIn("detail", body["error"]["message"])
        self.assertFalse(engine.images or engine.prompts)

    # -- pre-lock parallel decode and /dev/shm handoff ------------------------------------------------
    def test_images_decode_in_parallel_before_the_image_lock(self):
        engine = ImagePipe({"vision": "1"})
        pool, handler = self.handler(engine)
        replica = pool.replicas[0]
        real = server._read_image
        threads, locked = set(), []

        def read(url, *args):
            threads.add(threading.get_ident())
            locked.append(replica.image_lock.locked())
            return real(url, *args)

        request = handler.__new__(handler)
        payload = {"max_tokens": 1, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": ppm_url(3, 2, (i, i, i))}} for i in range(3)]}]}
        raw = json.dumps(payload).encode()
        request.path, request.rfile, request.wfile = "/v1/chat/completions", io.BytesIO(raw), io.BytesIO()
        request.headers = {"Content-Length": str(len(raw))}
        request.send_response, request.send_header, request.end_headers = Mock(), Mock(), Mock()
        with patch.object(server, "_read_image", side_effect=read):
            request.do_POST()
        self.assertEqual(request.send_response.call_args.args[0], 200)
        self.assertEqual(locked, [False, False, False])
        self.assertNotIn(threading.get_ident(), threads)
        # Images keep request order after the concurrent decode.
        self.assertEqual([img[3][:3] for img in engine.images], [bytes((i, i, i)) for i in range(3)])
        for *_, path, _pixels in engine.images:
            self.assertEqual(str(path.parent), server._rgb_staging_dir())
            self.assertFalse(path.exists())

    def test_rgb_staging_prefers_dev_shm_and_falls_back(self):
        with patch.object(server.os.path, "isdir", return_value=True), \
                patch.object(server.os, "access", return_value=True):
            self.assertEqual(server._rgb_staging_dir(), "/dev/shm")
        with patch.object(server.os, "access", return_value=False):
            self.assertEqual(server._rgb_staging_dir(), tempfile.gettempdir())

    # -- Anthropic /v1/messages -----------------------------------------------------------------------
    def anthropic_payload(self, **extra):
        ppm_b64 = base64.b64encode(PPM).decode()
        return {"model": "claude-anything", "max_tokens": 1, "system": [{"type": "text", "text": "Be brief."}],
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "What is this?"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/x-portable-pixmap",
                                                 "data": ppm_b64}}]}], **extra}

    def test_anthropic_messages_json_with_image(self):
        engine = ImagePipe({"vision": "1"})
        status, body = self.post(engine, "/v1/messages", self.anthropic_payload())
        self.assertEqual(status, 200, body)
        self.assertEqual(body["type"], "message")
        self.assertEqual(body["role"], "assistant")
        self.assertTrue(body["id"].startswith("msg_"))
        self.assertEqual(body["content"], [{"type": "text", "text": "A"}])
        self.assertEqual(body["stop_reason"], "max_tokens")
        self.assertEqual(body["usage"]["output_tokens"], 1)
        self.assertEqual(body["usage"]["input_tokens"], len(engine.prompts[0]))
        self.assertEqual(engine.images[0][3], PIXELS)
        self.assertIn("Be brief.", self.prompt_text(engine))

    def test_anthropic_messages_sse_event_sequence(self):
        engine = ImagePipe({"vision": "1"})
        status, raw = self.raw_post(engine, "/v1/messages?beta=true", self.anthropic_payload(stream=True))
        self.assertEqual(status, 200)
        events = []
        for frame in raw.decode().strip().split("\n\n"):
            name_line, data_line = frame.split("\n")
            self.assertTrue(name_line.startswith("event: "))
            data = json.loads(data_line[len("data: "):])
            self.assertEqual(data["type"], name_line[len("event: "):])
            events.append(data)
        self.assertEqual([e["type"] for e in events], [
            "message_start", "content_block_start", "content_block_delta", "content_block_stop",
            "message_delta", "message_stop"])
        self.assertEqual(events[2]["delta"], {"type": "text_delta", "text": "A"})
        self.assertEqual(events[4]["delta"]["stop_reason"], "max_tokens")
        self.assertEqual(events[4]["usage"]["output_tokens"], 1)

    def test_anthropic_errors_use_anthropic_shape(self):
        engine = ImagePipe({"vision": "1"})
        status, body = self.post(engine, "/v1/messages", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 400)
        self.assertEqual(body["type"], "error")
        self.assertEqual(body["error"]["type"], "invalid_request_error")
        self.assertIn("max_tokens", body["error"]["message"])
        engine = ImagePipe({"vision": "0"})
        status, body = self.post(engine, "/v1/messages", self.anthropic_payload())
        self.assertEqual(status, 400)
        self.assertIn("--vision-helper", body["error"]["message"])

    def test_anthropic_request_maps_tools_history_and_sampling(self):
        req = server._anthropic_chat_request({
            "model": "m", "max_tokens": 64, "system": "sys", "temperature": 0.2, "top_p": 0.9, "top_k": 5,
            "stop_sequences": ["END"], "thinking": {"type": "enabled", "budget_tokens": 1024},
            "tools": [{"name": "get_weather", "description": "Weather", "input_schema": {
                "type": "object", "properties": {"city": {"type": "string"}}}}],
            "tool_choice": {"type": "tool", "name": "get_weather"},
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "need tool"},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "Sunny"}]},
                    {"type": "text", "text": "Thanks"},
                    {"type": "image", "source": {"type": "url", "url": "https://example.test/x.png"}}]},
            ]})
        self.assertEqual((req["max_tokens"], req["temperature"], req["top_p"], req["top_k"]), (64, 0.2, 0.9, 5))
        self.assertEqual(req["stop"], ["END"])
        self.assertTrue(req["enable_thinking"])
        self.assertEqual(req["tools"][0]["function"]["parameters"]["properties"], {"city": {"type": "string"}})
        self.assertEqual(req["tool_choice"], {"type": "function", "function": {"name": "get_weather"}})
        messages = req["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "sys"})
        self.assertEqual(messages[2]["tool_calls"][0]["function"],
                         {"name": "get_weather", "arguments": '{"city":"Paris"}'})
        self.assertEqual(messages[2]["reasoning_content"], "need tool")
        self.assertEqual(messages[3], {"role": "tool", "tool_call_id": "toolu_1", "content": "Sunny"})
        self.assertEqual(messages[4]["content"][1],
                         {"type": "image_url", "image_url": {"url": "https://example.test/x.png"}})
        for bad in ({"max_tokens": 0, "messages": [{"role": "user", "content": "x"}]},
                    {"max_tokens": 1, "messages": []},
                    {"max_tokens": 1, "messages": [{"role": "user", "content": [{"type": "document"}]}]},
                    {"max_tokens": 1, "messages": [{"role": "user", "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "text/plain", "data": ""}}]}]}):
            with self.subTest(bad=bad), self.assertRaises(server.ChatRequestError):
                server._anthropic_chat_request(bad)

    def test_anthropic_response_maps_thinking_and_tool_calls(self):
        msg = {"reasoning_content": "hmm", "content": "ok", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}]}
        body = server._anthropic_message("msg_1", "m", msg, "tool_calls", {"prompt_tokens": 3, "completion_tokens": 4})
        self.assertEqual([b["type"] for b in body["content"]], ["thinking", "text", "tool_use"])
        self.assertEqual(body["content"][2]["input"], {"a": 1})
        self.assertEqual(body["stop_reason"], "tool_use")
        out = []
        stream = server._AnthropicStream(out.append, "msg_1", "m", 3)
        stream.thinking("t")
        stream.text("x")
        stream.tool_calls(msg["tool_calls"])
        stream.finish("tool_calls", 4)
        kinds = [json.loads(f.decode().split("data: ", 1)[1]) for f in out]
        self.assertEqual([k["type"] for k in kinds], [
            "content_block_start", "content_block_delta", "content_block_stop",
            "content_block_start", "content_block_delta", "content_block_stop",
            "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"])
        self.assertEqual(kinds[7]["delta"], {"type": "input_json_delta", "partial_json": '{"a": 1}'})
        self.assertEqual([k["index"] for k in kinds[:9]], [0, 0, 0, 1, 1, 1, 2, 2, 2])

    # -- Ollama /api/generate and MIME sniffing -------------------------------------------------------
    def test_ollama_generate_with_images(self):
        engine = ImagePipe({"vision": "1"})
        payload = {"model": "renamed-model", "prompt": "Describe", "system": "S", "stream": False,
                   "images": [base64.b64encode(PPM).decode()], "options": {"num_predict": 1}}
        status, body = self.post(engine, "/api/generate", payload)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["response"], "A")
        self.assertTrue(body["done"])
        self.assertNotIn("message", body)
        self.assertEqual(engine.images[0][3], PIXELS)
        status, body = self.post(ImagePipe({"vision": "1"}), "/api/generate",
                                 {"model": "renamed-model", "prompt": "x", "raw": True})
        self.assertEqual(status, 400, body)

    def test_ollama_image_mime_is_sniffed_from_magic_bytes(self):
        for raw, mime in ((b"\x89PNG\r\n\x1a\n" + b"\0" * 8, "image/png"), (b"\xff\xd8\xff\xe0" + b"\0" * 8, "image/jpeg"),
                          (b"RIFF\0\0\0\0WEBPVP8 ", "image/webp"), (b"GIF89a" + b"\0" * 6, "image/gif"),
                          (PPM, "image/x-portable-pixmap"), (b"\0" * 12, "image/unknown")):
            with self.subTest(mime=mime):
                self.assertEqual(server._sniff_image_mime(base64.b64encode(raw).decode()), mime)
        req = server._ollama_chat_request({"messages": [
            {"role": "user", "content": "x", "images": [base64.b64encode(PPM).decode()]}]})
        url = req["messages"][0]["content"][0]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/x-portable-pixmap;base64,"))
        with patch.dict(sys.modules, {"PIL": None}):
            self.assertEqual(server._read_image(url), (2, 1, PIXELS))

    # -- --vision-helper sidecar -------------------------------------------------------------------------
    def test_vision_helper_splices_ocr_for_text_only_primary_and_caches_by_sha256(self):
        helper = server.VisionHelper("http://127.0.0.1:9", mode="ui")
        query = Mock(return_value="Sign in [120, 40]")
        image = {"type": "image_url", "image_url": {"url": DATA_URL}}
        with patch.object(helper, "_query", query):
            for _ in range(2):
                engine = ImagePipe({"vision": "0"})
                status, body = self.chat(engine, [{"type": "text", "text": "Click"}, image, image],
                                         vision_helper=helper)
                self.assertEqual(status, 200, body)
                self.assertEqual(engine.images, [])
                text = self.prompt_text(engine)
                self.assertIn("[Image 1 (2x1) — Vision Helper OCR & UI Layout]\nSign in [120, 40]\n[/Image 1]", text)
                self.assertIn("[/Image 2]", text)
        query.assert_called_once_with(2, 1, PIXELS, "ui")
        self.assertEqual((helper.misses, helper.hits), (1, 2))  # in-request duplicates share one query
        # A different detail is a different cache key.
        low = {"type": "image_url", "image_url": {"url": DATA_URL, "detail": "low"}}
        with patch.object(helper, "_query", query):
            self.chat(ImagePipe({"vision": "0"}), [low], vision_helper=helper)
        self.assertEqual(query.call_count, 2)

    def test_vision_capable_primary_ignores_helper(self):
        helper = server.VisionHelper("http://127.0.0.1:9")
        engine = ImagePipe({"vision": "1"})
        with patch.object(helper, "_query") as query:
            status, body = self.chat(engine, [self.image_part()], vision_helper=helper)
        self.assertEqual(status, 200, body)
        query.assert_not_called()
        self.assertEqual(len(engine.images), 1)

    @staticmethod
    def image_part():
        return {"type": "image_url", "image_url": {"url": DATA_URL}}

    def test_vision_helper_http_query_is_openai_compatible(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        seen = []

        class Fake(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                raw = json.dumps({"choices": [{"message": {"role": "assistant", "content": " OCR text "}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            helper = server.VisionHelper(f"http://127.0.0.1:{srv.server_port}", mode="auto")
            self.assertEqual(helper._query(2, 1, PIXELS, "auto"), "OCR text")
        finally:
            srv.shutdown()
            srv.server_close()
        path, payload = seen[0]
        self.assertEqual(path, "/v1/chat/completions")
        content = payload["messages"][0]["content"]
        self.assertIn("[x, y]", content[0]["text"])
        self.assertIn("2x1", content[0]["text"])
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/"))

    def test_managed_helper_is_reaped_on_startup_failure_and_close(self):
        with tempfile.TemporaryDirectory() as root:
            model, mmproj = Path(root, "m.gguf"), Path(root, "mmproj.gguf")
            model.write_bytes(b"x")
            mmproj.write_bytes(b"x")
            spec = f"{model}::{mmproj}"
            # 1. Exits during startup.
            dead = Mock()
            dead.poll.return_value = 3
            dead.returncode = 3
            with self.assertRaisesRegex(RuntimeError, "exited"):
                server.VisionHelper.managed(spec, 5, "auto", engine_bin="eng", popen=Mock(return_value=dead))
            dead.terminate.assert_not_called()
            # 2. Never becomes ready: terminated gracefully, never killed.
            hung = Mock()
            hung.poll.return_value = None
            popen = Mock(return_value=hung)
            with patch.object(server, "_helper_opener") as opener:
                opener.return_value.open.side_effect = OSError("refused")
                with self.assertRaisesRegex(RuntimeError, "ready"):
                    server.VisionHelper.managed(spec, 5, "ocr", engine_bin="eng", start_timeout=0.05, popen=popen)
            hung.terminate.assert_called_once()
            hung.wait.assert_called_once_with(timeout=60)
            hung.kill.assert_not_called()
            cmd, env = popen.call_args.args[0], popen.call_args.kwargs["env"]
            self.assertEqual(cmd[cmd.index("--card") + 1], "5")
            self.assertEqual(cmd[cmd.index("--vision") + 1], str(mmproj.resolve()))
            self.assertEqual(env["B70_QWEN35_VISION_MAX_TOKENS"], "2048")
            # 3. Ready, then close() reaps exactly once.
            live = Mock()
            live.poll.return_value = None
            with patch.object(server.VisionHelper, "wait_ready"):
                helper = server.VisionHelper.managed(spec, 4, "ui", engine_bin="eng", popen=Mock(return_value=live))
            helper.close()
            helper.close()
            live.terminate.assert_called_once()
            with self.assertRaisesRegex(ValueError, "not found"):
                server.resolve_helper_spec(f"{model}::{root}/missing.gguf")

    def test_default_helper_card_skips_primary_cards(self):
        with patch.dict(os.environ, {"ARCANE_B70_CARD_COUNT": "6"}):
            self.assertEqual(server.default_helper_card(["0"]), 1)
            self.assertEqual(server.default_helper_card(["0,1", "2,3"]), 4)
            with self.assertRaises(ValueError):
                server.default_helper_card(["0,1,2", "3,4,5"])

    # -- input_audio ----------------------------------------------------------------------------------
    def audio_part(self, fmt="wav", data=b"RIFF\0\0\0\0WAVEfmt "):
        return {"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode(), "format": fmt}}

    def test_input_audio_without_helper_is_a_400_not_a_silent_drop(self):
        engine = ImagePipe({"vision": "1"})
        status, body = self.chat(engine, [{"type": "text", "text": "hi"}, self.audio_part()])
        self.assertEqual(status, 400)
        self.assertIn("Audio input requires --audio-helper", body["error"]["message"])
        self.assertEqual(engine.prompts, [])

    def test_input_audio_routes_to_audio_helper(self):
        engine = ImagePipe({"vision": "0"})
        with patch.object(server, "_audio_helper_transcribe", return_value="hello there") as transcribe:
            status, body = self.chat(engine, [self.audio_part()], audio_helper="http://127.0.0.1:9")
        self.assertEqual(status, 200, body)
        self.assertIn("[Audio Transcript]: hello there", self.prompt_text(engine))
        self.assertEqual(transcribe.call_args.args[2], "wav")
        for part in (self.audio_part("aac"), self.audio_part("flac", b"RIFF0000WAVE")):
            with self.subTest(part=part["input_audio"]["format"]):
                status, body = self.chat(ImagePipe({"vision": "0"}), [part], audio_helper="http://127.0.0.1:9")
                self.assertEqual(status, 400, body)

    # -- video ------------------------------------------------------------------------------------------
    def test_video_frame_list_is_uniformly_sampled_into_ordered_images(self):
        engine = ImagePipe({"vision": "1"})
        frames = [ppm_url(1, 1, (i, i, i)) for i in range(5)]
        with patch.dict(os.environ, {"ARCANE_VIDEO_MAX_FRAMES": "2"}):
            status, body = self.chat(engine, [{"type": "video", "video": frames}])
        self.assertEqual(status, 200, body)
        self.assertEqual([img[3] for img in engine.images], [bytes((1, 1, 1)), bytes((3, 3, 3))])
        text = self.prompt_text(engine)
        self.assertLess(text.index("[Frame 1/2]"), text.index("[Frame 2/2]"))

    def test_video_file_without_ffmpeg_is_a_clear_400(self):
        engine = ImagePipe({"vision": "1"})
        part = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}
        with patch("shutil.which", return_value=None):
            status, body = self.chat(engine, [part])
        self.assertEqual(status, 400)
        self.assertIn("ffmpeg", body["error"]["message"])
        status, body = self.chat(engine, [{"type": "video_url", "video_url": {"url": "clip.txt"}}])
        self.assertEqual(status, 400)
        self.assertIn("Unsupported video format", body["error"]["message"])


# -- Wave-16Q Track B: native V video, audio_url, WAV normalization, audio cache, managed helpers -------------
VSTART, VEND = 1000, 1001


class SpecialTokenizer(ByteTokenizer):
    """Byte tokenizer with single-ID Qwen vision delimiters."""

    def encode(self, text, parse_special=True):
        if parse_special and text == "<|vision_start|>":
            return [VSTART]
        if parse_special and text == "<|vision_end|>":
            return [VEND]
        return list(text.encode())


class VideoPipe(ImagePipe):
    arch = "qwen35"
    # Health-only fields of a ready single-slot worker.
    slots, tp, ready, kv, mode, mtp, mtp_adaptive, mtp_tau, mtp_tau_cum = 1, 1, True, "f16", "lossless", 0, False, None, None
    spec_kind = dflash_spec = observed_spec_kind = observed_spec_depth = None
    draft = ""

    def __init__(self, caps, **kwargs):
        super().__init__(caps, **kwargs)
        self.videos = []

    def _write_all(self, wire):
        if wire.startswith(b"V "):
            _, key, n, w, h, filename = wire.decode().split()
            path = Path(filename)
            self.videos.append((int(n), int(w), int(h), path, path.read_bytes()))
            reply = b"@@ERR video_rejected" if self.reject else f"@@IMG {key} 3 9100 0.002".encode()
            self.pending.append(reply)
            return
        super()._write_all(wire)


def wav_bytes(rate=16000, channels=1, width=2, frames=160):
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(bytes(range(256)) * (frames * channels * width // 256) + b"\0" * (frames * channels * width % 256))
    return buf.getvalue()


def has_ffmpeg():
    import shutil

    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


class NativeVideoAudioTest(unittest.TestCase):
    def handler(self, engine, tok=None, **kwargs):
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", engine, None)])
        return server.make_http_handler(pool, tok or SpecialTokenizer(), "test", "renamed-model", ["0"], 0, **kwargs)

    def chat(self, engine, parts, **kwargs):
        handler = self.handler(engine, **kwargs)
        request = handler.__new__(handler)
        raw = json.dumps({"max_tokens": 1, "messages": [{"role": "user", "content": parts}]}).encode()
        request.path, request.rfile, request.wfile = "/v1/chat/completions", io.BytesIO(raw), io.BytesIO()
        request.headers = {"Content-Length": str(len(raw))}
        request.send_response, request.send_header, request.end_headers = Mock(), Mock(), Mock()
        request.do_POST()
        return request.send_response.call_args.args[0], json.loads(request.wfile.getvalue())

    def health(self, engine, **kwargs):
        handler = self.handler(engine, **kwargs)
        request = handler.__new__(handler)
        request.path, request.rfile, request.wfile = "/health", io.BytesIO(), io.BytesIO()
        request.headers = {}
        request.send_response, request.send_header, request.end_headers = Mock(), Mock(), Mock()
        request.do_GET()
        return json.loads(request.wfile.getvalue())

    @staticmethod
    def text(engine):
        return bytes(t for t in engine.prompts[0] if t < 256).decode("utf-8", errors="replace")

    def frames(self):
        return [ppm_url(2, 2, (10, 20, 30)), ppm_url(2, 2, (40, 50, 60)), ppm_url(4, 4, (70, 80, 90))]

    # -- native V routing -------------------------------------------------------------------------------
    def test_video_cap_routes_one_native_V_block_with_uniform_frames(self):
        engine = VideoPipe({"vision": "1", "video": "1"})
        status, body = self.chat(engine, [{"type": "text", "text": "what moves?"},
                                          {"type": "video_url", "video_url": {"frames": self.frames()}}])
        self.assertEqual(status, 200, body)
        self.assertEqual(engine.images, [], "a native video must not fall back to per-frame I commands")
        self.assertEqual(len(engine.videos), 1)
        n, w, h, path, rgb = engine.videos[0]
        self.assertEqual((n, w, h), (3, 2, 2))
        self.assertEqual(len(rgb), n * w * h * 3)
        self.assertEqual(rgb[:12], bytes((10, 20, 30)) * 4)
        self.assertEqual(rgb[24:], bytes((70, 80, 90)) * 4, "a 4x4 frame is resized to the first frame's 2x2")
        self.assertFalse(path.exists(), "the concatenated RGB staging file is unlinked")
        prompt = engine.prompts[0]
        block = [VSTART, 9100, 9101, 9102, VEND]
        hits = [i for i in range(len(prompt)) if prompt[i:i + 5] == block]
        self.assertEqual(len(hits), 1, "exactly one <|vision_start|> ... <|vision_end|> block")
        self.assertEqual(prompt.count(VSTART), 1)
        self.assertNotIn("[Frame", self.text(engine))

    def test_video0_and_env_opt_out_keep_the_frame_burst(self):
        for caps, env in (({"vision": "1", "video": "0"}, {}), ({"vision": "1"}, {}),
                          ({"vision": "1", "video": "1"}, {"ARCANE_VIDEO_NATIVE": "0"})):
            with self.subTest(caps=caps, env=env), patch.dict(os.environ, env):
                engine = VideoPipe(caps)
                status, body = self.chat(engine, [{"type": "video", "video": self.frames()}])
                self.assertEqual(status, 200, body)
                self.assertEqual(engine.videos, [])
                self.assertEqual(len(engine.images), 3)
                self.assertEqual(engine.prompts[0].count(VSTART), 3)
                text = self.text(engine)
                self.assertLess(text.index("[Frame 1/3]"), text.index("[Frame 3/3]"))

    def test_native_video_rejection_is_a_400_and_cleans_up(self):
        engine = VideoPipe({"vision": "1", "video": "1"}, reject=True)
        status, body = self.chat(engine, [{"type": "video", "video": self.frames()}])
        self.assertEqual(status, 400)
        self.assertIn("Video encoder rejected", body["error"]["message"])
        self.assertFalse(engine.videos[0][3].exists())
        self.assertEqual(engine.prompts, [])

    def test_health_reports_native_video_and_capability(self):
        self.assertTrue(self.health(VideoPipe({"vision": "1", "video": "1"}))["native_video"])
        self.assertFalse(self.health(VideoPipe({"vision": "1", "video": "0"}))["native_video"])
        self.assertFalse(self.health(VideoPipe({"vision": "1"}))["native_video"])
        with patch.dict(os.environ, {"ARCANE_VIDEO_NATIVE": "0"}):
            self.assertFalse(self.health(VideoPipe({"vision": "1", "video": "1"}))["native_video"])
        self.assertEqual(server._health_capabilities({"video": "1"})["video"], True)
        self.assertNotIn("video", server._health_capabilities({"vision": "1"}))

    def test_uniform_video_retains_rgb_order_without_resize(self):
        frames = [bytes((i, i + 1, i + 2)) * 4 for i in (1, 8, 20)]
        with patch.object(server, "_resize_rgb", side_effect=AssertionError("unexpected resize")):
            video = server._uniform_video([(2, 2, frame) for frame in frames])
        self.assertEqual(video, (3, 2, 2, frames[0] + frames[1] + frames[2]))
        self.assertIsInstance(video[3], bytes)

    def test_uniform_video_resize_without_pillow(self):
        red, blue = bytes((255, 0, 0)), bytes((0, 0, 255))
        with patch.dict(sys.modules, {"PIL": None}):
            video = server._uniform_video([(2, 1, red * 2), (4, 2, blue * 8)])
        self.assertEqual(tuple(video[:3]), (2, 2, 1))
        self.assertEqual(video[3], red * 2 + blue * 2)
        with self.assertRaises(server.ChatRequestError):
            server._uniform_video([])

    def test_video_audio_prepends_soundtrack_transcript_before_the_visual_block(self):
        helper = server.AudioHelper("http", "http://127.0.0.1:9")
        part = {"type": "video_url", "video_url": {"url": "clip.mp4"}}
        frames = [(ppm_url(2, 2), 0.25), (ppm_url(2, 2, (1, 2, 3)), 0.75)]
        with patch.object(server, "_read_video_bytes", return_value=(b"mp4", ".mp4")), \
                patch.object(server, "_extract_video_frames", return_value=frames), \
                patch.object(server, "_extract_video_audio", return_value=wav_bytes()) as soundtrack, \
                patch.object(server, "_audio_helper_transcribe", return_value="beep at step two") as transcribe:
            engine = VideoPipe({"vision": "1", "video": "1"})
            status, body = self.chat(engine, [part], audio_helper=helper, video_audio=True)
            self.assertEqual(status, 200, body)
            prompt = engine.prompts[0]
            text = bytes(t for t in prompt[:prompt.index(VSTART)] if t < 256).decode()
            self.assertTrue(text.endswith("[Video Audio]: beep at step two\n"), text)
            self.assertEqual(len(engine.videos), 1)
            # Without --video-audio the soundtrack is never extracted.
            engine = VideoPipe({"vision": "1", "video": "1"})
            status, body = self.chat(engine, [part], audio_helper=helper, video_audio=False)
            self.assertEqual(status, 200, body)
            self.assertNotIn("[Video Audio]", self.text(engine))
        self.assertEqual(soundtrack.call_count, 1)
        self.assertEqual(transcribe.call_count, 1)

    @unittest.skipUnless(has_ffmpeg(), "ffmpeg not installed")
    def test_extract_video_audio_with_ffmpeg(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "beep.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:d=1:r=4",
                            "-f", "lavfi", "-i", "sine=f=440:d=1", "-shortest", "-pix_fmt", "yuv420p", str(clip)],
                           check=True, timeout=60)
            wav = server._extract_video_audio(clip.read_bytes(), ".mp4")
            self.assertTrue(server._is_wav_16k_mono_pcm16(wav))
            silent = Path(tmp) / "silent.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:d=1:r=4",
                            "-pix_fmt", "yuv420p", str(silent)], check=True, timeout=60)
            self.assertIsNone(server._extract_video_audio(silent.read_bytes(), ".mp4"))

    # -- audio_url + normalization + cache ----------------------------------------------------------------
    def test_audio_url_data_routes_and_private_http_is_rejected(self):
        helper = server.AudioHelper("http", "http://127.0.0.1:9")
        data_url = "data:audio/wav;base64," + base64.b64encode(wav_bytes()).decode()
        with patch.object(server, "_audio_helper_transcribe", return_value="voice note") as transcribe:
            engine = VideoPipe({"vision": "0"})
            status, body = self.chat(engine, [{"type": "audio_url", "audio_url": {"url": data_url}}],
                                     audio_helper=helper)
            self.assertEqual(status, 200, body)
            self.assertIn("[Audio Transcript]: voice note", self.text(engine))
            self.assertEqual(transcribe.call_args.args[2], "wav")
            for url in ("http://127.0.0.1/a.wav", "file:///etc/passwd", "data:text/plain;base64,AAAA"):
                with self.subTest(url=url):
                    status, body = self.chat(VideoPipe({"vision": "0"}),
                                             [{"type": "audio_url", "audio_url": {"url": url}}], audio_helper=helper)
                    self.assertEqual(status, 400, body)
        self.assertEqual(transcribe.call_count, 1)

    def test_audio_url_sniffs_format_and_accepts_new_input_audio_formats(self):
        m4a = b"\0\0\0\x18ftypM4A " + b"\0" * 32
        self.assertEqual(server._read_audio_part({"type": "audio_url", "audio_url": {
            "url": "data:audio/mp4;base64," + base64.b64encode(m4a).decode()}}), (m4a, "m4a"))
        self.assertEqual(server._sniff_audio_format(b"\x1aE\xdf\xa3rest"), "webm")
        self.assertEqual(server._sniff_audio_format(b"\xff\xf1\x50\x80"), "aac")
        part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(m4a).decode(), "format": "m4a"}}
        self.assertEqual(server._read_audio_part(part)[1], "m4a")

    def test_wav_normalization_passthrough_and_ffmpeg(self):
        ready = wav_bytes()
        self.assertIs(server._normalize_audio_wav(ready, "wav")[0], ready)
        stereo_8k = wav_bytes(rate=8000, channels=2)
        with patch("shutil.which", return_value=None):
            self.assertEqual(server._normalize_audio_wav(stereo_8k, "wav"), (stereo_8k, "wav"))
        if has_ffmpeg():
            wav, fmt = server._normalize_audio_wav(stereo_8k, "wav")
            self.assertEqual(fmt, "wav")
            self.assertTrue(server._is_wav_16k_mono_pcm16(wav))
            self.assertEqual(int.from_bytes(wav[4:8], "little"), len(wav) - 8, "RIFF size is rewritten")
            garbage = b"RIFF\0\0\0\0WAVEfmt "
            self.assertEqual(server._normalize_audio_wav(garbage, "wav"), (garbage, "wav"))

    def test_audio_helper_sha256_lru_cache(self):
        helper = server.AudioHelper("http", "http://127.0.0.1:9", cache_size=2)
        a, b, c = wav_bytes(frames=160), wav_bytes(frames=320), wav_bytes(frames=480)
        with patch.object(server, "_audio_helper_transcribe", side_effect=lambda h, d, f: f"{len(d)}") as run:
            first = helper.transcribe(a, "wav")
            self.assertEqual(helper.transcribe(a, "wav"), first)
            self.assertEqual((run.call_count, helper.hits, helper.misses), (1, 1, 1))
            helper.transcribe(b, "wav")
            helper.transcribe(c, "wav")  # evicts a (capacity 2)
            helper.transcribe(a, "wav")
            self.assertEqual(run.call_count, 4)
        self.assertEqual(server.AudioHelper("http", "http://x").cache_size, 128)

    def test_follow_up_turn_on_same_voice_message_is_not_retranscribed(self):
        helper = server.AudioHelper("http", "http://127.0.0.1:9")
        part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav_bytes()).decode(),
                                                       "format": "wav"}}
        with patch.object(server, "_audio_helper_transcribe", return_value="call me at five") as run:
            for _ in range(3):
                status, body = self.chat(VideoPipe({"vision": "0"}), [part], audio_helper=helper)
                self.assertEqual(status, 200, body)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(helper.hits, 2)

    def test_whisper_server_inference_fallback(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        seen = []

        class Whisper(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                seen.append((self.path, body))
                if self.path != "/inference":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                reply = json.dumps({"text": " hello from whisper.cpp\n"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Whisper)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            self.assertEqual(server._audio_helper_transcribe(url, wav_bytes(), "wav"), "hello from whisper.cpp")
            self.assertEqual([path for path, _ in seen], ["/v1/audio/transcriptions", "/inference"])
            self.assertIn(b'name="file"; filename="audio.wav"', seen[1][1])
            self.assertEqual(server._whisper_inference(url + "/v1", wav_bytes(), "wav"), "hello from whisper.cpp")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_audio_helper_spec_parsing(self):
        self.assertEqual(server.parse_audio_helper_spec("http://127.0.0.1:8080"), ("http", "http://127.0.0.1:8080"))
        self.assertEqual(server.parse_audio_helper_spec("cmd:whisper-cli -nt -f {wav}"),
                         ("cmd", ["whisper-cli", "-nt", "-f", "{wav}"]))
        self.assertEqual(server.parse_audio_helper_spec("cmd:transcribe")[1], ["transcribe", "{wav}"])
        for bad in ("ftp://host/x", "", "whisper:/nonexistent/model.bin", "/nonexistent/helper"):
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                server.parse_audio_helper_spec(bad)
        ap = server.build_arg_parser()
        args = ap.parse_args(["--engine-bin", "e", "--model", "m", "--audio-helper", "cmd:x {wav}", "--video-audio"])
        self.assertTrue(args.video_audio)
        self.assertEqual(args.audio_helper, "cmd:x {wav}")

    def test_cmd_audio_helper_runs_template_and_reaps_on_timeout(self):
        with tempfile.TemporaryDirectory(prefix="arcane asr ") as tmp:
            script = Path(tmp) / "transcribe fixture.py"
            script.write_text("""import sys
import time
from pathlib import Path

mode, wav = sys.argv[1:]
if mode == "fail":
    print("broken", file=sys.stderr)
    sys.exit(3)
if mode == "slow":
    time.sleep(30)
else:
    print(f"heard {Path(wav).stat().st_size} bytes from {mode}")
""", encoding="utf-8")
            argv = [sys.executable, str(script)]
            helper = server.AudioHelper.from_spec("cmd:" + shlex.join([*argv, "tag", "{wav}"]))
            clip = wav_bytes()
            self.assertEqual(helper.transcribe(clip, "wav"), f"heard {len(clip)} bytes from tag")
            with self.assertRaises(server.ChatRequestError) as ctx:
                server.AudioHelper.from_spec("cmd:" + shlex.join([*argv, "fail", "{wav}"])).transcribe(clip, "wav")
            self.assertIn("exited 3", str(ctx.exception))
            launched = []

            def popen(args, **kwargs):
                wav = Path(args[-1])
                self.assertTrue(wav.is_file(), "staged WAV exists while spawning")
                child = server.subprocess.Popen(args, **kwargs)
                launched.append((child, wav))
                return child

            helper = server.AudioHelper("cmd", [*argv, "slow", "{wav}"], timeout=1, popen=popen)
            with self.assertRaises(server.ChatRequestError) as ctx:
                helper.transcribe(clip, "wav")
            self.assertIn("timed out", str(ctx.exception))
            self.assertEqual(len(launched), 1)
            child, wav = launched[0]
            self.assertIsNotNone(child.poll(), "the timed-out child is reaped")
            self.assertFalse(wav.exists(), "the exact staged WAV is unlinked after a timeout")

    def test_managed_whisper_server_is_spawned_and_reaped(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary, model = Path(tmp) / "whisper-server", Path(tmp) / "ggml-base.en.bin"
            binary.write_text("#!/bin/sh\n")
            binary.chmod(0o755)
            model.write_bytes(b"ggml")
            listeners, calls = [], []

            def popen(argv, **kwargs):
                calls.append(argv)
                sock = socket.socket()
                sock.bind(("127.0.0.1", int(argv[argv.index("--port") + 1])))
                sock.listen(1)
                listeners.append(sock)
                return Mock(poll=Mock(return_value=None), returncode=None)

            try:
                helper = server.AudioHelper.from_spec(f"whisper:{binary}::{model}", popen=popen, start_timeout=5)
                self.assertEqual(calls[0][:3], [str(binary), "-m", str(model.resolve())])
                process = helper.process
                with patch.object(server, "_whisper_inference", return_value="managed") as run:
                    self.assertEqual(helper.transcribe(wav_bytes(), "wav"), "managed")
                self.assertTrue(run.call_args.args[0].startswith("http://127.0.0.1:"))
                helper.close()
                process.terminate.assert_called_once()
                self.assertIsNone(helper.process)
            finally:
                for sock in listeners:
                    sock.close()

    def test_video_rejects_m3u8_and_playlist_demuxer_smuggling(self):
        import shutil

        playlist = b"#EXTM3U\n#EXT-X-VERSION:3\n#EXTINF:1.0,\n/etc/passwd\n#EXT-X-ENDLIST\n"
        b64 = base64.b64encode(playlist).decode()
        with self.assertRaisesRegex(server.ChatRequestError, "Unsupported video format"):
            server._read_video_bytes("data:video/m3u8;base64," + b64)
        with self.assertRaisesRegex(server.ChatRequestError, "Unsupported video format"):
            server._read_video_bytes("data:video/x-mpegurl;base64," + b64)
        # Even if disguised as data:video/mp4, ffmpeg -format_whitelist rejects non-container playlists.
        if shutil.which("ffprobe") and shutil.which("ffmpeg"):
            with self.assertRaisesRegex(server.ChatRequestError, "Unsupported or unreadable video format"):
                server._extract_video_frames("data:video/mp4;base64," + b64, 2)


# -- Wave-16R Track B: managed asr:[<model>] speech-to-text helper (audio_helper_server.py) -------------------
def long_wav(seconds, silent_from=None, rate=16000):
    """16 kHz mono PCM16 WAV of a +-3000 square wave, digitally silent from ``silent_from`` seconds on."""
    import array
    import wave

    pcm = array.array("h", [3000, -3000]) * (rate * seconds // 2)
    if silent_from is not None:
        for k in range(int(silent_from * rate), len(pcm)):
            pcm[k] = 0
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


class ManagedAsrHelperTest(unittest.TestCase):
    SCRIPT = str(Path(server.__file__).with_name("audio_helper_server.py"))

    def test_asr_spec_parsing_and_interpreter_resolution(self):
        env = {"ARCANE_ASR_PYTHON": sys.executable, "ARCANE_AUDIO_HELPER_CARD": ""}
        with patch.dict(os.environ, env):
            self.assertEqual(server.parse_audio_helper_spec("asr"),
                             ("asr", (sys.executable, self.SCRIPT, "whisper-tiny.en", "")))
            self.assertEqual(server.parse_audio_helper_spec("asr:"),
                             ("asr", (sys.executable, self.SCRIPT, "whisper-tiny.en", "")))
            self.assertEqual(server.parse_audio_helper_spec("asr:qwen3-asr-0.6b"),
                             ("asr", (sys.executable, self.SCRIPT, "qwen3-asr-0.6b", "")))
            self.assertEqual(server.parse_audio_helper_spec("ASR:openai/whisper-small")[1][2], "openai/whisper-small")
            with tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(server.parse_audio_helper_spec(f"asr:{tmp}")[1][2], str(Path(tmp).resolve()))
            with self.assertRaisesRegex(ValueError, "model directory not found"):
                server.parse_audio_helper_spec("asr:/nonexistent/whisper-dir")
        with patch.dict(os.environ, {**env, "ARCANE_AUDIO_HELPER_CARD": "4"}):
            self.assertEqual(server.parse_audio_helper_spec("asr:whisper-base.en")[1][3], "4")
        with patch.dict(os.environ, {**env, "ARCANE_AUDIO_HELPER_CARD": "five"}), \
                self.assertRaisesRegex(ValueError, "ARCANE_AUDIO_HELPER_CARD"):
            server.parse_audio_helper_spec("asr")
        with patch.dict(os.environ, {**env, "ARCANE_ASR_PYTHON": "/nonexistent/python3"}), \
                self.assertRaisesRegex(ValueError, "ARCANE_ASR_PYTHON"):
            server.parse_audio_helper_spec("asr")
        # No override: the first executable venv candidate wins, else this interpreter.
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ARCANE_ASR_PYTHON", None)
            venv_py = Path(tmp) / "python3"
            venv_py.write_text("#!/bin/sh\n")
            venv_py.chmod(0o755)
            with patch.object(server, "_ASR_PYTHON_CANDIDATES", ("/nonexistent/a/python3", str(venv_py))):
                self.assertEqual(server.parse_audio_helper_spec("asr")[1][0], str(venv_py))
            with patch.object(server, "_ASR_PYTHON_CANDIDATES", ("/nonexistent/a/python3",)):
                self.assertEqual(server.parse_audio_helper_spec("asr")[1][0], sys.executable)
        args = server.build_arg_parser().parse_args(["--engine-bin", "e", "--model", "m", "--audio-helper", "asr"])
        self.assertEqual(args.audio_helper, "asr")

    def test_managed_asr_waits_for_health_ready_transcribes_long_audio_and_reaps(self):
        backend = asr_helper.DummyTranscriber()
        state = asr_helper.HelperState("openai/whisper-tiny.en", "xpu:4")   # starts "loading"
        servers, calls = [], []

        def popen(argv, **kwargs):
            calls.append((argv, kwargs))
            srv = asr_helper.make_server("127.0.0.1", int(argv[argv.index("--port") + 1]), state, quiet=True)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            servers.append(srv)

            def finish_loading():
                state.transcriber = backend
                state.ready.set()
            threading.Timer(0.6, finish_loading).start()
            return Mock(poll=Mock(return_value=None), returncode=None)

        try:
            with patch.dict(os.environ, {"ARCANE_ASR_PYTHON": sys.executable, "ARCANE_AUDIO_HELPER_CARD": "4"}):
                started = time.monotonic()
                helper = server.AudioHelper.from_spec("asr:whisper-tiny.en", popen=popen, start_timeout=10)
                waited = time.monotonic() - started
            argv, kwargs = calls[0]
            port = argv[argv.index("--port") + 1]
            self.assertEqual(argv, [sys.executable, self.SCRIPT, "--host", "127.0.0.1", "--port", port,
                                    "--model", "whisper-tiny.en", "--card", "4"])
            self.assertIs(kwargs["stdin"], server.subprocess.DEVNULL)
            # An open TCP port is not enough: from_spec returns only once /health says "ready".
            self.assertGreaterEqual(waited, 0.55)
            self.assertEqual((helper.kind, helper.target), ("asr", f"http://127.0.0.1:{port}"))
            self.assertEqual(helper.transcribe(wav_bytes(), "wav"), "w1.0:160")
            # 65 s -> three <=30 s windows over the real multipart wire; the silent tail never reaches the model.
            text = helper.transcribe(long_wav(65, silent_from=44), "wav")
            self.assertEqual(len(text.split()), 2, text)
            self.assertEqual(len(backend.calls[-1][0]), 2)
            self.assertTrue(all(n <= asr_helper.WINDOW_SAMPLES for n in backend.calls[-1][0]))
            self.assertEqual(helper.transcribe(long_wav(65, silent_from=44), "wav"), text)   # SHA-256 cache hit
            self.assertEqual((helper.hits, state.requests), (1, 2))
            process = helper.process
            helper.close()
            process.terminate.assert_called_once()
            self.assertIsNone(helper.process)
            helper.close()   # idempotent
        finally:
            for srv in servers:
                srv.shutdown()
                srv.server_close()

    def test_managed_asr_exit_during_startup_fails_fast(self):
        process = Mock(poll=Mock(return_value=1), returncode=1)
        with patch.dict(os.environ, {"ARCANE_ASR_PYTHON": sys.executable}), \
                self.assertRaisesRegex(RuntimeError, "exited during startup"):
            server.AudioHelper.from_spec("asr:qwen3-asr-0.6b", popen=lambda argv, **kw: process, start_timeout=5)
        process.terminate.assert_not_called()

    def test_long_audio_is_split_into_contiguous_30s_windows(self):
        import array

        samples = array.array("f", [0.25, -0.25]) * (16000 * 95 // 2)
        bounds = asr_helper.window_bounds(samples)
        self.assertEqual(len(bounds), 4)
        self.assertEqual((bounds[0][0], bounds[-1][1]), (0, len(samples)))
        self.assertTrue(all(a < b and b - a <= asr_helper.WINDOW_SAMPLES for a, b in bounds))
        self.assertTrue(all(bounds[i][1] == bounds[i + 1][0] for i in range(3)))
        self.assertEqual(asr_helper.window_bounds(samples[:asr_helper.WINDOW_SAMPLES]),
                         [(0, asr_helper.WINDOW_SAMPLES)])
        # The cut moves into a nearby pause instead of slicing a word at the equal-split point.
        paused = array.array("f", [0.25, -0.25]) * (16000 * 50 // 2)
        for k in range(24 * 16000, 24 * 16000 + 1600):
            paused[k] = 0.0
        self.assertTrue(24 * 16000 <= asr_helper.window_bounds(paused)[0][1] < 24 * 16000 + 1600)
        # Decoding + windowed transcription end to end: every window reaches the backend, text in order.
        state = asr_helper.HelperState("dummy", "cpu", asr_helper.DummyTranscriber())
        decoded = asr_helper.decode_audio(long_wav(95))
        self.assertEqual(len(decoded), 95 * 16000)
        text, segments = state.transcribe(decoded, "en")
        self.assertEqual(len(text.split()), 4)
        self.assertEqual([s["id"] for s in segments], [0, 1, 2, 3])
        self.assertEqual((segments[0]["start"], segments[-1]["end"]), (0.0, 95.0))
        self.assertEqual(state.transcriber.calls[-1][1], "en")

    def test_audio_helper_server_self_test_and_aliases(self):
        self.assertEqual(asr_helper.resolve_model("whisper-tiny.en"), "openai/whisper-tiny.en")
        self.assertEqual(asr_helper.resolve_model("whisper-base.en"), "openai/whisper-base.en")
        self.assertEqual(asr_helper.resolve_model("whisper-small"), "openai/whisper-small")
        self.assertEqual(asr_helper.resolve_model("qwen3-asr-0.6b"), "Qwen/Qwen3-ASR-0.6B")
        self.assertEqual(asr_helper.resolve_model(""), "openai/whisper-tiny.en")
        result = server.subprocess.run([sys.executable, self.SCRIPT, "--self-test"], capture_output=True,
                                       text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("self-test OK", result.stdout)
