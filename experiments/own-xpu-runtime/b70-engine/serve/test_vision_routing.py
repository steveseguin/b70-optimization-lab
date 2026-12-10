"""Image request-to-wire contract exercised entirely with a synthetic worker."""
import base64
from collections import deque
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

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

    def test_local_file_and_http_url_decode_to_same_rgb(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"ARCANE_IMAGE_ROOT": root}):
            source = Path(root) / "test.ppm"
            source.write_bytes(PPM)
            self.assertEqual(server._read_image("test.ppm"), (2, 1, PIXELS))
            self.assertEqual(server._read_image(source.as_uri()), (2, 1, PIXELS))
            (source.parent / "escape.ppm").symlink_to(source.parent.parent / "outside.ppm")
            for name in ("../outside.ppm", "escape.ppm"):
                with self.subTest(name=name), self.assertRaisesRegex(server.ChatRequestError, "ARCANE_IMAGE_ROOT"):
                    server._read_image(name)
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
