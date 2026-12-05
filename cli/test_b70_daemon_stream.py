"""Exercise streaming through the daemon using a local fake worker."""
import contextlib
import http.client
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from b70_cli.daemon import make_handler


@contextlib.contextmanager
def serve(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


class Controller:
    def __init__(self, port):
        self.slot = SimpleNamespace(
            name="model",
            handle=SimpleNamespace(plan=SimpleNamespace(
                port=port, ctxkeeper_port=None, model_id="model",
            )),
        )
        self.result = None
        self.finished = threading.Event()

    def route_slot(self, model):
        return self.slot

    def begin_request(self, slot):
        pass

    def finish_request(self, **result):
        self.result = result
        self.finished.set()


FIRST = b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
LAST = b'data: {"choices":[{"delta":{"content":"last"}}]}\n\ndata: [DONE]\n\n'
JSON = b'{"usage":{"prompt_tokens":3,"completion_tokens":2}}'


class TestDaemonStream(unittest.TestCase):
    def check_sse(self, chunked):
        allow_last = threading.Event()

        class Worker(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def emit(self, payload):
                if chunked:
                    self.wfile.write(b"%x\r\n" % len(payload) + payload + b"\r\n")
                else:
                    self.wfile.write(payload)
                self.wfile.flush()

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.emit(FIRST[:2])
                self.emit(FIRST[2:])
                if allow_last.wait(10):
                    self.emit(LAST)
                if chunked:
                    self.wfile.write(b"0\r\n\r\n")

        with serve(Worker) as upstream:
            ctrl = Controller(upstream)
            with serve(make_handler(ctrl)) as proxy:
                conn = http.client.HTTPConnection("127.0.0.1", proxy, timeout=3)
                try:
                    conn.request("POST", "/v1/chat/completions", '{"model":"model","stream":true}')
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 200)
                        # This must arrive before the worker is allowed to finish.
                        first = resp.read(len(FIRST))
                        allow_last.set()
                        self.assertEqual(first, FIRST)
                        self.assertEqual(resp.read(), LAST)
                finally:
                    allow_last.set()
                    conn.close()
                self.assertTrue(ctrl.finished.wait(3))
                self.assertEqual(ctrl.result["completion_tokens"], 2)

    def test_close_delimited_stream_forwards_before_completion(self):
        self.check_sse(chunked=False)

    def test_chunked_stream_forwards_and_counts_split_event(self):
        self.check_sse(chunked=True)

    def test_json_keeps_content_and_reported_usage(self):
        class Worker(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(JSON)))
                self.end_headers()
                self.wfile.write(JSON)

        with serve(Worker) as upstream:
            ctrl = Controller(upstream)
            with serve(make_handler(ctrl)) as proxy:
                conn = http.client.HTTPConnection("127.0.0.1", proxy, timeout=3)
                try:
                    conn.request("POST", "/v1/chat/completions", '{"model":"model"}')
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.read(), JSON)
                finally:
                    conn.close()
                self.assertTrue(ctrl.finished.wait(3))
                self.assertEqual(ctrl.result["prompt_tokens"], 3)
                self.assertEqual(ctrl.result["completion_tokens"], 2)


if __name__ == "__main__":
    unittest.main()
