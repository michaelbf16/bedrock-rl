import json
import os
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import patch

from bedrock_rl.launch.runtime import HTTPRuntime, RuntimeUnavailable


class HTTPRuntimeTests(unittest.TestCase):
    def test_json_service_headers_and_retry_policies(self):
        requests = []
        replies = iter([(200, [2, 3]), (503, {}), (503, {}), (200, {"value": 5}),
                        (503, {}), (200, {"value": 6})])

        class Calculator(BaseHTTPRequestHandler):
            def handle_call(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                requests.append((self.command, self.path, body, self.headers.get("X-Service-Key"),
                                 self.headers.get("Authorization")))
                status, result = next(replies)
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())

            do_GET = do_POST = handle_call

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Calculator) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                with patch.dict(os.environ, {"BEDROCK_CRAFTING_TOKEN": "unrelated",
                                             "OPENAI_API_KEY": "unrelated"}):
                    client = HTTPRuntime(url, headers={"X-Service-Key": "test"})
                self.assertEqual(client.call("inputs"), [2, 3])
                with self.assertRaises(RuntimeUnavailable):
                    client.call("increment", {"amount": 1})
                with patch("bedrock_rl.launch.runtime.time.sleep"):
                    self.assertEqual(client.call("total"), {"value": 5})
                    self.assertEqual(HTTPRuntime(url, retry_post=True).call("double", {"value": 3}),
                                     {"value": 6})
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual([r[1] for r in requests],
                         ["/inputs", "/increment", "/total", "/total", "/double", "/double"])
        self.assertEqual(requests[0], ("GET", "/inputs", b"", "test", None))
        self.assertEqual(requests[4], requests[5])
        self.assertTrue(all(r[-1] is None for r in requests))
