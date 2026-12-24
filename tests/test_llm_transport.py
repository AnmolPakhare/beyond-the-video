import io
import json
import ssl
import threading
import unittest
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

from beyond_the_video.errors import ClarityError
from beyond_the_video.llm.gemini import GeminiLLM
from beyond_the_video.llm.nvidia import NvidiaLLM
from beyond_the_video.llm.openai import OpenAILLM


class TransportTests(unittest.TestCase):
    @patch("beyond_the_video.llm.transport.time.sleep")
    @patch("beyond_the_video.llm.transport.urlopen")
    def test_transient_retries_bounded_and_secret_not_leaked(self, urlopen, sleep):
        urlopen.side_effect = HTTPError("https://api.openai.com", 429, "secret text", {}, None)
        with self.assertRaises(ClarityError) as caught:
            OpenAILLM("secret-key", "test").generate("x", "y")
        self.assertEqual(urlopen.call_count, 5)
        for call, delay in zip(sleep.call_args_list, (5, 10, 20, 40), strict=True):
            self.assertTrue(delay <= call.args[0] <= delay + 1)
        self.assertNotIn("secret", str(caught.exception))

    def test_retry_waits_as_long_as_the_provider_asks(self):
        later = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=60), usegmt=True)
        retry_info = b'{"error": {"details": [{"retryDelay": "37.5s"}]}}'
        daily = b'{"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProject"}, {"retryDelay": "3s"}]}}'
        for headers, body, low, high in [
                ({"Retry-After": "30"}, b"", 30, 31), ({"Retry-After": later}, b"", 55, 61),
                ({"Retry-After": "soon"}, b"", 5, 6), ({}, retry_info, 37.5, 38.5),
                ({"Retry-After": "3600"}, b"", None, None), ({}, daily, None, None),
                ({}, b'{"error": {"code": "insufficient_quota"}}', None, None)]:
            success = MagicMock()
            success.__enter__.return_value = io.StringIO('{"candidates": [{"content": {"parts": [{"text": "Notes"}]}}]}')
            error = HTTPError("https://example.com", 429, "Too Many Requests", headers, io.BytesIO(body))
            with self.subTest(headers=headers, body=body), \
                    patch("beyond_the_video.llm.transport.urlopen", side_effect=[error, success]), \
                    patch("beyond_the_video.llm.transport.time.sleep") as sleep, \
                    patch("sys.stderr", new_callable=io.StringIO):
                llm = GeminiLLM("test-key", "gemini-test")
                if low is None:
                    with self.assertRaisesRegex(ClarityError, "HTTP 429"):
                        llm.generate("i", "m")
                    sleep.assert_not_called()
                else:
                    self.assertEqual(llm.generate("i", "m"), "Notes")
                    self.assertTrue(low <= sleep.call_args.args[0] <= high)

    @patch("beyond_the_video.llm.transport.time.sleep")
    def test_errors_that_waiting_cannot_fix_are_not_retried(self, sleep):
        certificate = URLError(ssl.SSLCertVerificationError("self-signed certificate"))
        for error in [HTTPError("https://example.com", 401, "Unauthorized", {}, None), certificate,
                      TimeoutError("The read operation timed out")]:
            with self.subTest(error=error), patch("beyond_the_video.llm.transport.urlopen", side_effect=error) as urlopen, \
                    patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(ClarityError):
                GeminiLLM("test-key", "gemini-test").generate("i", "m")
            self.assertEqual(urlopen.call_count, 1)
        sleep.assert_not_called()

    @patch("beyond_the_video.llm.transport.time.sleep")
    def test_dropped_connections_are_retried(self, sleep):
        answers = iter(["busy", "drop", "partial", "ok"])

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                answer = next(answers)
                body = json.dumps({"choices": [{"message": {"content": "Notes"}}]}).encode()
                self.close_connection = True
                if answer == "drop":
                    return
                self.send_response(503 if answer == "busy" else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body[:10] if answer == "partial" else body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        llm = NvidiaLLM("test-key", "test", base_url=f"http://127.0.0.1:{server.server_port}")
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.assertEqual(llm.generate("i", "m"), "Notes")
        self.assertEqual((sleep.call_count, llm.calls), (3, 1))
        self.assertIn("temporarily unavailable (HTTP 503). Trying again in", stderr.getvalue())
        self.assertIn("(attempt 4 of 5)", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
