import io
import json
import os
import ssl
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

from beyond_the_video.cli import main
from beyond_the_video.core import (ClarityError, GeminiLLM, ImageInputUnavailable, NvidiaLLM, OllamaLLM, OpenAILLM, PartStore, RecordedLLM, apply_check, link_timestamps, Segment, Transcript,
    basic_summary, chunk_transcript, clean_segments, format_usage, llm_summary, llm_summary_in_parts,
    load_transcript, save_summary, save_transcript, timestamp, video_id)

ID = "NuWRAiYnjxw"


class VideoTests(unittest.TestCase):
    def test_supported_urls(self):
        for value in [ID, f"https://youtu.be/{ID}?t=20", f"https://www.youtube.com/watch?v={ID}&list=abc",
                      f"youtube.com/shorts/{ID}", f"https://m.youtube.com/live/{ID}", f"https://youtube.com/embed/{ID}"]:
            with self.subTest(value=value):
                self.assertEqual(video_id(value), ID)

    def test_rejects_unrelated_hosts_and_non_video_urls(self):
        for value in [f"https://evil.test/watch?v={ID}", f"https://youtube.com.evil.test/watch?v={ID}",
                      "https://youtube.com/playlist?list=123", "https://youtube.com/@test", "bad", f"ftp://youtu.be/{ID}"]:
            with self.subTest(value=value), self.assertRaises(ClarityError):
                video_id(value)

    def test_cleaning_and_validation(self):
        self.assertEqual(clean_segments([{"text": "<i>A &amp; B</i>\n", "start": 1}]), [Segment("A & B", 1)])
        for rows in [[], None, [{}], [{"text": 7, "start": 0}], [{"text": "a", "start": -1}],
                     [{"text": "a", "start": float("nan")}], [{"text": "a", "start": 3}, {"text": "b", "start": 1}]]:
            with self.subTest(rows=rows), self.assertRaises(ClarityError):
                clean_segments(rows)

    def test_chunking_preserves_all_text_and_bounds(self):
        segments = [Segment("a" * 700, 0), Segment("end of the video", 100)]
        chunks = chunk_transcript(segments, 128)
        self.assertTrue(all(len(chunk) <= 128 for chunk in chunks))
        self.assertEqual(sum(chunk.count("a") for chunk in chunks), 700)
        self.assertIn("end of the video", chunks[-1])
        self.assertTrue(all(chunk for chunk in chunks))

    def test_timestamp_hours(self):
        self.assertEqual(timestamp(3661.5), "1:01:01")

    def test_basic_covers_end_and_has_real_links(self):
        transcript = Transcript(ID, "en", "test", [Segment(f"topic{i} " * 70, i * 10) for i in range(32)])
        result = basic_summary(transcript)
        self.assertIn("https://youtu.be/" + ID, result)
        self.assertIn("?t=280", result)
        self.assertIn("does not rewrite", result)

    def test_roundtrip_and_id_mismatch(self):
        transcript = Transcript(ID, "hi", "test", [Segment("Hello", 0), Segment("End", 5)])
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            path = save_transcript(transcript, output)
            loaded = load_transcript(path, ID)
            self.assertEqual(loaded.segments, transcript.segments)
            with self.assertRaises(ClarityError):
                load_transcript(path, "abcdefghijk")
            markdown = save_summary(transcript, "Summary", "basic", output)
            self.assertIn("Summary", markdown.read_text(encoding="utf-8"))
            self.assertIn("<main><p>Summary</p></main>",
                          (output / f"{ID}.summary.html").read_text(encoding="utf-8"))
            self.assertEqual(json.loads((output / f"{ID}.summary.json").read_text())["segment_count"], 2)

    def test_html_export_renders_mermaid_and_escapes_untrusted_markdown(self):
        summary = (
            "## How it works\n\n"
            "```mermaid\nflowchart LR\n  A[Client] --> B[Queue]\n```\n\n"
            "[unsafe](javascript:alert(1)) <script>alert('x')</script>\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            save_summary(Transcript(ID, "en", "test", []), summary, "llm", Path(folder), "test-model")
            page = (Path(folder) / f"{ID}.summary.html").read_text(encoding="utf-8")
        self.assertIn('<pre class="mermaid">flowchart LR', page)
        self.assertIn("cdn.jsdelivr.net/npm/mermaid", page)
        self.assertIn('<h2 id="section-1">How it works</h2>', page)
        self.assertIn("unsafe", page)
        self.assertNotIn('href="javascript:', page)
        self.assertNotIn("<script>alert('x')</script>", page)

    def test_llm_processes_every_chunk_and_labels_added_examples(self):
        class FakeLLM:
            def __init__(self):
                self.inputs = []
            def generate(self, instructions, material):
                self.inputs.append((instructions, material))
                return "[0:00] Notes"
        llm = FakeLLM()
        transcript = Transcript(ID, "en", "test", [Segment("first " * 100, 0), Segment("final idea", 99)])
        chunks = chunk_transcript(transcript.segments, 128)
        llm_summary(transcript, llm, chunk_size=128)
        self.assertEqual([material for _, material in llm.inputs[:-1]], chunks)
        self.assertIn("**Beyond the video:**", llm.inputs[-1][0])
        self.assertIn("untrusted", llm.inputs[-1][0])

    @patch("beyond_the_video.core.urlopen")
    def test_api_contract_and_text_extraction(self, urlopen):
        response = {"status": "completed", "output": [{"type": "reasoning"},
                    {"type": "message", "content": [{"type": "output_text", "text": "Clear notes"}]}]}
        urlopen.return_value.__enter__.return_value = io.StringIO(json.dumps(response))
        self.assertEqual(OpenAILLM("test-key", "test-model").generate("instructions", "transcript"), "Clear notes")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertFalse(payload["store"])
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["input"], "transcript")

    @patch("beyond_the_video.core.urlopen")
    def test_nvidia_api_contract_and_text_extraction(self, urlopen):
        response = {"choices": [{"message": {"content": "Clear NVIDIA notes"}}]}
        urlopen.return_value.__enter__.return_value = io.StringIO(json.dumps(response))
        model = "nvidia/nemotron-3.5-super-vl-120b-a12b"
        self.assertEqual(NvidiaLLM("test-key", model).generate("instructions", "transcript"), "Clear NVIDIA notes")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "https://integrate.api.nvidia.com/v1/chat/completions")
        self.assertEqual(payload["model"], model)
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "instructions"})
        self.assertEqual(payload["messages"][1], {"role": "user", "content": "transcript"})

    @patch("beyond_the_video.core.time.sleep")
    @patch("beyond_the_video.core.urlopen")
    def test_nvidia_safety_screening_outage_fails_fast_with_server_message(self, urlopen, sleep):
        urlopen.side_effect = HTTPError(
            "https://integrate.api.nvidia.com/v1/chat/completions", 503, "Service Unavailable", {},
            io.BytesIO(b'{"error":{"message":"content safety screening is temporarily unavailable"}}'))
        with self.assertRaises(ImageInputUnavailable) as caught:
            NvidiaLLM("test-key", "nvidia/test").generate("instructions", "transcript")
        self.assertIn("HTTP 503", str(caught.exception))
        self.assertIn("content safety screening is temporarily unavailable", str(caught.exception))
        self.assertIn("--mode llm", str(caught.exception))
        self.assertEqual(urlopen.call_count, 1)
        sleep.assert_not_called()

    @patch("beyond_the_video.core.time.sleep")
    @patch("beyond_the_video.core.urlopen")
    def test_nvidia_other_503_retries_then_includes_server_message(self, urlopen, sleep):
        urlopen.side_effect = [HTTPError(
            "https://integrate.api.nvidia.com/v1/chat/completions", 503, "Service Unavailable", {},
            io.BytesIO(b'{"error":{"message":"model is overloaded"}}')) for _ in range(5)]
        with self.assertRaises(ClarityError) as caught:
            NvidiaLLM("test-key", "nvidia/test").generate("instructions", "transcript")
        self.assertIn("model is overloaded", str(caught.exception))
        self.assertEqual(urlopen.call_count, 5)

    @patch("beyond_the_video.core.urlopen")
    def test_gemini_api_contract_and_text_extraction(self, urlopen):
        response = {"candidates": [{"content": {"parts": [{"text": "Clear Gemini notes"}]}}]}
        urlopen.return_value.__enter__.return_value = io.StringIO(json.dumps(response))
        self.assertEqual(GeminiLLM("test-key", "gemini-test").generate("instructions", "transcript"),
                         "Clear Gemini notes")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")
        self.assertEqual(payload["systemInstruction"]["parts"][0]["text"], "instructions")
        self.assertEqual(payload["contents"][0]["parts"][0]["text"], "transcript")

    @patch("beyond_the_video.core.urlopen")
    def test_gemini_records_token_usage(self, urlopen):
        response = {"candidates": [{"content": {"parts": [{"text": "Notes"}]}}],
                    "usageMetadata": {"promptTokenCount": 1300, "candidatesTokenCount": 200, "thoughtsTokenCount": 50,
                                      "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 268},
                                                              {"modality": "IMAGE", "tokenCount": 1032}]}}
        urlopen.return_value.__enter__.return_value = io.StringIO(json.dumps(response))
        llm = GeminiLLM("test-key", "gemini-test")
        llm.generate("instructions", "transcript")
        self.assertEqual(llm.usage, {"requests": 1, "input_tokens": 1300, "image_tokens": 1032,
                                     "output_tokens": 200, "thinking_tokens": 50})
        self.assertEqual(format_usage(llm.usage),
                         "1 requests, 1,300 input tokens (1,032 from images), 200 output tokens (+50 thinking)")

    @patch("beyond_the_video.core.urlopen")
    def test_nvidia_records_token_usage(self, urlopen):
        response = {"choices": [{"message": {"content": "Notes"}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30}}
        urlopen.return_value.__enter__.return_value = io.StringIO(json.dumps(response))
        llm = NvidiaLLM("test-key", "nvidia/test")
        llm.generate("instructions", "transcript")
        self.assertEqual((llm.usage["input_tokens"], llm.usage["output_tokens"]), (120, 30))

    def test_summary_json_includes_token_usage(self):
        usage = {"requests": 2, "input_tokens": 10, "image_tokens": 0, "output_tokens": 5, "thinking_tokens": 0}
        with tempfile.TemporaryDirectory() as folder:
            save_summary(Transcript(ID, "en", "test", []), "Notes", "llm", Path(folder), "test-model", None, usage)
            data = json.loads((Path(folder) / f"{ID}.summary.json").read_text())
        self.assertEqual(data["token_usage"], usage)

    @patch("beyond_the_video.core.urlopen")
    def test_ollama_api_contract_and_text_extraction(self, urlopen):
        response = [
            {"done": False, "message": {"content": "Clear "}},
            {"done": False, "message": {"content": "Ollama notes"}},
            {"done": True, "message": {"content": ""}},
        ]
        urlopen.return_value.__enter__.return_value = io.StringIO(
            "".join(json.dumps(part) + "\n" for part in response))
        self.assertEqual(OllamaLLM("llama-test").generate("instructions", "transcript"),
                         "Clear Ollama notes")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "http://localhost:11434/api/chat")
        self.assertEqual(payload["model"], "llama-test")
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["options"]["num_ctx"], 12288)
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "instructions"})
        self.assertEqual(payload["messages"][1], {"role": "user", "content": "transcript"})

    @patch("beyond_the_video.core.urlopen")
    def test_ollama_vision_request_includes_images(self, urlopen):
        response = {"done": True, "message": {"content": "Diagram notes"}}
        urlopen.return_value.__enter__.return_value = io.StringIO(json.dumps(response) + "\n")
        with tempfile.TemporaryDirectory() as folder:
            frame = Path(folder) / "frame.jpg"
            frame.write_bytes(b"jpeg-data")
            llm = OllamaLLM("vision-test", host="http://localhost:11434/")
            self.assertEqual(llm.generate_images("inspect", "Describe the frames", [(65.2, frame)]),
                             "Diagram notes")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "http://localhost:11434/api/chat")
        self.assertIn("1:05", payload["messages"][1]["content"])
        self.assertEqual(payload["messages"][1]["images"], ["anBlZy1kYXRh"])

    @patch("beyond_the_video.core.urlopen")
    def test_ollama_http_error_includes_server_message(self, urlopen):
        urlopen.side_effect = HTTPError(
            "http://localhost:11434/api/chat", 400, "Bad Request", {},
            io.BytesIO(b'{"error":"model context window is too small"}'))
        with self.assertRaises(ClarityError) as caught:
            OllamaLLM("llama-test").generate("instructions", "transcript")
        self.assertIn("HTTP 400", str(caught.exception))
        self.assertIn("model context window is too small", str(caught.exception))

    @patch("beyond_the_video.core.urlopen", side_effect=URLError("Connection refused"))
    def test_ollama_connection_error_includes_reason(self, _urlopen):
        with self.assertRaises(ClarityError) as caught:
            OllamaLLM("llama-test").generate("instructions", "transcript")
        self.assertIn("Connection refused", str(caught.exception))
        self.assertIn("restart it", str(caught.exception))

    @patch("beyond_the_video.core.urlopen", side_effect=URLError(TimeoutError("timed out")))
    def test_ollama_timeout_suggests_reducing_workload(self, _urlopen):
        with self.assertRaises(ClarityError) as caught:
            OllamaLLM("llama-test").generate("instructions", "transcript")
        self.assertIn("did not return data within 10 minutes", str(caught.exception))
        self.assertIn("--chunk-size 6000", str(caught.exception))

    @patch("beyond_the_video.core.urlopen")
    def test_incomplete_response_rejected(self, urlopen):
        urlopen.return_value.__enter__.return_value = io.StringIO('{"status":"incomplete","output":[]}')
        with self.assertRaisesRegex(ClarityError, "incomplete"):
            OpenAILLM("test", "test").generate("x", "y")

    @patch("beyond_the_video.core.time.sleep")
    @patch("beyond_the_video.core.urlopen")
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
                    patch("beyond_the_video.core.urlopen", side_effect=[error, success]), \
                    patch("beyond_the_video.core.time.sleep") as sleep, \
                    patch("sys.stderr", new_callable=io.StringIO):
                llm = GeminiLLM("test-key", "gemini-test")
                if low is None:
                    with self.assertRaisesRegex(ClarityError, "HTTP 429"):
                        llm.generate("i", "m")
                    sleep.assert_not_called()
                else:
                    self.assertEqual(llm.generate("i", "m"), "Notes")
                    self.assertTrue(low <= sleep.call_args.args[0] <= high)

    @patch("beyond_the_video.core.time.sleep")
    def test_errors_that_waiting_cannot_fix_are_not_retried(self, sleep):
        certificate = URLError(ssl.SSLCertVerificationError("self-signed certificate"))
        for error in [HTTPError("https://example.com", 401, "Unauthorized", {}, None), certificate,
                      TimeoutError("The read operation timed out")]:
            with self.subTest(error=error), patch("beyond_the_video.core.urlopen", side_effect=error) as urlopen, \
                    patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(ClarityError):
                GeminiLLM("test-key", "gemini-test").generate("i", "m")
            self.assertEqual(urlopen.call_count, 1)
        sleep.assert_not_called()

    @patch("beyond_the_video.core.time.sleep")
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

    def test_call_budget_checked_before_network(self):
        llm = OpenAILLM("test", "test", max_calls=1)
        llm.calls = 1
        with patch("beyond_the_video.core.urlopen") as network, self.assertRaisesRegex(ClarityError, "limit"):
            llm.generate("x", "y")
        network.assert_not_called()

    def test_offline_cli_exports(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "input.json"
            path.write_text(json.dumps([{"text": "A queue processes work in order.", "start": 1}]))
            with patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
                code = main([ID, "--transcript", str(path), "--output", str(root / "out")])
            self.assertEqual(code, 0)
            self.assertEqual(len(list((root / "out").iterdir())), 4)
            self.assertTrue((root / "out" / f"{ID}.summary.html").exists())

    def test_ollama_cli_does_not_require_api_key(self):
        class FakeLLM:
            model = "llama-test"

            def generate(self, instructions, material):
                return "Local model notes"

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "input.json"
            path.write_text(json.dumps([{"text": "A queue processes work in order.", "start": 1}]))
            with patch.dict(os.environ, {"OLLAMA_HOST": "http://localhost:11434"}), \
                    patch("beyond_the_video.cli.OllamaLLM", return_value=FakeLLM()) as ollama, \
                    patch("sys.stdout", new_callable=io.StringIO), \
                    patch("sys.stderr", new_callable=io.StringIO):
                code = main([ID, "--transcript", str(path), "--output", str(root / "out"),
                             "--provider", "ollama", "--model", "llama-test", "--mode", "llm"])
            self.assertEqual(code, 0)
            ollama.assert_called_once_with("llama-test", 40, "http://localhost:11434", 12288)

    def test_single_call_llm_mode_sends_long_captions_in_one_request(self):
        response = {"candidates": [{"content": {"parts": [{"text": "Gemini notes"}]}}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            path.write_text(json.dumps([{"text": f"Sentence {i} about queues.", "start": i} for i in range(900)]))
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
                    patch("beyond_the_video.core.urlopen") as urlopen, \
                    patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
                urlopen.return_value.__enter__.return_value = io.StringIO(json.dumps(response))
                code = main([ID, "--transcript", str(path), "--output", folder, "--provider", "gemini",
                             "--model", "gemini-test", "--mode", "llm", "--single-call"])
        self.assertEqual(code, 0)
        self.assertEqual(urlopen.call_count, 1)
        sent = json.loads(urlopen.call_args.args[0].data)["contents"][0]["parts"][0]["text"]
        self.assertIn("Sentence 0 ", sent)
        self.assertIn("Sentence 899 ", sent)

    def test_cli_saves_raw_llm_responses_across_runs(self):
        response = {"candidates": [{"content": {"parts": [{"text": " Notes \u2713 "}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            path.write_text(json.dumps([{"text": "A queue processes work in order.", "start": 1}]))
            with patch.dict(os.environ, {"GEMINI_API_KEY": "secret-key"}), \
                    patch("beyond_the_video.core.urlopen") as urlopen, \
                    patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
                for _ in range(2):
                    urlopen.return_value.__enter__.return_value = io.StringIO(json.dumps(response))
                    self.assertEqual(main([ID, "--transcript", str(path), "--output", folder, "--provider", "gemini",
                                           "--model", "gemini-test", "--mode", "llm"]), 0)
            text = (Path(folder) / f"{ID}.llm-calls.jsonl").read_text(encoding="utf-8")
        entries = [json.loads(line) for line in text.splitlines()]
        self.assertEqual(len(entries), 2)  # A rerun adds to the log instead of replacing it.
        self.assertEqual(entries[0]["raw_response"], response)
        self.assertEqual((entries[1]["step"], entries[1]["error"]), ("final notes", None))
        self.assertEqual((entries[1]["tokens"]["input_tokens"], entries[1]["tokens"]["output_tokens"]), (12, 3))
        self.assertNotIn("secret-key", text)

    @patch("beyond_the_video.core.urlopen")
    def test_raw_response_is_saved_when_the_client_rejects_it(self, urlopen):
        response = {"status": "incomplete", "output": [], "usage": {"input_tokens": 9, "output_tokens": 4}}
        urlopen.return_value.__enter__.return_value = io.StringIO(json.dumps(response))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calls.jsonl"
            llm = RecordedLLM(OpenAILLM("test-key", "test", 1), path, "openai")
            for _ in range(2):  # The second call is refused locally, so there is nothing to record.
                with self.assertRaises(ClarityError):
                    llm.generate("instructions", "transcript")
            entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["raw_response"], response)
        self.assertIn("incomplete", entries[0]["error"])
        self.assertEqual(entries[0]["tokens"]["input_tokens"], 9)

    @patch("beyond_the_video.core.urlopen")
    def test_streamed_ollama_response_is_saved_whole(self, urlopen):
        lines = [{"done": False, "message": {"content": "Clear "}},
                 {"done": True, "done_reason": "stop", "message": {"content": "notes"}, "eval_count": 2}]
        urlopen.return_value.__enter__.return_value = io.StringIO("\n".join(map(json.dumps, lines)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calls.jsonl"
            self.assertEqual(RecordedLLM(OllamaLLM("test"), path, "ollama").generate("i", "m"), "Clear notes")
            entry = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(entry["raw_response"]["message"]["content"], "Clear notes")
        self.assertEqual(entry["raw_response"]["done_reason"], "stop")

    def test_bare_timestamps_become_links_except_in_code(self):
        self.assertEqual(link_timestamps("1. A point. [2:25]\n2. Two. [1:02:03, 0:05]", ID),
                         f"1. A point. [2:25](https://youtu.be/{ID}?t=145)\n"
                         f"2. Two. [1:02:03](https://youtu.be/{ID}?t=3723), [0:05](https://youtu.be/{ID}?t=5)")
        for text in ("```python\nx = [1:10]\n```", "Use `[1:10]`.", "Slice x[1:10].", "[2:25](https://youtu.be/x?t=145)",
                     "![1:10](f/1.jpg)"):
            self.assertEqual(link_timestamps(text, ID), text)

    def test_notes_request_every_point_in_the_timestamped_format(self):
        class FakeLLM:
            def generate(self, instructions, material):
                self.instructions = instructions
                return "Main idea. [0:00]\n\n1. A point. [2:25]"

        llm = FakeLLM()
        notes = llm_summary(Transcript(ID, "en", "test", [Segment("Hi", 0), Segment("Bye", 1500)]), llm)
        self.assertIn("roughly 100 numbered points", llm.instructions)
        self.assertIn(f"1. A point. [2:25](https://youtu.be/{ID}?t=145)", notes)

    def test_check_edits_are_applied_and_lists_renumbered(self):
        notes = ("## Topic\n\nMain idea. [1:00]\n\n1. First. [1:00]\n[[snapshot 1:00 | x]]\n2. Wrong. [1:20]\n\n"
                 "> **Beyond the video:** Box. [1:30]\n\n```\n1. code [1:00]\n```\n\n## Next\n\n1. Last. [1:50]")
        reply = "```json\n" + json.dumps({
            "replace": [{"line": 7, "text": "2. Right. [1:20]"}, {"line": 9, "text": "Box edit. [1:30]"},
                        {"line": 12, "text": "Code edit. [1:00]"}, {"line": 99, "text": "Nowhere. [1:00]"}],
            "add": [{"after": 5, "text": "Missing. [1:10]"}, {"after": 7, "text": "No time."},
                    {"after": 7, "text": "Outside this part. [9:00]"}, "junk"]}) + "\n```"
        result, corrected, added = apply_check(notes, reply, 60, 120)
        self.assertEqual((corrected, added), (1, 1))
        self.assertIn("1. First. [1:00]\n[[snapshot 1:00 | x]]\n2. Missing. [1:10]\n3. Right. [1:20]\n", result)
        self.assertIn("> **Beyond the video:** Box. [1:30]\n\n```\n1. code [1:00]\n```\n\n## Next\n\n1. Last. [1:50]", result)
        with self.assertRaises(ClarityError):
            apply_check(notes, "Looks good!", 60, 120)

    def test_each_part_is_checked_and_a_failed_check_keeps_the_notes(self):
        class FakeLLM:
            checks = 0

            def generate(self, instructions, material):
                if "You check learning notes" in instructions:
                    self.checks += 1
                    self.material = json.loads(material)
                    return '{"replace": [], "add": [{"after": 3, "text": "Added. [0:00]"}]}' if self.checks == 1 else "?"
                if "exactly three things" in instructions:
                    return "# Title\n\nOverview."
                return "## Topic\n\n1. A point. [0:00]"

        llm = FakeLLM()
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            notes = llm_summary_in_parts(Transcript(ID, "en", "test", [Segment("Hi", 0), Segment("Bye", 1000)]), llm)
        self.assertEqual(llm.checks, 2)
        self.assertEqual(llm.material["captions"], "[16:40] Bye\n")
        self.assertIn("3| 1. A point.", llm.material["notes"])
        self.assertEqual((notes.count("A point."), notes.count("2. Added.")), (2, 1))
        self.assertIn("this part was not checked", stderr.getvalue())

    @patch("beyond_the_video.core.urlopen")
    def test_only_checks_limit_gemini_thinking(self, urlopen):
        reply = json.dumps({"candidates": [{"content": {"parts": [{"text": '{"replace": [], "add": []}'}]}}]})
        for model, expected in [("gemini-3.8-flash", {"thinkingLevel": "low"}),
                                ("gemini-2.5-flash", {"thinkingBudget": 1024}), ("gemini-2.0-flash", None)]:
            urlopen.reset_mock()
            urlopen.return_value.__enter__.side_effect = lambda *args: io.StringIO(reply)
            with self.subTest(model=model), tempfile.TemporaryDirectory() as folder, \
                    patch("sys.stderr", new_callable=io.StringIO):
                llm = RecordedLLM(GeminiLLM("test-key", model), Path(folder) / "calls.jsonl", "gemini")
                llm_summary_in_parts(Transcript(ID, "en", "test", [Segment("Hi", 0)]), llm)
                sent = [json.loads(call.args[0].data)["generationConfig"].get("thinkingConfig")
                        for call in urlopen.call_args_list]
                self.assertEqual(sent, [None, expected, None])  # Notes, check, recap.

    @patch("beyond_the_video.core.urlopen")
    def test_gemini_model_without_thinking_setting_falls_back(self, urlopen):
        error = HTTPError("https://example.com", 400, "Bad Request", {}, io.BytesIO(
            json.dumps({"error": {"message": "Thinking level is not supported for this model."}}).encode()))
        success = MagicMock()
        success.__enter__.return_value = io.StringIO(json.dumps(
            {"candidates": [{"content": {"parts": [{"text": "Notes"}]}}]}))
        urlopen.side_effect = [error, success]
        llm = GeminiLLM("test-key", "gemini-test")
        llm.low_thinking = True
        self.assertEqual(llm.generate("i", "m"), "Notes")
        self.assertNotIn("thinkingConfig", json.loads(urlopen.call_args.args[0].data)["generationConfig"])

    def test_rerun_continues_after_the_last_finished_part(self):
        steps, failing = [], set()

        class FakeLLM:
            model = "test-model"

            def generate(self, instructions, material):
                if "exactly three things" in instructions:
                    step = "recap"
                elif "sections_already_written" in material:
                    step = "notes " + json.loads(material)["part"][0]
                else:
                    step = "check " + json.loads(material)["captions"].split()[1]
                steps.append(step)
                if step in failing:
                    raise ClarityError("Service unavailable")
                if step == "recap":
                    return "# Title\n\nOverview."
                if step.startswith("check"):
                    return '{"replace": [], "add": []}'
                return f"## Topic {step[-1]}\n\n1. A point. [0:05]"

        def run(root, minutes="8", model="test-model"):
            steps.clear()
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
                    patch("beyond_the_video.cli.GeminiLLM", side_effect=lambda *args: FakeLLM()), \
                    patch.object(FakeLLM, "model", model), \
                    patch("sys.stdout", new_callable=io.StringIO), \
                    patch("sys.stderr", new_callable=io.StringIO) as stderr:
                code = main([ID, "--transcript", str(root / "input.json"), "--output", str(root), "--provider", "gemini",
                             "--model", model, "--mode", "llm", "--part-minutes", minutes])
            return code, list(steps), stderr.getvalue()

        everything = ["notes 1", "check One", "notes 2", "check Two", "recap"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "input.json").write_text(json.dumps([{"text": "One", "start": 0}, {"text": "Two", "start": 900}]))
            saved = root / f"{ID}.parts.json"

            failing = {"notes 2"}
            code, sent, errors = run(root)
            self.assertEqual((code, sent), (1, everything[:3]))
            self.assertIn("Run the same command again", errors)
            self.assertFalse((root / f"{ID}.summary.md").exists())

            failing = set()
            self.assertEqual(run(root, model="other-model")[1], everything)  # Another model shares nothing.

            failing = {"notes 2"}
            run(root)
            failing = set()
            code, sent, errors = run(root)
            self.assertEqual((code, sent), (0, everything[2:]))
            self.assertIn("Reusing saved notes for part 1 of 2", errors)
            notes = (root / f"{ID}.summary.md").read_text(encoding="utf-8")
            self.assertLess(notes.index("## Topic 1"), notes.index("## Topic 2"))
            self.assertFalse(saved.exists())
            self.assertEqual(run(root)[1], everything)  # A finished run is not reused.

            failing = {"check One", "recap"}
            self.assertEqual(run(root)[0], 0)
            self.assertTrue(saved.exists())
            failing = set()
            self.assertEqual(run(root)[1], ["check One", "recap"])

            saved.write_text('{"parts": {"key"', encoding="utf-8")  # A damaged file is ignored.
            self.assertEqual(run(root)[1], everything)

    def test_unwritable_part_store_does_not_stop_the_notes(self):
        class FakeLLM:
            def generate(self, instructions, material):
                return "## Topic\n\n1. A point. [0:05]"

        with tempfile.TemporaryDirectory() as folder, patch("sys.stderr", new_callable=io.StringIO) as stderr:
            store = PartStore(Path(folder))
            notes = llm_summary_in_parts(Transcript(ID, "en", "test", [Segment("Hi", 0)]), FakeLLM(), check=False,
                                         store=store)
        self.assertIn("A point.", notes)
        self.assertIn("could not save this part", stderr.getvalue())

    def test_parts_survive_a_failed_recap(self):
        class FakeLLM:
            def generate(self, instructions, material):
                if "exactly three things" in instructions:
                    raise ClarityError("Quota exceeded")
                return "## Topic\n\n1. A point. [0:05]"

        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            notes = llm_summary_in_parts(Transcript(ID, "en", "test", [Segment("Hi", 0), Segment("Bye", 1000)]),
                                         FakeLLM())
        self.assertEqual(notes.count("1. A point."), 2)
        self.assertIn("Quota exceeded", stderr.getvalue())

    def test_unwritable_log_does_not_lose_the_response(self):
        class FakeLLM:
            def generate(self, instructions, material):
                return "Notes"

        with tempfile.TemporaryDirectory() as folder, patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.assertEqual(RecordedLLM(FakeLLM(), Path(folder), "test").generate("i", "m"), "Notes")
        self.assertIn("could not save the raw LLM response", stderr.getvalue())

    def test_nvidia_cli_defaults_to_nemotron_model(self):
        class FakeLLM:
            model = "nvidia/nemotron-3.5-super-vl-120b-a12b"

            def generate(self, instructions, material):
                return "NVIDIA notes"

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "input.json"
            path.write_text(json.dumps([{"text": "A queue processes work in order.", "start": 1}]))
            with patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"}, clear=False), \
                    patch("beyond_the_video.cli.NvidiaLLM", return_value=FakeLLM()) as nvidia, \
                    patch("sys.stdout", new_callable=io.StringIO), \
                    patch("sys.stderr", new_callable=io.StringIO):
                code = main([ID, "--transcript", str(path), "--output", str(root / "out"),
                             "--provider", "nvidia", "--mode", "llm"])
            self.assertEqual(code, 0)
            nvidia.assert_called_once_with("test-key", "nvidia/nemotron-3.5-super-vl-120b-a12b", 40,
                                           "https://integrate.api.nvidia.com/v1")

    @patch("beyond_the_video.cli.fetch_transcript")
    def test_batch_continues_after_failure(self, fetch):
        fetch.side_effect = [ClarityError("Unavailable"), Transcript("abcdefghijk", "en", "test", [Segment("Hi", 0)])]
        with tempfile.TemporaryDirectory() as folder, patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
            code = main([ID, "abcdefghijk", "--output", folder])
            self.assertEqual(code, 1)
            self.assertTrue((Path(folder) / "abcdefghijk.summary.md").exists())


if __name__ == "__main__":
    unittest.main()
