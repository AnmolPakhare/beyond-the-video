import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from beyond_the_video.cli import main
from beyond_the_video.errors import ClarityError
from beyond_the_video.transcript import Segment, Transcript

ID = "NuWRAiYnjxw"


class CommandLineTests(unittest.TestCase):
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
                    patch("beyond_the_video.llm.factory.OllamaLLM", return_value=FakeLLM()) as ollama, \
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
                    patch("beyond_the_video.llm.transport.urlopen") as urlopen, \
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
                    patch("beyond_the_video.llm.transport.urlopen") as urlopen, \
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
                    patch("beyond_the_video.llm.factory.NvidiaLLM", return_value=FakeLLM()) as nvidia, \
                    patch("sys.stdout", new_callable=io.StringIO), \
                    patch("sys.stderr", new_callable=io.StringIO):
                code = main([ID, "--transcript", str(path), "--output", str(root / "out"),
                             "--provider", "nvidia", "--mode", "llm"])
            self.assertEqual(code, 0)
            nvidia.assert_called_once_with("test-key", "nvidia/nemotron-3.5-super-vl-120b-a12b", 40,
                                           "https://integrate.api.nvidia.com/v1")

    def test_claude_cli_defaults_to_haiku(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            path.write_text(json.dumps([{"text": "A queue processes work in order.", "start": 1}]))
            args = [ID, "--transcript", str(path), "--output", folder, "--provider", "claude", "--mode", "llm"]
            with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}, clear=True), \
                    patch("beyond_the_video.llm.factory.ClaudeLLM") as claude, \
                    patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
                claude.return_value.generate.side_effect = ClarityError("Stop here")
                main(args)
            claude.assert_called_once_with("test-key", "claude-haiku-5-5", 40)
            with patch.dict(os.environ, {}, clear=True), patch("sys.stderr", new_callable=io.StringIO) as stderr, \
                    self.assertRaises(SystemExit):
                main(args)
            self.assertIn("ANTHROPIC_API_KEY", stderr.getvalue())

    @patch("beyond_the_video.cli.fetch_transcript")
    def test_batch_continues_after_failure(self, fetch):
        fetch.side_effect = [ClarityError("Unavailable"), Transcript("abcdefghijk", "en", "test", [Segment("Hi", 0)])]
        with tempfile.TemporaryDirectory() as folder, patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
            code = main([ID, "abcdefghijk", "--output", folder])
            self.assertEqual(code, 1)
            self.assertTrue((Path(folder) / "abcdefghijk.summary.md").exists())


if __name__ == "__main__":
    unittest.main()
