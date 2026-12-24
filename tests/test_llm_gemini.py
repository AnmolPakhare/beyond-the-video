import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from beyond_the_video.llm import RecordedLLM, format_usage
from beyond_the_video.llm.gemini import GeminiLLM
from beyond_the_video.summaries import llm_summary_in_parts
from beyond_the_video.transcript import Segment, Transcript

ID = "NuWRAiYnjxw"


class GeminiTests(unittest.TestCase):
    @patch("beyond_the_video.llm.transport.urlopen")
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

    @patch("beyond_the_video.llm.transport.urlopen")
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

    @patch("beyond_the_video.llm.transport.urlopen")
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

    @patch("beyond_the_video.llm.transport.urlopen")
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


if __name__ == "__main__":
    unittest.main()
