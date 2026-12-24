import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from beyond_the_video.errors import ClarityError
from beyond_the_video.llm import format_usage
from beyond_the_video.llm.claude import ClaudeLLM


class ClaudeTests(unittest.TestCase):
    @staticmethod
    def claude_reply(text="Notes", stop="end_turn", **extra):
        content = [{"type": "thinking", "thinking": "", "signature": "x"}]
        content += [{"type": "text", "text": text}] if text else []
        return io.StringIO(json.dumps({"content": content, "stop_reason": stop, "usage": {
            "input_tokens": 1300, "output_tokens": 250, "output_tokens_details": {"thinking_tokens": 50}}, **extra}))

    @patch("beyond_the_video.llm.transport.urlopen")
    def test_claude_api_contract_usage_and_images(self, urlopen):
        urlopen.return_value.__enter__.side_effect = lambda *args: self.claude_reply()
        llm = ClaudeLLM("test-key", "claude-haiku-5-5")
        with tempfile.TemporaryDirectory() as folder:
            frame = Path(folder) / "1.jpg"
            frame.write_bytes(b"jpeg")
            self.assertEqual(llm.generate_images("instructions", "transcript", [(65, frame)]), "Notes")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(request.get_header("X-api-key"), "test-key")
        self.assertEqual(request.get_header("Anthropic-version"), "2026-10-21")
        self.assertEqual((payload["model"], payload["system"]), ("claude-haiku-5-5", "instructions"))
        self.assertEqual(payload["output_config"], {"effort": "medium"})
        self.assertFalse({"thinking", "temperature", "top_p"} & set(payload))
        label, image, text = payload["messages"][0]["content"]
        self.assertIn("[1:05]", label["text"])
        self.assertEqual(image["source"], {"type": "base64", "media_type": "image/jpeg", "data": "anBlZw=="})
        self.assertEqual(text, {"type": "text", "text": "transcript"})
        self.assertEqual(format_usage(llm.usage), "1 requests, 1,300 input tokens, 200 output tokens (+50 thinking)")
        llm.low_thinking = True
        llm.generate("i", "m")
        self.assertEqual(json.loads(urlopen.call_args.args[0].data)["output_config"], {"effort": "low"})

    @patch("beyond_the_video.llm.transport.urlopen")
    def test_claude_stop_reasons(self, urlopen):
        for reply, message in [
                (self.claude_reply("Partial", "refusal", stop_details={"category": "cyber"}), r"declined.*\(cyber\)"),
                (self.claude_reply("", "max_tokens"), "output limit"), (self.claude_reply(""), "no summary text")]:
            urlopen.return_value.__enter__.return_value = reply
            with self.subTest(message=message), self.assertRaisesRegex(ClarityError, message):
                ClaudeLLM("test-key", "test").generate("i", "m")
        urlopen.return_value.__enter__.return_value = self.claude_reply("Cut", "max_tokens")
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.assertEqual(ClaudeLLM("test-key", "test").generate("i", "m"), "Cut")
        self.assertIn("may be cut off", stderr.getvalue())

    @patch("beyond_the_video.llm.transport.time.sleep")
    @patch("beyond_the_video.llm.transport.urlopen")
    def test_claude_errors(self, urlopen, sleep):
        def error(code, message):
            return HTTPError("https://api.anthropic.com", code, "x", {}, io.BytesIO(
                json.dumps({"type": "error", "error": {"type": "x", "message": message}}).encode()))

        success = MagicMock()
        success.__enter__.side_effect = lambda *args: self.claude_reply()
        # Older models have no effort setting, and an overloaded service is worth another try.
        urlopen.side_effect = [error(400, "This model does not support the effort parameter."),
                               error(529, "Overloaded"), success]
        with patch("sys.stderr", new_callable=io.StringIO):
            self.assertEqual(ClaudeLLM("test-key", "claude-haiku-4-5").generate("i", "m"), "Notes")
        self.assertNotIn("output_config", json.loads(urlopen.call_args.args[0].data))
        self.assertEqual(sleep.call_count, 1)
        urlopen.side_effect = [error(400, "Your credit balance is too low.")]
        with self.assertRaisesRegex(ClarityError, "credit balance is too low"):
            ClaudeLLM("secret-key", "test").generate("i", "m")


if __name__ == "__main__":
    unittest.main()
