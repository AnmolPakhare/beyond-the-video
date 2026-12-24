import io
import json
import unittest
from unittest.mock import patch

from beyond_the_video.errors import ClarityError
from beyond_the_video.llm.openai import OpenAILLM


class OpenAITests(unittest.TestCase):
    @patch("beyond_the_video.llm.transport.urlopen")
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

    @patch("beyond_the_video.llm.transport.urlopen")
    def test_incomplete_response_rejected(self, urlopen):
        urlopen.return_value.__enter__.return_value = io.StringIO('{"status":"incomplete","output":[]}')
        with self.assertRaisesRegex(ClarityError, "incomplete"):
            OpenAILLM("test", "test").generate("x", "y")


if __name__ == "__main__":
    unittest.main()
