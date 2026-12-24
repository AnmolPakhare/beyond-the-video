import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from beyond_the_video.errors import ClarityError, ImageInputUnavailable
from beyond_the_video.llm.nvidia import NvidiaLLM


class NvidiaTests(unittest.TestCase):
    @patch("beyond_the_video.llm.transport.urlopen")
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

    @patch("beyond_the_video.llm.transport.time.sleep")
    @patch("beyond_the_video.llm.transport.urlopen")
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

    @patch("beyond_the_video.llm.transport.time.sleep")
    @patch("beyond_the_video.llm.transport.urlopen")
    def test_nvidia_other_503_retries_then_includes_server_message(self, urlopen, sleep):
        urlopen.side_effect = [HTTPError(
            "https://integrate.api.nvidia.com/v1/chat/completions", 503, "Service Unavailable", {},
            io.BytesIO(b'{"error":{"message":"model is overloaded"}}')) for _ in range(5)]
        with self.assertRaises(ClarityError) as caught:
            NvidiaLLM("test-key", "nvidia/test").generate("instructions", "transcript")
        self.assertIn("model is overloaded", str(caught.exception))
        self.assertEqual(urlopen.call_count, 5)

    @patch("beyond_the_video.llm.transport.urlopen")
    def test_nvidia_records_token_usage(self, urlopen):
        response = {"choices": [{"message": {"content": "Notes"}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30}}
        urlopen.return_value.__enter__.return_value = io.StringIO(json.dumps(response))
        llm = NvidiaLLM("test-key", "nvidia/test")
        llm.generate("instructions", "transcript")
        self.assertEqual((llm.usage["input_tokens"], llm.usage["output_tokens"]), (120, 30))


if __name__ == "__main__":
    unittest.main()
