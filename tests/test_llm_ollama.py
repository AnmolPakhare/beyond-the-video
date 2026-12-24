import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from beyond_the_video.errors import ClarityError
from beyond_the_video.llm.ollama import OllamaLLM


class OllamaTests(unittest.TestCase):
    @patch("beyond_the_video.llm.transport.urlopen")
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

    @patch("beyond_the_video.llm.transport.urlopen")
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

    @patch("beyond_the_video.llm.transport.urlopen")
    def test_ollama_http_error_includes_server_message(self, urlopen):
        urlopen.side_effect = HTTPError(
            "http://localhost:11434/api/chat", 400, "Bad Request", {},
            io.BytesIO(b'{"error":"model context window is too small"}'))
        with self.assertRaises(ClarityError) as caught:
            OllamaLLM("llama-test").generate("instructions", "transcript")
        self.assertIn("HTTP 400", str(caught.exception))
        self.assertIn("model context window is too small", str(caught.exception))

    @patch("beyond_the_video.llm.transport.urlopen", side_effect=URLError("Connection refused"))
    def test_ollama_connection_error_includes_reason(self, _urlopen):
        with self.assertRaises(ClarityError) as caught:
            OllamaLLM("llama-test").generate("instructions", "transcript")
        self.assertIn("Connection refused", str(caught.exception))
        self.assertIn("restart it", str(caught.exception))

    @patch("beyond_the_video.llm.transport.urlopen", side_effect=URLError(TimeoutError("timed out")))
    def test_ollama_timeout_suggests_reducing_workload(self, _urlopen):
        with self.assertRaises(ClarityError) as caught:
            OllamaLLM("llama-test").generate("instructions", "transcript")
        self.assertIn("did not return data within 10 minutes", str(caught.exception))
        self.assertIn("--chunk-size 6000", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
