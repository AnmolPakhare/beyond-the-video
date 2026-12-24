import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from beyond_the_video.errors import ClarityError
from beyond_the_video.llm import RecordedLLM
from beyond_the_video.llm.ollama import OllamaLLM
from beyond_the_video.llm.openai import OpenAILLM


class RecordingTests(unittest.TestCase):
    @patch("beyond_the_video.llm.transport.urlopen")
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

    @patch("beyond_the_video.llm.transport.urlopen")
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

    def test_unwritable_log_does_not_lose_the_response(self):
        class FakeLLM:
            def generate(self, instructions, material):
                return "Notes"

        with tempfile.TemporaryDirectory() as folder, patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.assertEqual(RecordedLLM(FakeLLM(), Path(folder), "test").generate("i", "m"), "Notes")
        self.assertIn("could not save the raw LLM response", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
