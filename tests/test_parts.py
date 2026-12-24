import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from beyond_the_video.cli import main
from beyond_the_video.errors import ClarityError
from beyond_the_video.parts import PartStore, tidy_headings
from beyond_the_video.summaries import llm_summary_in_parts
from beyond_the_video.transcript import Segment, Transcript

ID = "NuWRAiYnjxw"


class PartTests(unittest.TestCase):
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
                    patch("beyond_the_video.llm.factory.GeminiLLM", side_effect=lambda *args: FakeLLM()), \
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

    def test_headings_get_one_format(self):
        notes = ("## Bug [21:53]\n\nIt hides. [21:55]\n\n## Loop. [0:05]\n\n`run` repeats.\n\n1. Point. [0:07]\n\n"
                 "## A sentence. [1:00]\n1. Point. [1:01]\n\n## Wait...\n\n```md\n## Code. [2:00]\n```\n\n### Sub [2:05]")
        self.assertEqual(tidy_headings(notes),
                         "## Bug\n\nIt hides. [21:55]\n\n## Loop\n\n`run` repeats. [0:05]\n\n1. Point. [0:07]\n\n"
                         "## A sentence\n1. Point. [1:01]\n\n## Wait...\n\n```md\n## Code. [2:00]\n```\n\n### Sub [2:05]")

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


if __name__ == "__main__":
    unittest.main()
