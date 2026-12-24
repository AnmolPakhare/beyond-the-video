import io
import json
import unittest
from unittest.mock import patch

from beyond_the_video.checks import apply_check
from beyond_the_video.errors import ClarityError
from beyond_the_video.prompts import LEAVE_OUT, MISHEARD
from beyond_the_video.summaries import llm_summary_in_parts
from beyond_the_video.transcript import Segment, Transcript

ID = "NuWRAiYnjxw"


class CheckTests(unittest.TestCase):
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

    def test_check_cannot_bring_in_a_word_the_captions_misheard(self):
        notes = "## Engines\n\nMain idea. [1:00]\n\n1. prime-rl is async-only. [1:10]\n2. verl is async. [1:50]"
        captions = "[1:08] Prime RL is a\n[1:10] sync only.\n[1:50] verl is sync by default.\n"
        reply = json.dumps({"replace": [{"line": 5, "text": "prime-rl is sync-only. [1:10]"},
                                        {"line": 6, "text": "verl is sync. [1:50]"}]})
        result, corrected, _ = apply_check(notes, reply, 60, 120, captions)
        self.assertEqual(corrected, 1)
        self.assertIn("1. prime-rl is async-only. [1:10]\n2. verl is sync. [1:50]", result)
        # The same word can still be corrected in other ways.
        reply = json.dumps({"replace": [{"line": 5, "text": "prime-rl is async-only and masks tokens. [1:10]"}]})
        self.assertEqual(apply_check(notes, reply, 60, 120, captions)[1], 1)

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

    def test_check_sees_the_captions_around_its_part(self):
        checks = []

        class FakeLLM:
            def generate(self, instructions, material):
                if "You check learning notes" in instructions:
                    checks.append((instructions, json.loads(material)))
                    return '{"replace": [], "add": []}'
                return "## Topic\n\nIdea.\n\n1. Point. [0:00]"

        segments = [Segment(word, start) for word, start in (("One", 0), ("Edge", 58), ("Two", 61), ("Last", 119))]
        with patch("sys.stderr", new_callable=io.StringIO):
            llm_summary_in_parts(Transcript(ID, "en", "test", segments), FakeLLM(), minutes=1)
        first, second = (material for _, material in checks)
        self.assertEqual((first["context_before"], first["context_after"]), ("", "[1:01] Two\n"))
        self.assertEqual(first["captions"], "[0:00] One\n[0:58] Edge\n")
        self.assertEqual(second["context_before"], "[0:58] Edge\n")
        self.assertIn("| 1. Point.", first["notes"])
        self.assertIn("which you cannot see", checks[0][0])
        self.assertIn(MISHEARD, checks[0][0])
        self.assertIn(LEAVE_OUT, checks[0][0])  # Otherwise the check adds back what the notes leave out.


if __name__ == "__main__":
    unittest.main()
