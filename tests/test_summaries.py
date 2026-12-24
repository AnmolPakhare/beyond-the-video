import unittest

from beyond_the_video.prompts import DIRECT_STYLE, LEAVE_OUT, MISHEARD
from beyond_the_video.summaries import llm_summary
from beyond_the_video.transcript import Segment, Transcript, chunk_transcript

ID = "NuWRAiYnjxw"


class SummaryTests(unittest.TestCase):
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

    def test_notes_request_every_point_in_the_timestamped_format(self):
        class FakeLLM:
            def generate(self, instructions, material):
                self.instructions = instructions
                return "Main idea. [0:00]\n\n1. A point. [2:25]"

        llm = FakeLLM()
        notes = llm_summary(Transcript(ID, "en", "test", [Segment("Hi", 0), Segment("Bye", 1500)]), llm)
        self.assertIn("roughly 100 numbered points", llm.instructions)
        self.assertIn(DIRECT_STYLE, llm.instructions)
        self.assertIn(LEAVE_OUT, llm.instructions)
        self.assertIn(MISHEARD, llm.instructions)
        self.assertNotIn("{language}", llm.instructions)
        self.assertIn(f"1. A point. [2:25](https://youtu.be/{ID}?t=145)", notes)


if __name__ == "__main__":
    unittest.main()
