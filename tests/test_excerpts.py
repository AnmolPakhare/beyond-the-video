import unittest

from beyond_the_video.excerpts import basic_summary
from beyond_the_video.transcript import Segment, Transcript

ID = "NuWRAiYnjxw"


class ExcerptTests(unittest.TestCase):
    def test_basic_covers_end_and_has_real_links(self):
        transcript = Transcript(ID, "en", "test", [Segment(f"topic{i} " * 70, i * 10) for i in range(32)])
        result = basic_summary(transcript)
        self.assertIn("https://youtu.be/" + ID, result)
        self.assertIn("?t=280", result)
        self.assertIn("does not rewrite", result)


if __name__ == "__main__":
    unittest.main()
