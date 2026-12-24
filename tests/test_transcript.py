import json
import tempfile
import unittest
from pathlib import Path

from beyond_the_video.errors import ClarityError
from beyond_the_video.exports import save_summary
from beyond_the_video.transcript import (Segment, Transcript, chunk_transcript, clean_segments, load_transcript,
                                         save_transcript, timestamp, video_id)

ID = "NuWRAiYnjxw"


class TranscriptTests(unittest.TestCase):
    def test_supported_urls(self):
        for value in [ID, f"https://youtu.be/{ID}?t=20", f"https://www.youtube.com/watch?v={ID}&list=abc",
                      f"youtube.com/shorts/{ID}", f"https://m.youtube.com/live/{ID}", f"https://youtube.com/embed/{ID}"]:
            with self.subTest(value=value):
                self.assertEqual(video_id(value), ID)

    def test_rejects_unrelated_hosts_and_non_video_urls(self):
        for value in [f"https://evil.test/watch?v={ID}", f"https://youtube.com.evil.test/watch?v={ID}",
                      "https://youtube.com/playlist?list=123", "https://youtube.com/@test", "bad", f"ftp://youtu.be/{ID}"]:
            with self.subTest(value=value), self.assertRaises(ClarityError):
                video_id(value)

    def test_cleaning_and_validation(self):
        self.assertEqual(clean_segments([{"text": "<i>A &amp; B</i>\n", "start": 1}]), [Segment("A & B", 1)])
        for rows in [[], None, [{}], [{"text": 7, "start": 0}], [{"text": "a", "start": -1}],
                     [{"text": "a", "start": float("nan")}], [{"text": "a", "start": 3}, {"text": "b", "start": 1}]]:
            with self.subTest(rows=rows), self.assertRaises(ClarityError):
                clean_segments(rows)

    def test_chunking_preserves_all_text_and_bounds(self):
        segments = [Segment("a" * 700, 0), Segment("end of the video", 100)]
        chunks = chunk_transcript(segments, 128)
        self.assertTrue(all(len(chunk) <= 128 for chunk in chunks))
        self.assertEqual(sum(chunk.count("a") for chunk in chunks), 700)
        self.assertIn("end of the video", chunks[-1])
        self.assertTrue(all(chunk for chunk in chunks))

    def test_timestamp_hours(self):
        self.assertEqual(timestamp(3661.5), "1:01:01")

    def test_roundtrip_and_id_mismatch(self):
        transcript = Transcript(ID, "hi", "test", [Segment("Hello", 0), Segment("End", 5)])
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            path = save_transcript(transcript, output)
            loaded = load_transcript(path, ID)
            self.assertEqual(loaded.segments, transcript.segments)
            with self.assertRaises(ClarityError):
                load_transcript(path, "abcdefghijk")
            markdown = save_summary(transcript, "Summary", "basic", output)
            self.assertIn("Summary", markdown.read_text(encoding="utf-8"))
            self.assertIn("<main><p>Summary</p></main>",
                          (output / f"{ID}.summary.html").read_text(encoding="utf-8"))
            self.assertEqual(json.loads((output / f"{ID}.summary.json").read_text())["segment_count"], 2)


if __name__ == "__main__":
    unittest.main()
