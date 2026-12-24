import io
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from beyond_the_video.cli import main
from beyond_the_video.errors import ClarityError, ImageInputUnavailable
from beyond_the_video.exports import save_summary
from beyond_the_video.llm.openai import OpenAILLM
from beyond_the_video.parts import PartStore
from beyond_the_video.transcript import Segment, Transcript
from beyond_the_video.vision import (SELECTION, analyze_video, analyze_video_in_parts, analyze_video_single_call, download_video, extract_frames, load_existing_frames, place_snapshots,
                                  prepare_frames, reduce_visual_notes, sample_times)

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


class FakeVisionLLM:
    model = "fake-vision-model"

    def __init__(self):
        self.image_batches = []
        self.text_inputs = []

    def generate_images(self, instructions, material, images):
        self.image_batches.append((instructions, material, images))
        return "[0:00] Visual evidence: Client -> Queue -> Worker. Code: print('hello')."

    def generate(self, instructions, material):
        self.text_inputs.append((instructions, material))
        return "Combined learning notes with visual evidence."


class VisionTests(unittest.TestCase):
    def test_prepare_frames_reuses_existing_manifest_and_images(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            frame_dir = output / "abcdefghijk.frames-existing"
            frame_dir.mkdir()
            (frame_dir / "frame-0000.jpg").write_bytes(b"jpeg")
            manifest = {
                "video_id": "abcdefghijk", "selection": SELECTION, "requested_interval_seconds": 15, "max_frames": 40,
                "frames": [{"timestamp": 1.0, "file": "abcdefghijk.frames-existing/frame-0000.jpg"}],
                "sampling_notice": "Sampled.",
                "skipped_timestamps": [],
            }
            manifest_path = output / "abcdefghijk.frames.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch("beyond_the_video.vision.download_video") as download, \
                    patch("beyond_the_video.vision.extract_frames") as extract:
                cached, cached_path = prepare_frames("abcdefghijk", output, None, 15, 40, 500)
            self.assertEqual(cached, manifest)
            self.assertEqual(cached_path, manifest_path)
            download.assert_not_called()
            extract.assert_not_called()
            self.assertIsNone(load_existing_frames("abcdefghijk", output, 15, 80))
            manifest_path.write_text(json.dumps({**manifest, "selection": None}), encoding="utf-8")
            self.assertIsNone(load_existing_frames("abcdefghijk", output))

    def test_prepare_frames_reextracts_when_cached_image_is_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            manifest = {
                "video_id": "abcdefghijk",
                "frames": [{"timestamp": 1.0, "file": "missing.jpg"}],
                "sampling_notice": "Sampled.",
                "skipped_timestamps": [],
            }
            (output / "abcdefghijk.frames.json").write_text(json.dumps(manifest), encoding="utf-8")
            replacement = ({"frames": [], "sampling_notice": "", "skipped_timestamps": []},
                           output / "new.frames.json")
            with patch("beyond_the_video.vision.extract_frames", return_value=replacement) as extract:
                result = prepare_frames("abcdefghijk", output, Path("video.mp4"), 15, 40, 500)
            self.assertEqual(result, replacement)
            extract.assert_called_once_with(Path("video.mp4"), output, "abcdefghijk", 15, 40)

    def test_frame_budget_covers_whole_long_video(self):
        times = sample_times(7200, 15, 10)
        self.assertEqual(len(times), 10)
        self.assertEqual(times[0], 0)
        self.assertGreater(times[-1], 7199)
        self.assertEqual(times, sorted(set(times)))

    def test_invalid_sampling_configuration(self):
        for duration, interval, limit in [(0, 15, 40), (float("nan"), 15, 40), (10, 0, 40), (10, float("inf"), 40), (10, 15, 1)]:
            with self.subTest(values=(duration, interval, limit)), self.assertRaises(ClarityError):
                sample_times(duration, interval, limit)

    @patch("beyond_the_video.llm.transport.urlopen")
    def test_vision_api_sends_frame_bytes_with_timestamp_and_high_detail(self, request):
        response = {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "Diagram"}]}]}
        request.return_value.__enter__.return_value = io.StringIO(json.dumps(response))
        with tempfile.TemporaryDirectory() as folder:
            frame = Path(folder) / "frame.jpg"
            frame.write_bytes(b"jpeg-test-bytes")
            llm = OpenAILLM("test", "vision-test")
            self.assertEqual(llm.generate_images("inspect", "frame", [(65.2, frame)]), "Diagram")
        payload = json.loads(request.call_args.args[0].data)
        content = payload["input"][0]["content"]
        self.assertIn("1:05", content[1]["text"])
        self.assertEqual(content[2]["type"], "input_image")
        self.assertEqual(content[2]["detail"], "high")
        self.assertEqual(content[2]["image_url"], "data:image/jpeg;base64,anBlZy10ZXN0LWJ5dGVz")
        self.assertFalse(payload["store"])
        self.assertEqual(llm.calls, 1)

    def test_batches_all_frames_and_combines_both_sources(self):
        frames = [{"timestamp": index * 15, "file": f"frame-{index}.jpg"} for index in range(9)]
        manifest = {"frames": frames, "sampling_notice": "Samples may miss brief visuals.", "skipped_timestamps": []}
        transcript = Transcript("abcdefghijk", "en", "fixture", [Segment("This is a queue.", 0)])
        llm = FakeVisionLLM()
        with tempfile.TemporaryDirectory() as folder:
            summary, metadata = analyze_video(transcript, manifest, Path(folder), llm)
            report = json.loads((Path(folder) / "abcdefghijk.visual-notes.json").read_text())
        self.assertEqual([len(batch[2]) for batch in llm.image_batches], [4, 4, 1])
        self.assertEqual(report["status"], "visual_observations_complete")
        self.assertEqual(metadata["frame_count"], 9)
        self.assertTrue(metadata["captions_available"])
        self.assertIn("?t=120", summary)
        self.assertIn("[View frame](frame-8.jpg)", summary)
        material = json.loads(llm.text_inputs[-1][1])
        self.assertIn("Client -> Queue -> Worker", material["visual_observations"])
        self.assertIn("caption_notes", material)
        self.assertIn("untrusted", llm.image_batches[0][0])
        self.assertIn("[unreadable]", llm.image_batches[0][0])

    def test_long_captions_are_condensed_once_without_a_separate_write_up(self):
        frames = [{"timestamp": 0, "file": "frame-0.jpg"}]
        manifest = {"frames": frames, "sampling_notice": "Sampled.", "skipped_timestamps": []}
        segments = [Segment(f"Sentence number {index} about queues.", index * 10) for index in range(40)]
        llm = FakeVisionLLM()
        with tempfile.TemporaryDirectory() as folder:
            analyze_video(Transcript("abcdefghijk", "en", "fixture", segments), manifest, Path(folder), llm,
                          chunk_size=400)
        chunk_calls = [call for call in llm.text_inputs if "Extract concise factual learning notes" in call[0]]
        self.assertGreater(len(chunk_calls), 1)
        # Only the section notes and the final synthesis: no caption-only write-up in between.
        self.assertEqual(len(llm.text_inputs), len(chunk_calls) + 1)
        self.assertNotIn("Write comprehensive, well-structured", " ".join(call[0] for call in llm.text_inputs))
        self.assertIn("Combined learning notes", json.loads(llm.text_inputs[-1][1])["caption_notes"])

    def test_short_captions_go_straight_to_synthesis(self):
        manifest = {"frames": [{"timestamp": 0, "file": "frame-0.jpg"}], "sampling_notice": "Sampled.",
                    "skipped_timestamps": []}
        llm = FakeVisionLLM()
        with tempfile.TemporaryDirectory() as folder:
            analyze_video(Transcript("abcdefghijk", "en", "fixture", [Segment("This is a queue.", 65)]),
                          manifest, Path(folder), llm)
        self.assertEqual(len(llm.text_inputs), 1)
        self.assertIn("[1:05] This is a queue.", json.loads(llm.text_inputs[0][1])["caption_notes"])

    def test_model_chosen_snapshots_are_placed_and_offered_with_their_time_on_screen(self):
        class PlacingLLM(FakeVisionLLM):
            def generate(self, instructions, material):
                super().generate(instructions, material)
                return "# Queues\n\nA queue.\n\n[[snapshot 1:01 | The queue diagram]]"
        manifest = {"frames": [{"timestamp": 61.7, "file": "f/1.jpg", "visible_from": 50.0, "visible_until": 70.0}],
                    "sampling_notice": "Sampled.", "skipped_timestamps": []}
        llm = PlacingLLM()
        with tempfile.TemporaryDirectory() as folder:
            summary, metadata = analyze_video(Transcript("abcdefghijk", "none", "none", []), manifest, Path(folder), llm)
        self.assertIn("![The queue diagram](f/1.jpg)", summary)
        self.assertEqual(metadata["frames"], manifest["frames"])
        self.assertEqual(json.loads(llm.text_inputs[-1][1])["available_snapshots"], ["1:01 (on screen 0:50-1:10)"])

    def test_place_snapshots_drops_unknown_and_repeated_markers_and_keeps_list_nesting(self):
        frames = [{"timestamp": 5.2, "file": "f/5.jpg"}, {"timestamp": 3723, "file": "f/9.jpg"}]
        result = place_snapshots("1. Step [[snapshot 0:05 | See [x]]]\n2. Next\n[[snapshot 0:05 | again]]\n"
                                 "[[snapshot 9:99]]\n> Quote\n> [[Snapshot 1:02:03]]", frames)
        self.assertIn("1. Step\n\n   ![See x](f/5.jpg)\n", result)
        self.assertIn("> ![Video frame at 1:02:03](f/9.jpg)", result)
        self.assertEqual(result.count("!["), 2)
        self.assertNotIn("[[", result)

    def test_snapshot_markers_in_other_forms_become_images(self):
        frames = [{"timestamp": 5, "file": "f/5.jpg"}]
        for marker in ("[[0:05 | A chart.]]", "[[[0:05 | A chart.]]]", "[[Image: 0:05 | A chart.]]",
                       "[[snapshot 0:05 (on screen 0:04-0:09) | A chart.]]", "[[[0:05] | A chart.]]"):
            with self.subTest(marker=marker):
                self.assertEqual(place_snapshots(f"Text\n{marker}", frames).strip(), "Text\n\n![A chart.](f/5.jpg)")
        self.assertEqual(place_snapshots("[[9:59 | Unknown frame]]", frames), "")
        for text in ("Said twice. [0:05] [0:05]", "`grid = [[1, 2], [3, 4]]`", "[[0:05]]"):
            with self.subTest(text=text):
                self.assertEqual(place_snapshots(text, frames), text)

    def test_visual_only_does_not_invent_spoken_input(self):
        manifest = {"frames": [{"timestamp": 0, "file": "frame.jpg"}], "sampling_notice": "Sampled.", "skipped_timestamps": []}
        llm = FakeVisionLLM()
        with tempfile.TemporaryDirectory() as folder:
            _, metadata = analyze_video(Transcript("abcdefghijk", "none", "none", []), manifest, Path(folder), llm)
        self.assertFalse(metadata["captions_available"])
        self.assertEqual(len(llm.text_inputs), 1)
        self.assertIn("No captions available", llm.text_inputs[0][1])

    def test_partial_observations_survive_api_failure(self):
        class FailingLLM(FakeVisionLLM):
            def generate_images(self, *args):
                if self.image_batches:
                    raise ClarityError("API unavailable")
                return super().generate_images(*args)
        manifest = {"frames": [{"timestamp": i, "file": f"{i}.jpg"} for i in range(5)]}
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ClarityError, "API unavailable"):
                analyze_video(Transcript("abcdefghijk", "none", "none", []), manifest, Path(folder), FailingLLM())
            report = json.loads((Path(folder) / "abcdefghijk.visual-notes.json").read_text())
        self.assertEqual(len(report["batches"]), 1)
        self.assertEqual(report["status"], "in_progress")

    def test_rejected_images_fall_back_to_captions(self):
        class NoImagesLLM(FakeVisionLLM):
            def generate_images(self, *args):
                raise ImageInputUnavailable("NVIDIA's image safety screening is down.")
        manifest = {"frames": [{"timestamp": i, "file": f"{i}.jpg"} for i in range(5)],
                    "sampling_notice": "Sampled.", "skipped_timestamps": []}
        transcript = Transcript("abcdefghijk", "en", "fixture", [Segment("This is a queue.", 0)])
        llm = NoImagesLLM()
        with tempfile.TemporaryDirectory() as folder, patch("sys.stderr", new_callable=io.StringIO) as stderr:
            summary, metadata = analyze_video(transcript, manifest, Path(folder), llm)
            report = json.loads((Path(folder) / "abcdefghijk.visual-notes.json").read_text())
            path = save_summary(transcript, summary, "vision", Path(folder), "nvidia/test", metadata)
            header = path.read_text()
        self.assertIn("safety screening is down", stderr.getvalue())
        self.assertEqual(report["status"], "visual_analysis_incomplete")
        self.assertEqual(metadata["analyzed_frame_count"], 0)
        self.assertIn("safety screening", metadata["visual_analysis_error"])
        self.assertIn("No frames could be analyzed", json.loads(llm.text_inputs[-1][1])["visual_observations"])
        self.assertIn("could not be analyzed", header)

    def test_rejected_images_keep_completed_batches(self):
        class LaterFailureLLM(FakeVisionLLM):
            def generate_images(self, *args):
                if self.image_batches:
                    raise ImageInputUnavailable("Images rejected.")
                return super().generate_images(*args)
        manifest = {"frames": [{"timestamp": i, "file": f"{i}.jpg"} for i in range(9)],
                    "sampling_notice": "Sampled.", "skipped_timestamps": []}
        llm = LaterFailureLLM()
        with tempfile.TemporaryDirectory() as folder, patch("sys.stderr", new_callable=io.StringIO):
            _, metadata = analyze_video(Transcript("abcdefghijk", "none", "none", []), manifest, Path(folder), llm)
        self.assertEqual(metadata["analyzed_frame_count"], 4)
        self.assertIn("Client -> Queue -> Worker", json.loads(llm.text_inputs[-1][1])["visual_observations"])

    def test_rejected_images_without_captions_fail(self):
        class NoImagesLLM(FakeVisionLLM):
            def generate_images(self, *args):
                raise ImageInputUnavailable("Images rejected.")
        manifest = {"frames": [{"timestamp": 0, "file": "0.jpg"}], "sampling_notice": "Sampled.", "skipped_timestamps": []}
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ClarityError, "No captions are available"):
                analyze_video(Transcript("abcdefghijk", "none", "none", []), manifest, Path(folder), NoImagesLLM())

    def test_single_call_sends_full_captions_and_every_frame_once(self):
        frames = [{"timestamp": i * 10, "file": f"{i}.jpg"} for i in range(9)]
        manifest = {"frames": frames, "sampling_notice": "Sampled.", "skipped_timestamps": []}
        segments = [Segment(f"Sentence number {index} about queues.", index) for index in range(900)]
        response = {"candidates": [{"content": {"parts": [{"text": "# Queues\n\n[[snapshot 0:10 | A queue]]"}]}}]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index in range(9):
                (root / f"{index}.jpg").write_bytes(b"jpeg")
            (root / "abcdefghijk.frames.json").write_text(json.dumps({
                **manifest, "video_id": "abcdefghijk", "selection": SELECTION,
                "requested_interval_seconds": 15, "max_frames": 40}))
            captions = root / "captions.json"
            captions.write_text(json.dumps([{"text": s.text, "start": s.start} for s in segments]))
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
                    patch("beyond_the_video.llm.transport.urlopen") as urlopen, \
                    patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
                urlopen.return_value.__enter__.return_value = io.StringIO(json.dumps(response))
                code = main(["abcdefghijk", "--mode", "vision", "--provider", "gemini", "--model", "gemini-test",
                             "--single-call", "--transcript", str(captions), "--output", folder])
            summary = json.loads((root / "abcdefghijk.summary.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(urlopen.call_count, 1)
        payload = json.loads(urlopen.call_args.args[0].data)
        parts = payload["contents"][0]["parts"]
        self.assertEqual(sum("inlineData" in part for part in parts), 9)
        self.assertIn("[0:00] Sentence number 0 ", parts[0]["text"])
        self.assertIn("[14:59] Sentence number 899 ", parts[0]["text"])
        self.assertEqual(payload["generationConfig"]["maxOutputTokens"], 48000)
        self.assertIn("![A queue](1.jpg)", summary["summary_markdown"])
        self.assertEqual(summary["visual_analysis"]["analyzed_frame_count"], 9)
        self.assertNotIn("visual_notes_file", summary["visual_analysis"])

    def test_parts_cover_every_caption_and_frame_exactly_once(self):
        class PartLLM(FakeVisionLLM):
            def generate_images(self, instructions, material, images):
                super().generate_images(instructions, material, images)
                number = len(self.image_batches)
                return f"# Extra title\n\n## Topic {number}\n\nIdea. [0:10]\n\n1. Point {number}. [0:10]"

            def generate(self, instructions, material):
                super().generate(instructions, material)
                return "# Queues\n\nAn overview.\n\n## Recap\n\n1. Remember."

        frames = [{"timestamp": i * 100.0, "file": f"{i}.jpg"} for i in range(15)]
        manifest = {"frames": frames, "sampling_notice": "Sampled.", "skipped_timestamps": []}
        segments = [Segment(f"Sentence {index}.", index * 10) for index in range(150)]
        llm = PartLLM()
        with tempfile.TemporaryDirectory() as folder, patch("sys.stderr", new_callable=io.StringIO):
            for index in range(15):
                (Path(folder) / f"{index}.jpg").write_bytes(b"jpeg")
            summary, metadata = analyze_video_in_parts(Transcript("abcdefghijk", "en", "test", segments), manifest,
                                                       Path(folder), llm, minutes=8, check=False)
        materials = [json.loads(material) for _, material, _ in llm.image_batches]
        self.assertEqual(len(materials), 3)
        sent = "".join(material["captions"] for material in materials).splitlines()
        self.assertEqual([line.split("] ")[1] for line in sent], [segment.text for segment in segments])
        self.assertEqual([seconds for *_, images in llm.image_batches for seconds, _ in images],
                         [frame["timestamp"] for frame in frames])
        self.assertEqual(materials[2]["sections_already_written"], ["Topic 1", "Topic 2"])
        self.assertEqual(len(llm.text_inputs), 1)
        self.assertTrue(summary.startswith("# Queues\n\nAn overview.\n\n## Topic 1"))
        self.assertNotIn("Extra title", summary)
        self.assertLess(summary.index("## Topic 3"), summary.index("## Recap"))
        self.assertIn("Point 3. [0:10](https://youtu.be/abcdefghijk?t=10)", summary)
        self.assertEqual(metadata["analyzed_frame_count"], 15)

    def test_changed_frame_rewrites_only_its_part(self):
        frames = [{"timestamp": 0.0, "file": "0.jpg"}, {"timestamp": 900.0, "file": "1.jpg"}]
        manifest = {"frames": frames, "sampling_notice": "Sampled.", "skipped_timestamps": []}
        with tempfile.TemporaryDirectory() as folder, patch("sys.stderr", new_callable=io.StringIO):
            root = Path(folder)
            for frame in frames:
                (root / frame["file"]).write_bytes(b"jpeg")

            def sent():
                llm = FakeVisionLLM()
                analyze_video_in_parts(Transcript("abcdefghijk", "en", "test", []), manifest, root, llm,
                                       store=PartStore(root / "parts.json"))
                return [seconds for *_, images in llm.image_batches for seconds, _ in images]

            self.assertEqual(sent(), [0.0, 900.0])
            self.assertEqual(sent(), [])
            (root / "1.jpg").write_bytes(b"another image")
            self.assertEqual(sent(), [900.0])

    def test_single_call_rejects_oversized_requests_before_sending(self):
        manifest = {"frames": [{"timestamp": 0, "file": "0.jpg"}], "sampling_notice": "Sampled.", "skipped_timestamps": []}
        llm = FakeVisionLLM()
        with tempfile.TemporaryDirectory() as folder, patch("beyond_the_video.vision.MAX_SINGLE_CALL_BYTES", 1000):
            (Path(folder) / "0.jpg").write_bytes(b"x" * 1000)
            with self.assertRaisesRegex(ClarityError, "--max-frames"):
                analyze_video_single_call(Transcript("abcdefghijk", "none", "none", []), manifest, Path(folder), llm)
        self.assertEqual(llm.image_batches, [])

    def test_visual_reduction_preserves_tail_and_bounds_requests(self):
        llm = FakeVisionLLM()
        result = reduce_visual_notes(["A" * 25000, "TAIL OBSERVATION"], llm)
        self.assertTrue(all(len(material) <= 12002 for _, material in llm.text_inputs))
        self.assertIn("TAIL OBSERVATION", llm.text_inputs[-1][1])
        self.assertLess(len(result), 20000)

    def test_vision_export_reports_actual_sources(self):
        transcript = Transcript("abcdefghijk", "none", "Captions unavailable", [])
        with tempfile.TemporaryDirectory() as folder:
            path = save_summary(transcript, "Visual notes", "vision", Path(folder), "vision-test", {"frame_count": 2})
            text = path.read_text()
            data = json.loads((Path(folder) / "abcdefghijk.summary.json").read_text())
        self.assertIn("sampled video frames", text)
        self.assertNotIn("Visual-only information is not included", text)
        self.assertEqual(data["visual_analysis"]["frame_count"], 2)

    def test_cli_rejects_incompatible_options(self):
        for options in [["--extract-only"], ["--mode", "vision", "--no-captions", "--transcript", "x.json"],
                        ["--mode", "vision", "--extract-only", "--frame-interval", "nan"],
                        ["--single-call", "--provider", "gemini"],
                        ["--part-minutes", "8"],
                        ["--no-check", "--mode", "vision"],
                        ["--part-minutes", "0", "--mode", "vision"],
                        ["--part-minutes", "8", "--single-call", "--mode", "vision", "--provider", "gemini"],
                        ["--single-call", "--mode", "vision", "--provider", "ollama", "--model", "x"],
                        ["--single-call", "--mode", "vision", "--provider", "gemini", "--extract-only"]]:
            with self.subTest(options=options), patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as caught:
                main(["abcdefghijk"] + options)
            self.assertEqual(caught.exception.code, 2)


class DownloadTests(unittest.TestCase):
    """Uses a stand-in for yt-dlp so that no network or video dependency is needed."""

    def download(self, *outcomes, max_mb=500):
        class ExtractorError(Exception):
            pass

        class DownloadError(Exception):
            def __init__(self, message, cause=None):
                super().__init__(message)
                self.exc_info = (type(cause), cause, None) if cause else None

        self.attempts = attempts = []

        class YoutubeDL:
            def __init__(self, options):
                self.options = options

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def prepare_filename(self, info):
                return self.options["outtmpl"].replace("%(ext)s", "mp4")

            def extract_info(self, url, download):
                outcome = outcomes[min(len(attempts), len(outcomes) - 1)]
                attempts.append(self.options)
                if outcome == "private":
                    raise DownloadError("ERROR: Private video", ExtractorError())
                if outcome == "missing format":
                    raise DownloadError("ERROR: Requested format is not available", ExtractorError())
                if isinstance(outcome, str):
                    raise DownloadError("ERROR: " + outcome)
                Path(self.prepare_filename({})).write_bytes(outcome)
                return {"id": "x"}

        modules = {"yt_dlp": types.SimpleNamespace(YoutubeDL=YoutubeDL),
                   "yt_dlp.utils": types.SimpleNamespace(DownloadError=DownloadError, ExtractorError=ExtractorError)}
        with tempfile.TemporaryDirectory() as folder, patch.dict("sys.modules", modules), \
                patch("sys.stderr", new_callable=io.StringIO):
            return download_video("abcdefghijk", Path(folder), max_mb).name

    def test_blocked_formats_fall_back_to_another_format_and_file(self):
        self.assertEqual(self.download("HTTP Error 403: Forbidden", "missing format", b"video"), "video-2.mp4")
        self.assertEqual(len({options["format"] for options in self.attempts}), 3)

    def test_oversized_download_tries_a_smaller_format(self):
        self.assertEqual(self.download(b"x" * (1024 * 1024 + 1), b"video", max_mb=1), "video-1.mp4")

    def test_failure_reports_the_real_reason(self):
        with self.assertRaisesRegex(ClarityError, "403: Forbidden"):
            self.download("HTTP Error 403: Forbidden")
        self.assertGreater(len(self.attempts), 1)

    def test_unavailable_video_is_not_retried(self):
        with self.assertRaisesRegex(ClarityError, "Private video"):
            self.download("private")
        self.assertEqual(len(self.attempts), 1)


@unittest.skipIf(cv2 is None, "Install .[vision] to run real video extraction tests")
class VideoExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.clip = self.root / "diagram-and-code.avi"
        writer = cv2.VideoWriter(str(self.clip), cv2.VideoWriter_fourcc(*"MJPG"), 5, (640, 360))
        self.assertTrue(writer.isOpened())
        try:
            for index in range(30):
                image = np.zeros((360, 640, 3), dtype=np.uint8)
                image[:] = (245, 245, 245)
                if index < 15:
                    cv2.putText(image, "Client -> Queue -> Worker", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
                else:
                    cv2.putText(image, "print('hello')", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
                writer.write(image)
        finally:
            writer.release()

    def tearDown(self):
        self.temp.cleanup()

    def test_real_decoder_extracts_distinct_beginning_and_end(self):
        manifest, path = extract_frames(self.clip, self.root / "out", "abcdefghijk", 1, 4)
        self.assertEqual(len(manifest["frames"]), 2)  # One per distinct slide, not one per second.
        self.assertLess(manifest["frames"][0]["timestamp"], 3)
        self.assertAlmostEqual(manifest["frames"][1]["visible_from"], 3, delta=0.5)
        images = [cv2.imdecode(np.frombuffer((path.parent / frame["file"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR) for frame in manifest["frames"]]
        self.assertTrue(all(image.shape == (360, 640, 3) for image in images))
        self.assertGreater(np.mean(cv2.absdiff(images[0], images[-1])), 1)
        self.assertEqual(manifest["skipped_timestamps"], [])

    def write_clip(self, name, draw, seconds):
        path = self.root / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (640, 360))
        for index in range(seconds * 5):
            image = np.full((360, 640, 3), 20, dtype=np.uint8)
            draw(image, index / 5)
            writer.write(image)
        writer.release()
        return path

    def test_keeps_the_completed_state_of_content_that_builds_up(self):
        def draw(image, seconds):
            slide, elapsed = divmod(seconds, 8)
            for line in range(1 + int(min(elapsed, 4))):
                cv2.putText(image, f"{'alpha omega'[int(slide) * 6:][:5]} step {line * 7 + slide:.0f}", (30, 60 + line * 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (230, 230, 230), 2)
        manifest, _ = extract_frames(self.write_clip("build.avi", draw, 16), self.root / "build", "abcdefghijk", 1, 10)
        times = [frame["timestamp"] for frame in manifest["frames"]]
        self.assertEqual(len(times), 2)
        self.assertGreaterEqual(times[0], 4)
        self.assertLess(times[0], 8)
        self.assertGreaterEqual(times[1], 12)

    def test_blank_video_falls_back_to_even_samples(self):
        manifest, _ = extract_frames(self.write_clip("blank.avi", lambda image, seconds: None, 6),
                                     self.root / "blank", "abcdefghijk", 2, 3)
        self.assertEqual(len(manifest["frames"]), 3)

    def test_constant_motion_respects_the_frame_budget(self):
        def draw(image, seconds):
            for line in range(60):
                cv2.putText(image, f"value_{line * 37} = {line * 91}", (30, int(40 + line * 40 - seconds * 60)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (230, 230, 230), 2)
        manifest, _ = extract_frames(self.write_clip("scroll.avi", draw, 20), self.root / "scroll", "abcdefghijk", 1, 5)
        times = [frame["timestamp"] for frame in manifest["frames"]]
        self.assertLessEqual(len(times), 5)
        self.assertGreater(times[-1], 12)
        self.assertLess(times[0], 8)

    def test_extract_only_cli_works_without_key_or_captions(self):
        output = self.root / "cli"
        with patch.dict("os.environ", {}, clear=True), patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO), patch("beyond_the_video.cli.fetch_transcript") as fetch:
            code = main(["abcdefghijk", "--mode", "vision", "--extract-only", "--no-captions",
                         "--video-file", str(self.clip), "--output", str(output), "--max-frames", "3"])
        self.assertEqual(code, 0)
        fetch.assert_not_called()
        self.assertTrue((output / "abcdefghijk.frames.json").exists())
        self.assertFalse((output / "abcdefghijk.summary.md").exists())

    def test_relative_output_directory(self):
        output = Path(os.path.relpath(self.root / "relative-output", Path.cwd()))
        manifest, path = extract_frames(self.clip, output, "abcdefghijk", 2, 3)
        self.assertTrue(path.is_file())
        self.assertTrue(all((output / frame["file"]).is_file() for frame in manifest["frames"]))

    def test_rejects_invalid_video(self):
        path = self.root / "invalid.mp4"
        path.write_bytes(b"not a video")
        with self.assertRaisesRegex(ClarityError, "could not open"):
            extract_frames(path, self.root / "out", "abcdefghijk")


if __name__ == "__main__":
    unittest.main()
