# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

BeyondTheVideo is a Python CLI that turns YouTube captions, and optionally video frames, into timestamped learning notes (Markdown, HTML and JSON). The README documents every option and output file.

## Commands

Work inside `.venv` (`.\.venv\Scripts\Activate.ps1` in PowerShell). The install is editable, so code changes need no reinstall.

```sh
python -m pip install -e ".[vision]"                 # vision extra: yt-dlp and OpenCV
python -m unittest discover -s tests -v              # all tests, as CI runs them (Python 3.10, 3.12, 3.13)
python -m unittest discover -s tests -p test_checks.py
python -m unittest discover -s tests -k test_headings_get_one_format

# Offline runs without an API key
beyond-the-video abcdefghijk --transcript examples/demo.transcript.json --output results/demo
beyond-the-video VIDEO_ID --mode vision --video-file lecture.mp4 --no-captions --extract-only
```

- Without the vision extra, the video decoding tests are skipped.
- On Windows, `test_relative_output_directory` in `test_vision.py` fails if the temp folder and the current directory are on different drives (it uses `os.path.relpath`). Run that module from a folder on the temp drive, with `PYTHONPATH` set to this repository and `-s` pointing at its `tests` folder.
- There is no linter or formatter configured.

## Architecture

`cli.py` handles each video independently: get captions, save them, extract frames (vision mode), write the notes, export. A `ClarityError` (`errors.py`) is a message for the user: it fails that video, not the batch. Raise it, rather than letting other exceptions escape, for anything a user can act on.

### Ways of writing notes

| Options | Captions only (`summaries.py`) | With frames (`vision.py`) |
| --- | --- | --- |
| default | `llm_summary`: condenses long captions first | `analyze_video`: describes frames in batches of four, then combines |
| `--single-call` (Gemini only) | `llm_summary`, without splitting | `analyze_video_single_call` |
| `--part-minutes N` | `llm_summary_in_parts` | `analyze_video_in_parts` |

Basic mode uses no LLM (`excerpts.py`). Both `--part-minutes` functions pass a `send` callback to `parts.write_in_parts`, which for each part:

1. Writes it from its own captions and frames, then normalizes headings (`tidy_headings`).
2. Unless `--no-check` is set, asks the model for JSON line edits against the captions. `checks.apply_check` applies only edits that pass its validation, so the checker never rewrites the notes freely.
3. Saves it in `VIDEO_ID.parts.json` through `PartStore`, keyed by a hash of provider, model, prompt, captions and frames. A rerun after a failure reuses it, and changing a prompt invalidates it. The file is deleted when the run completes.

A last call writes the title, overview and recap.

### Formats shared between modules

The prompts, the Python that parses the model's output, and the HTML renderer depend on the same conventions. Change them together:

- **Timestamps:** models write bare `[m:ss]` or `[h:mm:ss]`. `citations.TIMES` is the shared pattern, and `link_timestamps` adds the YouTube links at the end.
- **Section shape:** `##` heading, one main idea ending with a timestamp, then a numbered list. `checks._checkable_lines`, `tidy_headings` and the recap outline rely on it.
- **Snapshots:** models write `[[snapshot m:ss | caption]]`, and `vision.place_snapshots` turns these into images.
- **HTML:** `html_export.py` is a custom renderer for a subset of Markdown, not a library. New Markdown constructs in prompts may need support there.

In `prompts.py`, `MISHEARD` and `LEAVE_OUT` are shared by the writing and checking prompts on purpose. If the two disagree, the check puts back what the writer deliberately left out.

### LLM providers (`llm/`)

Each provider subclasses `LLMClient` and calls its HTTP API through `transport.send_request`, which handles retries. Provider SDKs are deliberately not used; keep `youtube-transcript-api` the only required dependency. To add a provider, write a client class and add an entry to `PROVIDERS` in `factory.py`.

A client must call `_count_call()` before sending, store the unmodified response in `last_response`, and update `usage`.

The rest of the code receives a `RecordedLLM` wrapper, which logs every raw response to `VIDEO_ID.llm-calls.jsonl`. Callers set `llm.step` to label the next call and `llm.low_thinking` for cheap steps. The wrapper forwards only specific attributes, so a new client setting needs a matching property there.

### Frames

`scenes.py` picks frames by on-screen changes, not at fixed intervals. Saved frames are reused if their settings match. Increase `SELECTION` in `vision.py` when frame selection changes, or old frames will still be used.

## Tests

Tests never use the network. Provider tests patch `beyond_the_video.llm.transport.urlopen` (and `transport.time.sleep` for retries); other tests use fake LLM objects. Vision tests generate small real videos with OpenCV.

`results/` is gitignored but holds the user's real output, some of it from paid API calls. Use another `--output` folder for experiments, because rerunning a video replaces its files.
