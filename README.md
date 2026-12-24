# BeyondTheVideo

BeyondTheVideo is a Python command-line tool that turns YouTube videos into learning notes. It can use spoken captions, or combine captions with actual video frames to capture diagrams, on-screen code, slide text, formulas, and demonstrations that speech alone can miss.

Use it to review educational videos, revisit technical tutorials, or collect notes from several videos. LLM and vision modes explain concepts in everyday language and add clearly labeled background that the video leaves out. Timestamp links and saved frames let you review the source evidence.

## Summary modes

| Mode | What you get | What you need |
| --- | --- | --- |
| Basic (default) | Selected transcript excerpts from across the video, with timestamp links | Internet access for YouTube captions; no LLM API key |
| LLM | Comprehensive plain-language learning notes, with Mermaid diagrams when they clarify concepts | An OpenAI, Gemini, Claude or NVIDIA API key, or a running Ollama server, and a compatible model ID |
| Vision | Captions plus visual analysis of sampled frames: diagrams, visible code, slides, and demo states | Video dependencies, an OpenAI, Gemini, Claude or NVIDIA API key or running Ollama server, and a model that supports image input |

All modes can reuse a saved JSON transcript. Basic mode works fully offline with saved input. LLM and vision modes contact the selected provider.
Vision mode can use a YouTube download or a local video file. Its `--extract-only` option saves frames without an API key; this option does not interpret the frames or generate a summary.

## What it does

- Retrieves manual or automatic YouTube captions with timestamps and language preferences.
- **LLM mode:** explains the main ideas in everyday language, defines concepts, and adds clearly labeled teaching examples using the provider you choose.
- **Basic mode:** selects representative transcript excerpts from across the video without an API key. This is an extractive preview, not a plain-language rewrite.
- Processes long transcripts in sections and combines notes without silently dropping the end of the video.
- Saves captions before summarization and supports saved JSON input for repeatable, offline tests.
- Handles multiple video links independently; one failure does not cancel the remaining videos.
- **Vision mode:** picks frames where the on-screen content changes, asks a vision-capable LLM to describe diagrams and read visible code, and combines visual findings with available captions, placing relevant snapshots inside the explanation.
- Saves frame images, a timestamp manifest, and visual observations so you can inspect the evidence and any partial results.

## What content does it analyze?

**Basic and LLM modes read transcripts. Vision mode also analyzes actual video frames.** It uses a model that accepts images to read visible text and code, describe diagram nodes and connections, and explain the information the visuals add.

Vision mode works on any subject. It scans the whole video for changes on screen, keeps the most complete view of each slide, diagram or code screen, and lets the model decide which snapshots to show and where. It still analyzes still images and does not continuously watch every frame or listen to audio. Brief visuals, animations, scrolling code, and small or blurry text may be missed. Increase the sample density for detailed tutorials. Model prompts require unreadable code/text to be marked instead of guessed, but important details should still be checked against the saved images.

When YouTube captions are unavailable, vision mode continues with visual evidence only and reports that limitation. There is no speech-to-text fallback. Private, restricted, or network-blocked video downloads may fail; you can supply a local copy using `--video-file`.

## Technology stack

The application runs locally in your terminal and writes its results to files.

| Technology | Role in BeyondTheVideo |
| --- | --- |
| **Python 3.10+** | Application language and runtime |
| **youtube-transcript-api** (`>=1.2,<2`) | Retrieves manual or automatically generated YouTube captions and their timestamps |
| **Requests** | Supplies the HTTP session with timeouts for caption retrieval; installed through `youtube-transcript-api` |
| **OpenAI Responses API, Gemini API, Claude API, NVIDIA API, or Ollama** (optional) | Generates simple explanations and teaching examples in LLM mode; the user selects the provider and model |
| **yt-dlp** (vision extra) | Downloads a video stream up to 1080p for frame analysis |
| **OpenCV headless / NumPy** (vision extra) | Decodes local video, samples frames, and saves JPEG images without opening a desktop window |
| **Python standard library** | `argparse` handles CLI arguments; `urllib.request` sends provider requests; `dataclasses`, `json`, and `pathlib` manage transcript data and files; `re` and `collections.Counter` support basic excerpt selection |
| **Markdown and JSON** | Store readable notes, structured summary output, and reusable transcripts on disk |
| **pip, venv, and setuptools** | Install dependencies, isolate the Python environment, and package the `beyond-the-video` command |
| **unittest and unittest.mock** | Test parsing, summarization flow, exports, retries, and errors without paid API calls |
| **GitHub Actions** | Runs the automated tests on Python 3.10, 3.12, and 3.13 |

Provider requests use Python's built-in HTTP client. The project does not require an OpenAI or Google SDK, LangChain, a database, or a web server.

## How it works

1. **Read the input.** Validate each YouTube URL or video ID and apply the requested caption-language preferences.
2. **Get the transcript.** Retrieve captions from YouTube or load a saved JSON transcript. Clean the text and validate its timestamps.
3. **Save the source.** Write the transcript to disk before summarization so it can be reused if a later API request fails.
4. **Create the notes.** Basic mode selects excerpts across the video. LLM mode summarizes transcript sections. Vision mode also extracts video frames, analyzes images in batches of four, and combines visual observations with spoken notes. Generated examples stay separately labeled.
5. **Export the results.** Save Markdown, HTML, and JSON summaries, with timestamp links back to the video. HTML renders Mermaid diagrams and math, and shows snapshots inside the explanation.

## Project structure

```text
beyond_the_video/
  cli.py                  Command-line options and batch processing
  transcript.py           Fetching, loading, cleaning and splitting captions
  excerpts.py             Basic mode: excerpts without an LLM
  summaries.py            LLM mode: notes from captions alone
  parts.py                Writing notes in parts, and saving finished parts for a rerun
  checks.py               Comparing notes with the captions and correcting them
  prompts.py              Shared instructions for the models
  citations.py            Timestamp links
  exports.py              Saving Markdown, HTML and JSON
  html_export.py          HTML page rendering and frame placement
  errors.py               Errors shown to the user
  llm/                    One file per provider, plus:
    base.py               The LLMClient interface that every provider follows
    factory.py            The list of providers; add new ones here
    transport.py          Sending requests and retrying
    recording.py          Log of raw provider responses
    usage.py              Token counts
  scenes.py               Choosing frames by on-screen content
  vision.py               Video download, frame extraction, and visual analysis
  __main__.py             Entry point for python -m beyond_the_video
tests/test_<module>.py    Tests for the module of the same name
tests/test_llm_<name>.py  Tests for one provider, or for a shared part of llm/
tests/test_vision.py      Visual-analysis and real video-decoding tests
examples/demo.transcript.json
                          Synthetic transcript for an offline demo
.github/workflows/tests.yml
                          GitHub Actions test configuration
pyproject.toml            Dependencies, packaging, and CLI entry point
TESTING.md                Initial validation record and test limitations
```

## Install

Requires Python 3.10 or newer. From this repository folder:

```sh
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```sh
source .venv/bin/activate
```

Then install:

```sh
python -m pip install -e .
```

## Capture diagrams, code, and other visual information

Install the video dependencies in your virtual environment:

```sh
python -m pip install -e ".[vision]"
```

Set an API key and model for your provider. OpenAI remains the default; choose another with `--provider gemini`, `claude`, `nvidia` or `ollama`. For vision mode, the selected model must accept image inputs.

```sh
beyond-the-video "https://www.youtube.com/watch?v=NuWRAiYnjxw" --mode vision --output results/vision
```

This downloads the video, saves sampled frames, analyzes diagrams and visible code, and produces notes that distinguish spoken claims, visual evidence, and generated examples. Readable on-screen code is requested in fenced code blocks; it is never executed. The video download is temporary; extracted JPEGs remain in the output directory. On reruns with the same frame settings, valid saved frames are reused so processing continues to analysis without downloading and extracting again.

Additional files in vision mode:

- `VIDEO_ID.frames.json`: sampled timestamps, timing source, frame paths, and any decode failures.
- `VIDEO_ID.frames-*/frame-*.jpg`: the actual images supplied to the model. Each new extraction uses a new folder.
- `VIDEO_ID.visual-notes.json`: observations from each image batch. Completed batches remain saved if a later API request fails.
- `VIDEO_ID.summary.md`, `.summary.html`, and `.summary.json`: combined notes and visual-analysis metadata. Both formats show the snapshots the model chose inside the explanation. If it chose none, the HTML places frames beside the timestamps the notes cite. Unused frames are collected in a collapsed section. Keep the files next to the frame folder so the images load.

```sh
# Inspect extracted frames first, without an API key or LLM charges
beyond-the-video NuWRAiYnjxw --mode vision --extract-only --output results/frames

# Analyze a local copy of the same video instead of downloading it
beyond-the-video NuWRAiYnjxw --mode vision --video-file lecture.mp4

# Analyze visuals without retrieving captions
beyond-the-video NuWRAiYnjxw --mode vision --video-file lecture.mp4 --no-captions

# Use denser samples for slides and code (more images can increase API cost)
beyond-the-video NuWRAiYnjxw --mode vision --frame-interval 5 --max-frames 80 --max-calls 60
```

By default, the budget is one frame per 15 seconds of video, up to 40. Fewer are used when the screen changes less often. When there are more distinct views than the budget allows, those that stay on screen longest and show the most detail are preferred, spread across the video. Scanning decodes the whole video once. `--max-frames` accepts 2–200. `--max-download-mb` defaults to 500 MiB. Local files should contain the same footage and timeline as the supplied YouTube ID so timestamp links remain useful.

Vision mode sends sampled images as well as notes/captions to the selected provider. Remote providers may charge for image analysis; Ollama runs on its configured server. `--max-calls` is shared across image analysis and text synthesis for each video. Download failures may require updating yt-dlp or installing a supported JavaScript runtime such as Node.js or Deno; a local MP4 with H.264 video is another supported input.

### Use a local Ollama model

Start Ollama, download a model, then select it with `--provider ollama`. No API key is required. The default server URL is `http://localhost:11434`; override it with `OLLAMA_HOST` if your Ollama server uses another address. Ollama requests use a 12,288-token context by default to handle longer transcripts; change this with `--ollama-context` if your model or available memory requires a different size. A larger context uses more memory. For vision mode, choose an Ollama model that supports images.

```powershell
ollama pull llama3.2
$env:OLLAMA_MODEL = 'llama3.2'
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --provider ollama --mode llm
```

Or specify the model directly:

```powershell
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --provider ollama --model llama3.2 --mode llm
```

Ollama requests use its local `/api/chat` endpoint. This project sends transcript text and, in vision mode, sampled frame images to the configured Ollama server.

## Try transcript-only mode

```sh
beyond-the-video "https://www.youtube.com/watch?v=NuWRAiYnjxw"
```

This runs basic mode without an LLM key. Results are written to `results/`:

- `NuWRAiYnjxw.transcript.json`: the retrieved transcript and metadata.
- `NuWRAiYnjxw.summary.md`: readable notes with video links.
- `NuWRAiYnjxw.summary.html`: a styled page suitable for browser reading or printing.
- `NuWRAiYnjxw.summary.json`: mode, model, source metadata, and Markdown content.

LLM and vision modes request thorough, source-grounded notes rather than a brief synopsis, and include Mermaid diagrams only where a process or relationship benefits from one. The HTML document loads Mermaid (diagrams) and KaTeX (math) from jsDelivr when the notes use them; the page remains readable if those scripts are unavailable.

Rerunning the same video into the same output directory replaces those files. Use a different `--output` directory to preserve a previous run.

## Plain-language explanations and examples

Set your API key in the terminal locally. Do not paste it into chat or commit it. Model selection is explicit.

Windows PowerShell:

```powershell
$env:OPENAI_API_KEY = 'YOUR_API_KEY'
$env:OPENAI_MODEL = 'YOUR_MODEL_ID'
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --mode llm
```

NVIDIA:

```powershell
$env:NVIDIA_API_KEY = 'YOUR_NVIDIA_API_KEY'
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --provider nvidia --mode llm
```

NVIDIA mode defaults to `nvidia/nemotron-3.5-super-vl-120b-a12b`. Override it with `--model` or `NVIDIA_MODEL`; set `NVIDIA_BASE_URL` to use a compatible NVIDIA OpenAI chat-completions endpoint.

Claude:

```powershell
$env:ANTHROPIC_API_KEY = 'YOUR_ANTHROPIC_API_KEY'
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --provider claude --mode vision --part-minutes 8 --output results\claude-parts
```

Claude mode defaults to `claude-haiku-5-5`, Anthropic's lowest-cost current model. Override it with `--model` or `CLAUDE_MODEL`. Haiku 5.5 costs five times more per token for prompts over 100,000 tokens, and a 1080p frame is about 2,700 tokens, so keep `--part-minutes` at about 8 for videos with many frames. Notes use medium effort, and the checks use low effort.

Gemini:

```powershell
$env:GEMINI_API_KEY = 'YOUR_GEMINI_API_KEY'
$env:GEMINI_MODEL = 'gemini-2.5-flash'
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --provider gemini --mode llm
```

For Gemini vision mode, use a model that your key exposes through `generateContent` and that accepts image input. `gemini-2.5-flash` is a supported starting point:

```powershell
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --provider gemini --model gemini-2.5-flash --mode vision --output results\gemini-vision
```

Add `--single-call` to send the full captions and all frames in one Gemini request instead of about 15 smaller ones:

```powershell
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --provider gemini --model gemini-2.5-flash --mode vision --single-call --output results\gemini-single
```

This uses fewer requests and skips the intermediate notes, so no `.visual-notes.json` is written. Each frame is still sent once, so image tokens stay about the same. With many frames in one request, the model may overlook small details, and a failed request leaves no partial notes. Requests over about 19 MB are refused before sending; lower `--max-frames` if that happens. The option also works with `--mode llm`, but only with the Gemini provider.

Even in one large request, models tend to condense long videos. For the most complete notes, use `--part-minutes 8` instead. It splits the video into parts of about 8 minutes and writes each part from its own full captions and frames, then makes one small call for the title, overview and recap. After each part, a text-only call compares the notes with that part's captions, adds missing points and corrects misstatements; use `--no-check` to skip it. With Gemini and Claude, these checks request a low thinking level to keep their cost down:

```powershell
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --provider gemini --model gemini-2.5-flash --mode vision --part-minutes 8 --output results\gemini-parts
```

Each frame is sent once, so image tokens stay the same, but output tokens rise with the level of detail. Smaller parts give more detail and more calls. It works with every provider and with `--mode llm`.

Each part is saved to `VIDEO_ID.parts.json` as soon as it is written. If a run fails or you stop it, run the same command again: finished parts are reused without another call, and only the missing steps are sent. A part is written again if its provider, model, prompt, captions or frames changed. The file is removed once the summary is complete, so the next run writes fresh notes. The token usage shown after a resumed run covers only that run.

If a Gemma model returns HTTP 404, it is not available for that API key or endpoint. List the models available to your key before selecting one:

```powershell
Invoke-RestMethod `
  -Uri 'https://generativelanguage.googleapis.com/v1beta/models' `
  -Headers @{ 'x-goog-api-key' = $env:GEMINI_API_KEY } |
  Select-Object -ExpandProperty models |
  Where-Object { $_.supportedGenerationMethods -contains 'generateContent' } |
  Select-Object name, supportedGenerationMethods
```

macOS/Linux:

```sh
export OPENAI_API_KEY='YOUR_API_KEY'
export OPENAI_MODEL='YOUR_MODEL_ID'
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --mode llm
```

The notes follow the video from beginning to end. Each section opens with its main idea, followed by numbered points that each end with a linked timestamp. Facts are stated directly; the speaker is named only for opinions, estimates, advice and personal experience. The prompt asks for every claim, example, number and caveat, at roughly one point per 15 seconds of speech when the full captions fit in one request. Otherwise long captions are condensed first, which loses some detail. For the most complete notes, use `--part-minutes 8`. The model may also add prerequisites, intuition, worked examples or corrections from its own knowledge, always in a separate **Beyond the video** box. Prompts require it to keep these apart from what the video said or showed. This is a prompting safeguard, not a factuality guarantee; verify important claims against the timestamped source.

In LLM and vision modes, every raw provider response is appended to `VIDEO_ID.llm-calls.jsonl` in the output directory, one JSON object per call. Each line also records the time, provider, model, step, frame timestamps, duration, token counts and any error, so failed runs can be inspected too. Reruns add to the file; delete it when you no longer need the history. API keys, prompts and images are not recorded.

LLM mode sends caption text and intermediate notes to the selected provider. Remote APIs may incur charges; local Ollama usage depends on your machine. The default limit is 40 logical requests per video; each request may be retried up to four times. This is a request limit, not a currency budget. The tool does not read `.env` files automatically.

Rate limits, temporary server errors and dropped connections are retried after about 5, 10, 20 and 40 seconds, or after the wait the provider asks for, up to two minutes. The tool stops at once when waiting would not help: a used-up daily quota or credit, an invalid key or model, or a longer requested wait. It also does not resend a request that timed out waiting for an answer, because the provider may still charge for it. A connection that drops partway may still be charged by the provider. Local Ollama requests are retried twice, after 1 and 2 seconds, for server errors only.

## More examples

```sh
# Multiple videos
beyond-the-video 'VIDEO_URL_1' 'VIDEO_URL_2' --output results/batch

# Caption preference: Hindi first, English second
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --languages hi en

# Explain in Hindi (requires LLM configuration)
beyond-the-video 'https://www.youtube.com/watch?v=NuWRAiYnjxw' --mode llm --output-language Hindi

# Reuse retrieved captions without contacting YouTube
beyond-the-video NuWRAiYnjxw --transcript results/NuWRAiYnjxw.transcript.json --mode llm

# Fully offline demo using a synthetic transcript
beyond-the-video abcdefghijk --transcript examples/demo.transcript.json --output results/demo

# Alternative invocation
python -m beyond_the_video --help
```

`--transcript` accepts one video and either an array of `{ "text": "...", "start": 0, "duration": 2 }` rows or an object with `video_id`, `language`, and `segments`. Timestamps are seconds. Input must be in chronological order.

Exit code `0` means every video succeeded; `1` means one or more failed; `2` indicates invalid CLI arguments.

## Development and tests

```sh
python -m unittest discover -s tests -v
```

The automated tests use synthetic captions, generated video clips, and mocked LLM responses; no network or paid API calls are required. They cover URL validation, chunk coverage, real video decoding, frame timestamps, image request payloads, exports, partial failures, retries, and incomplete LLM output. Install `.[vision]` to run the decoder tests; otherwise those tests are skipped. GitHub Actions installs the vision extra and runs the tests on Python 3.10, 3.12, and 3.13.

The implementation uses the current [`youtube-transcript-api` interface](https://github.com/jdepoix/youtube-transcript-api), the [OpenAI Responses API](https://developers.openai.com/api/reference/typescript/resources/beta/subresources/responses/methods/create), and the [Gemini generateContent API](https://ai.google.dev/api/generate-content).
Video analysis uses [yt-dlp](https://github.com/yt-dlp/yt-dlp), [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html), and image inputs supported by the selected provider.
