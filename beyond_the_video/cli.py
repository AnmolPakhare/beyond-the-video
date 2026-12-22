"""Command-line interface. Run python -m beyond_the_video --help."""
import argparse
import os
import math
import sys
from pathlib import Path

from .core import (ClarityError, GeminiLLM, format_usage, NvidiaLLM, OllamaLLM, OpenAILLM, PartStore, RecordedLLM, Transcript, basic_summary, fetch_transcript,
                   llm_summary, llm_summary_in_parts, load_transcript, save_summary, save_transcript, video_id)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Turn YouTube captions and video frames into understandable learning notes.")
    parser.add_argument("videos", nargs="+", help="YouTube video URLs or IDs")
    parser.add_argument("--mode", choices=("basic", "llm", "vision"), default="basic")
    parser.add_argument("--provider", choices=("openai", "gemini", "nvidia", "ollama"),
                        default=os.environ.get("LLM_PROVIDER", "openai"),
                        help="LLM provider for llm/vision mode")
    parser.add_argument("--model", help="Model ID; defaults to the provider-specific model environment variable")
    parser.add_argument("--languages", nargs="+", default=["en"], help="Preferred caption languages, in order")
    parser.add_argument("--output-language", default="English", help="Language for LLM learning notes")
    parser.add_argument("--transcript", type=Path, help="Saved JSON transcript; accepts exactly one video")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--chunk-size", type=int, default=12000)
    parser.add_argument("--max-calls", type=int, default=40, help="Maximum logical LLM calls per video (retries are not counted)")
    parser.add_argument("--single-call", action="store_true",
                        help="Send the captions and all frames in one request (llm/vision mode, Gemini only)")
    parser.add_argument("--part-minutes", type=float,
                        help="Write the notes in parts of about this many minutes, one call each, for the most "
                             "complete notes (llm/vision mode; 8 is a good start)")
    parser.add_argument("--no-check", action="store_true",
                        help="Skip the extra text-only call that checks each part against its captions "
                             "(with --part-minutes)")
    parser.add_argument("--ollama-context", type=int, default=12288,
                        help="Ollama context window in tokens (default: 12288; larger values use more memory)")
    parser.add_argument("--video-file", type=Path, help="Local video instead of a download (vision mode, one video ID/URL)")
    parser.add_argument("--extract-only", action="store_true", help="Save video frames without calling an LLM (vision mode)")
    parser.add_argument("--no-captions", action="store_true", help="Analyze frames without fetching captions (vision mode)")
    parser.add_argument("--frame-interval", type=float, default=15, help="Average seconds per frame used to size the frame budget (default: 15)")
    parser.add_argument("--max-frames", type=int, default=40, help="Frame cap; the most informative frames across the video are kept (2-200)")
    parser.add_argument("--max-download-mb", type=int, default=500, help="Maximum video download size in MiB")
    args = parser.parse_args(argv)
    if args.transcript and len(args.videos) != 1:
        parser.error("--transcript requires exactly one video")
    if args.video_file and len(args.videos) != 1:
        parser.error("--video-file requires exactly one video ID/URL for source links")
    if (args.video_file or args.extract_only or args.no_captions) and args.mode != "vision":
        parser.error("--video-file, --extract-only, and --no-captions require --mode vision")
    if args.single_call and (args.mode not in ("llm", "vision") or args.provider != "gemini" or args.extract_only):
        parser.error("--single-call requires --provider gemini with --mode llm or vision, without --extract-only")
    if args.no_check and args.part_minutes is None:
        parser.error("--no-check requires --part-minutes")
    if args.part_minutes is not None:
        if args.mode not in ("llm", "vision") or args.single_call or args.extract_only:
            parser.error("--part-minutes requires --mode llm or vision, without --single-call or --extract-only")
        if not math.isfinite(args.part_minutes) or args.part_minutes < 1:
            parser.error("--part-minutes must be at least 1")
    if args.transcript and args.no_captions:
        parser.error("--transcript and --no-captions cannot be combined")
    if not math.isfinite(args.frame_interval) or args.frame_interval <= 0:
        parser.error("--frame-interval must be finite and positive")
    if not 2 <= args.max_frames <= 200 or args.max_download_mb < 1:
        parser.error("--max-frames must be 2-200 and --max-download-mb must be positive")
    if not 128 <= args.chunk_size <= 24000:
        parser.error("--chunk-size must be between 128 and 24000")
    if args.max_calls < 1:
        parser.error("--max-calls must be positive")
    if args.ollama_context < 1:
        parser.error("--ollama-context must be positive")
    model_name = {"openai": "OPENAI_MODEL", "gemini": "GEMINI_MODEL",
                  "nvidia": "NVIDIA_MODEL", "ollama": "OLLAMA_MODEL"}[args.provider]
    if args.model is None:
        args.model = os.environ.get(model_name)
        if not args.model and args.provider == "nvidia":
            args.model = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    api_key = os.environ.get({"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
                             "nvidia": "NVIDIA_API_KEY"}.get(args.provider, ""))
    if args.mode in ("llm", "vision") and not args.extract_only:
        if not args.model:
            parser.error(f"LLM/vision mode requires --model (or {model_name})")
        if args.provider != "ollama" and not api_key:
            key_name = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
                        "nvidia": "NVIDIA_API_KEY"}[args.provider]
            parser.error(f"LLM/vision mode requires {key_name}")

    def create_llm():
        if args.provider == "ollama":
            return OllamaLLM(args.model, args.max_calls,
                             os.environ.get("OLLAMA_HOST") or "http://localhost:11434",
                             args.ollama_context)
        if args.provider == "nvidia":
            return NvidiaLLM(api_key, args.model, args.max_calls,
                             os.environ.get("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1")
        llm_class = OpenAILLM if args.provider == "openai" else GeminiLLM
        return llm_class(api_key, args.model, args.max_calls)

    failures = 0
    for value in args.videos:
        store = None
        try:
            identifier = video_id(value)
            if args.part_minutes:
                store = PartStore(args.output / f"{identifier}.parts.json")
            print(f"Reading captions for {identifier}...", file=sys.stderr)
            if args.transcript:
                transcript = load_transcript(args.transcript, identifier)
            elif args.no_captions:
                transcript = Transcript(identifier, "none", "No captions requested", [])
            else:
                try:
                    transcript = fetch_transcript(identifier, args.languages)
                except ClarityError as exc:
                    if args.mode != "vision":
                        raise
                    print(f"Caption retrieval failed; continuing with visual evidence only: {exc}", file=sys.stderr)
                    transcript = Transcript(identifier, "none", "Captions unavailable", [])
            if transcript.segments:
                saved = save_transcript(transcript, args.output)
                print(f"Saved {len(transcript.segments)} caption segments: {saved}", file=sys.stderr)
            visual_metadata = None
            llm = None
            if args.mode == "vision":
                from .vision import (analyze_video, analyze_video_in_parts, analyze_video_single_call,
                                     load_existing_frames, prepare_frames)
                existing = load_existing_frames(identifier, args.output, args.frame_interval, args.max_frames)
                if existing is not None:
                    manifest, manifest_path = existing
                    print(f"Reusing {len(manifest['frames'])} existing frames: {manifest_path}", file=sys.stderr)
                else:
                    print("Finding slides, diagrams, code and other visual changes (this can take a few minutes)...", file=sys.stderr)
                    manifest, manifest_path = prepare_frames(identifier, args.output, args.video_file,
                                                            args.frame_interval, args.max_frames, args.max_download_mb)
                    print(f"Saved {len(manifest['frames'])} frames: {manifest_path}", file=sys.stderr)
                if args.extract_only:
                    print(f"{manifest_path} (extraction only; no visual interpretation or summary generated)")
                    continue
                llm = RecordedLLM(create_llm(), args.output / f"{identifier}.llm-calls.jsonl", args.provider)
                if args.part_minutes:
                    summary, visual_metadata = analyze_video_in_parts(transcript, manifest, args.output, llm,
                                                                      args.output_language, args.part_minutes,
                                                                      not args.no_check, store)
                elif args.single_call:
                    summary, visual_metadata = analyze_video_single_call(transcript, manifest, args.output, llm,
                                                                         args.output_language)
                else:
                    summary, visual_metadata = analyze_video(transcript, manifest, args.output, llm,
                                                            args.output_language, args.chunk_size)
            elif args.mode == "llm":
                llm = RecordedLLM(create_llm(), args.output / f"{identifier}.llm-calls.jsonl", args.provider)
                if args.part_minutes:
                    summary = llm_summary_in_parts(transcript, llm, args.output_language, args.part_minutes,
                                                   not args.no_check, store)
                else:
                    summary = llm_summary(transcript, llm, args.output_language,
                                          sys.maxsize if args.single_call else args.chunk_size)
            else:
                summary = basic_summary(transcript)
            summary_path = save_summary(transcript, summary, args.mode, args.output,
                                        args.model if args.mode in ("llm", "vision") else None, visual_metadata,
                                        getattr(llm, "usage", None))
            if store:
                store.finish()
            if getattr(llm, "usage", None):
                print(f"Token usage: {format_usage(llm.usage)}", file=sys.stderr)
            print(summary_path)
            print(summary_path.with_suffix(".html"))
        except (ClarityError, OSError) as exc:
            failures += 1
            print(f"Error for {value}: {exc}", file=sys.stderr)
            if store and store.parts:
                print("The finished parts are saved. Run the same command again to continue from there.", file=sys.stderr)
    return 1 if failures else 0
