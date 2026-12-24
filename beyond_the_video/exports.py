"""Saving finished notes as Markdown, HTML and JSON."""
from __future__ import annotations

import json
from pathlib import Path

from .html_export import render_page
from .transcript import Transcript


def _source_note(visual_metadata: dict | None) -> str:
    if not visual_metadata:
        return "These notes use spoken captions. Visual-only information is not included."
    analyzed = visual_metadata.get("analyzed_frame_count", visual_metadata.get("frame_count"))
    if analyzed == 0:
        return ("The video frames could not be analyzed because the model provider rejected image input, so these "
                "notes use spoken captions only. Visual-only information is not included.")
    if analyzed is not None and analyzed < visual_metadata.get("frame_count", analyzed):
        return (f"These notes combine available captions with {analyzed} of {visual_metadata['frame_count']} sampled "
                "video frames; the provider rejected image input for the rest. Brief visuals between samples may be missed.")
    return "These notes combine available captions with sampled video frames. Brief visuals between samples may be missed."


def save_summary(transcript: Transcript, summary: str, mode: str, output: Path, model: str | None = None,
                 visual_metadata: dict | None = None, token_usage: dict | None = None) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    header = (f"# BeyondTheVideo learning notes\n\n"
              f"Video: https://www.youtube.com/watch?v={transcript.video_id}\n\n"
              f"Source: {transcript.source} · Caption language: {transcript.language} · Mode: {mode}\n\n"
              + _source_note(visual_metadata) + "\n\n")
    path = output / f"{transcript.video_id}.summary.md"
    path.write_text(header + summary + "\n", encoding="utf-8")
    (output / f"{transcript.video_id}.summary.html").write_text(
        render_summary_html(transcript, summary, mode, model, visual_metadata), encoding="utf-8")
    data = {"video_id": transcript.video_id, "mode": mode, "model": model,
            "source": transcript.source, "caption_language": transcript.language,
            "summary_markdown": summary, "segment_count": len(transcript.segments)}
    if visual_metadata:
        data["visual_analysis"] = visual_metadata
    if token_usage:
        data["token_usage"] = token_usage
    (output / f"{transcript.video_id}.summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def render_summary_html(transcript: Transcript, summary: str, mode: str, model: str | None,
                        visual_metadata: dict | None = None) -> str:
    meta = (f"Source: {transcript.source} · Caption language: {transcript.language} · Mode: {mode}"
            + (f" · Model: {model}" if model else ""))
    return render_page(transcript.video_id, summary, meta, _source_note(visual_metadata), visual_metadata)
