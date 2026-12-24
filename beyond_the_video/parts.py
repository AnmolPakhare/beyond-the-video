"""Writing notes one stretch of video at a time, and keeping finished parts for a rerun."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

from .checks import check_part
from .citations import TIMES
from .errors import ClarityError
from .prompts import DIRECT_STYLE, GROUNDING, coverage_target
from .transcript import Transcript, timestamp


class PartStore:
    """Keeps finished parts on disk, so a rerun after a failure does not pay for them again.

    A part is reused only if its provider, model, prompt, captions and frames are all unchanged.
    """

    def __init__(self, path: Path):
        self.path = path
        self.incomplete = False  # Set when a check or the recap failed, so that a rerun can retry just that.
        try:
            parts = json.loads(path.read_text(encoding="utf-8"))["parts"]
            self.parts = {key: part for key, part in parts.items()
                          if isinstance(part["markdown"], str) and isinstance(part["checked"], bool)}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self.parts = {}  # Nothing saved, or not readable: write every part again.

    @staticmethod
    def key(*request) -> str:
        return hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

    def save(self, key: str, label: str, markdown: str, checked: bool) -> None:
        self.parts[key] = {"part": label, "checked": checked, "markdown": markdown}
        temporary = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps({"parts": self.parts}, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary, self.path)  # A crash while writing cannot damage the parts saved earlier.
        except OSError as exc:
            print(f"Warning: could not save this part for a later rerun: {exc}", file=sys.stderr)

    def finish(self) -> None:
        """Remove the saved parts once the summary is written, so that the next run writes fresh notes."""
        if self.incomplete:
            print("Some steps failed. Run the same command again to retry only those.", file=sys.stderr)
            return
        try:
            self.path.unlink(missing_ok=True)
        except OSError as exc:
            print(f"Warning: could not remove {self.path}; the next run will reuse its parts: {exc}", file=sys.stderr)


def tidy_headings(markdown: str) -> str:
    """Give ## headings one format, because separately written parts differ: no timestamp and no final period.

    A timestamp taken from a heading moves to the main idea below it if that has none.
    """
    lines, fenced, moved = markdown.splitlines(), False, None
    for index, line in enumerate(lines):
        if re.match(r"[\s>]*```", line):
            fenced = not fenced
        if fenced or not line.strip():
            continue
        if heading := re.match(rf"(##\s+.*?)\s*(\[{TIMES}\])?\s*$", line):
            title, moved = heading.groups()
            lines[index] = re.sub(r"(?<!\.)\.$", "", title)
            continue
        if moved and re.match(r"(?!```|\d+[.)]\s)[^\s>#|!\[-]", line) and not re.search(rf"\[{TIMES}\]\s*$", line):
            lines[index] = f"{line.rstrip()} {moved}"
        moved = None
    return "\n".join(lines)


def write_in_parts(transcript: Transcript, llm, output_language: str, minutes: float, instructions: str, send,
                   length: float = 0, check: bool = True, store: PartStore | None = None,
                   evidence=lambda start, end: None) -> str:
    """Write the notes one stretch of video at a time, because a single response condenses long videos.

    send(instructions, material, start, end) makes the call for one part and returns its Markdown.
    evidence(start, end) identifies what send adds to the material, so that store notices when it changes.
    """
    segments = transcript.segments
    length = max([length] + [segment.start + 0.001 for segment in segments[-1:]])
    count = max(1, round(length / (minutes * 60)))
    captions = lambda rows: "".join(f"[{timestamp(row.start)}] {row.text}\n" for row in rows)
    sections, written = [], []
    for index in range(count):
        start = length * index / count
        end = length * (index + 1) / count if index + 1 < count else math.inf
        rows = [row for row in segments if start <= row.start < end]
        label = f"{timestamp(start)}-{timestamp(min(end, length))}"
        name = f"part {index + 1} of {count} ({label})"
        prompt = instructions + coverage_target(rows, 12)
        material = {
            "part": f"{index + 1} of {count}, covering {label}",
            "sections_already_written": list(sections),
            "context_before": captions(row for row in segments if start - 30 <= row.start < start),
            "captions": captions(rows) or "No captions for this part. Do not invent spoken claims.",
            "context_after": captions(row for row in segments if end <= row.start < end + 15),
        }
        key = saved = None
        if store:
            key = store.key(getattr(llm, "provider", None), getattr(llm, "model", None), prompt, material,
                            evidence(start, end))
            saved = store.parts.get(key)
        if saved:
            print(f"Reusing saved notes for {name}.", file=sys.stderr)
            text, checked = saved["markdown"], saved["checked"]
        else:
            print(f"Writing notes for {name}...", file=sys.stderr)
            llm.step = f"notes {name}"
            text = send(prompt, material, start, end)
            text, checked = re.sub(r"\A\s*#\s[^\n]*\n", "", text).strip(), False  # The title is written once, below.
            text = tidy_headings(text)
            if store:  # Saved before the check too, so an interrupted check does not lose the notes.
                store.save(key, label, text, False)
        if check and rows and not checked:
            llm.step = f"check {name}"
            nearby = {name: material[name] for name in ("context_before", "captions", "context_after")}
            text, checked = check_part(text, llm, output_language, nearby, start, min(end, length))
            if store and checked:
                store.save(key, label, text, True)
            elif store:
                store.incomplete = True
        sections += re.findall(r"(?m)^##\s+(.+)$", text)
        written.append(text)
    body = "\n\n".join(written)
    # Headings, main ideas and points are enough for a title and recap; code, boxes and images are not needed.
    outline = "\n".join(line for line in body.splitlines() if re.match(r"##\s|\d+\.\s", line))
    llm.step = "title, overview and recap"
    try:
        framing = llm.generate(
            GROUNDING + f"These are the points of finished learning notes. In {output_language}, write exactly three "
            "things in Markdown and nothing else: one # title naming the topic, an overview of two or three plain "
            "sentences, and then a ## heading for a recap with at most five numbered points. Use only what the "
            "points say, and keep their hedges. " + DIRECT_STYLE, outline)
    except ClarityError as exc:  # The notes themselves are complete, so keep them.
        print(f"Warning: the title and recap could not be written: {exc}", file=sys.stderr)
        framing = "# Learning notes"
        if store:
            store.incomplete = True
    opening, heading, recap = framing.strip().partition("\n## ")
    return f"{opening.strip()}\n\n{body}" + (f"\n\n## {recap.strip()}" if heading else "")
