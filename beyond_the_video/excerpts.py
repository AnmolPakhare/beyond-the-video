"""Basic mode: excerpts chosen by word frequency, without an LLM."""
from __future__ import annotations

import re
from collections import Counter

from .transcript import Transcript, timestamp


STOP_WORDS = set("the a an and or to of in is it for on this that with as be are was you your we i they have has not from by at but can will so if then".split())


def basic_summary(transcript: Transcript) -> str:
    """Select representative excerpts across the entire video without an LLM."""
    blocks = []
    current = []
    size = 0
    for segment in transcript.segments:
        current.append(segment)
        size += len(segment.text)
        if size >= 450:
            blocks.append((current[0].start, " ".join(s.text for s in current)))
            current, size = [], 0
    if current:
        blocks.append((current[0].start, " ".join(s.text for s in current)))
    tokens = lambda text: [w for w in re.findall(r"\w+", text.lower()) if w not in STOP_WORDS and len(w) > 2]
    counts = Counter(w for _, text in blocks for w in tokens(text))
    score = lambda block: sum(counts[w] for w in set(tokens(block[1]))) / max(1, len(tokens(block[1]))) ** 0.5
    count = min(8, len(blocks))
    selected = []
    for index in range(count):
        section = blocks[index * len(blocks) // count:(index + 1) * len(blocks) // count]
        selected.append(max(section, key=score))
    lines = ["## Key transcript excerpts", "",
             "Basic mode selects excerpts across the video. It does not rewrite complex language or add examples; use LLM mode for that.", ""]
    for start, text in selected:
        # This truncation is only for the explicitly labeled extractive preview.
        excerpt = text[:650] + ("…" if len(text) > 650 else "")
        lines.append(f"- [{timestamp(start)}](https://youtu.be/{transcript.video_id}?t={int(start)}) — {excerpt}")
    return "\n".join(lines)
