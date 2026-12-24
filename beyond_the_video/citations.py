"""Timestamps that notes use to cite moments in the video."""
from __future__ import annotations

import re


TIMES = r"(?:\d+:)?\d{1,2}:\d{2}"
_BARE_CITATION = re.compile(rf"(`[^`\n]*`)|(?<![\w!\]])\[({TIMES}(?:\s*[,;–-]\s*{TIMES})*)\](?!\()")


def link_timestamps(markdown: str, identifier: str) -> str:
    """Turn bare [m:ss] citations into links to that moment, leaving code untouched."""
    def link(match):
        label = match.group()
        seconds = 0
        for part in label.split(":"):
            seconds = seconds * 60 + int(part)
        return f"[{label}](https://youtu.be/{identifier}?t={seconds})"

    lines, fenced = [], False
    for line in markdown.split("\n"):
        fence = re.match(r"[\s>]*```", line)
        if fence:
            fenced = not fenced
        elif not fenced:
            line = _BARE_CITATION.sub(lambda m: m.group(1) or re.sub(TIMES, link, m.group(2)), line)
        lines.append(line)
    return "\n".join(lines)
