"""Comparing finished notes with the captions and applying the corrections."""
from __future__ import annotations

import difflib
import json
import re
import sys

from .citations import TIMES
from .errors import ClarityError
from .prompts import CHECK_INSTRUCTIONS


def _checkable_lines(lines: list[str]) -> dict[int, str]:
    """Map the index of each main idea or numbered point to its list prefix; skip code, boxes and tables."""
    result, fenced = {}, False
    for index, line in enumerate(lines):
        if re.match(r"[\s>]*```", line):
            fenced = not fenced
        elif not fenced and (item := re.match(r"\d+[.)]\s+", line)):
            result[index] = item.group()
        elif not fenced and re.match(r"[^\s>#|!\[-]", line) and re.search(rf"\[{TIMES}\]\s*$", line):
            result[index] = ""
    return result


def _seconds(time: str) -> int:
    seconds = 0
    for part in time.split(":"):
        seconds = seconds * 60 + int(part)
    return seconds


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", re.sub(rf"\[{TIMES}\]", " ", text).lower())


def _repeats_misheard_word(old: str, new: str, captions: str) -> bool:
    """Tell whether an edit replaces a word with a piece of it that the captions split off.

    Automatic captions write "async only" as "a sync only", so a checker that trusts them turns "async" into "sync",
    the opposite. Only captions within 15 seconds of the point count, since "a sync" can also be what was said.
    """
    time = re.search(rf"\[({TIMES})\]\s*$", new)
    if not time:
        return False
    near = [text for stamp, text in re.findall(rf"(?m)^\[({TIMES})\] (.*)$", captions)
            if abs(_seconds(stamp) - _seconds(time.group(1))) <= 15]
    spoken, before, after = _words(" ".join(near)), _words(old), _words(new)
    for kind, i1, i2, j1, j2 in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if kind != "replace":
            continue
        for word in before[i1:i2]:
            for size in (2, 3):
                for index in range(len(spoken) - size + 1):
                    pieces = spoken[index:index + size]
                    if "".join(pieces) == word and set(pieces) & set(after[j1:j2]):
                        return True
    return False


def apply_check(markdown: str, reply: str, start: float, end: float, captions: str = "") -> tuple[str, int, int]:
    """Apply a checker's JSON edits; return the notes and how many points were corrected and added.

    Edits that name an unknown line, lack a timestamp from this part or repeat a misheard caption are ignored.
    """
    try:
        edits = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])
    except ValueError as exc:
        raise ClarityError("The check did not return usable corrections.") from exc
    lines = markdown.splitlines()
    allowed = _checkable_lines(lines)

    def valid(kind, key):
        rows = edits.get(kind)
        for row in rows if isinstance(rows, list) else []:
            line, text = (row.get(key), row.get("text")) if isinstance(row, dict) else (None, None)
            if type(line) is not int or line - 1 not in allowed or not isinstance(text, str):
                continue
            text = re.sub(r"^\d+[.)]\s+", "", " ".join(text.split()))
            cited = re.search(rf"\[({TIMES})\]$", text)
            if cited and start - 1 <= _seconds(cited.group(1)) <= end + 1:
                yield line - 1, text

    corrected = {index: text for index, text in valid("replace", "line")
                 if allowed[index] + text != lines[index]
                 and not _repeats_misheard_word(lines[index][len(allowed[index]):], text, captions)}
    added: dict[int, list[str]] = {}
    for index, text in valid("add", "after"):
        # Keep a snapshot next to the point it illustrates.
        position = index
        for following in range(index + 1, len(lines)):
            if re.match(r"\s*\[\[\s*snapshot", lines[following], re.IGNORECASE):
                position = following
            elif lines[following].strip():
                break
        added.setdefault(position, []).append(text)
    result, number, fenced = [], 0, False
    for index, line in enumerate(lines):
        if index in corrected:
            line = allowed[index] + corrected[index]
        if re.match(r"[\s>]*```", line):
            fenced = not fenced
        if line.startswith("## ") and not fenced:
            number = 0
        if allowed.get(index):
            number += 1
            line = re.sub(r"^\d+", str(number), line)
        result.append(line)
        if index in added:
            if index in allowed and not allowed[index]:
                result.append("")  # A list needs a blank line after the main idea.
            for text in added[index]:
                number += 1
                result.append(f"{number}. {text}")
    return "\n".join(result), len(corrected), sum(map(len, added.values()))


def check_part(markdown: str, llm, output_language: str, captions: dict[str, str], start: float,
               end: float) -> tuple[str, bool]:
    """Ask the model to compare one part with its captions. Returns the notes, unchanged if this fails, and success.

    captions holds the part's own captions and those just outside it, as the writer of the part received them.
    """
    lines = markdown.splitlines()
    allowed = _checkable_lines(lines)
    numbered = "\n".join(f"{index + 1}| {line}" if index in allowed else line for index, line in enumerate(lines))
    checked = False
    llm.low_thinking = True  # Otherwise the model spends far more on thinking here than on writing the notes.
    try:
        reply = llm.generate(CHECK_INSTRUCTIONS.format(language=output_language),
                             json.dumps({**captions, "notes": numbered}, ensure_ascii=False))
        markdown, corrected, added = apply_check(markdown, reply, start, end, captions["captions"])
        checked = True
        print(f"  Check: {corrected} points corrected, {added} added.", file=sys.stderr)
    except ClarityError as exc:
        print(f"Warning: this part was not checked: {exc}", file=sys.stderr)
    finally:
        llm.low_thinking = False
    return markdown, checked
