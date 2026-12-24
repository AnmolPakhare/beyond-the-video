"""LLM mode: notes written from captions alone."""
from __future__ import annotations

import json

from .citations import link_timestamps
from .errors import ClarityError
from .parts import PartStore, write_in_parts
from .prompts import BEYOND_VIDEO, GROUNDING, NOTE_STYLE, PART_STYLE, coverage_target
from .transcript import Transcript, chunk_transcript


def caption_notes(transcript: Transcript, llm, chunk_size: int = 12000) -> str:
    """Timestamped caption material that fits one request: the transcript itself, or condensed section notes."""
    chunks = chunk_transcript(transcript.segments, chunk_size)
    notes = chunks
    if len(chunks) > 1:
        llm.step = "condense captions"
        notes = [llm.generate(GROUNDING + "Extract concise factual learning notes from this section. "
                 "Write one line per point with its timestamp. Retain every definition, reason, example, anecdote, "
                 "number, name, command, recommendation, disagreement and qualification. "
                 "Do not add your own examples. Keep under 5000 characters.", chunk) for chunk in chunks]
        for _ in range(8):
            if len("\n\n".join(notes)) <= 24000:
                break
            groups, group = [], []
            for note in notes:
                if group and len("\n\n".join(group + [note])) > 12000:
                    groups.append(group)
                    group = []
                group.append(note)
            if group:
                groups.append(group)
            llm.step = "merge caption notes"
            notes = [llm.generate(GROUNDING + "Merge these learning notes, preserving topic coverage, "
                     "timestamps, definitions and caveats. Keep under 2500 characters. "
                     "Do not introduce examples or new claims.", "\n\n".join(group)) for group in groups]
        if len("\n\n".join(notes)) > 24000:
            raise ClarityError("Notes could not be reduced to the input limit; try smaller chunks.")
    return "\n\n".join(notes)


def llm_summary(transcript: Transcript, llm, output_language: str = "English", chunk_size: int = 12000) -> str:
    notes = caption_notes(transcript, llm, chunk_size)
    full_captions = len(chunk_transcript(transcript.segments, chunk_size)) == 1
    instructions = (GROUNDING + NOTE_STYLE.format(language=output_language)
                    + (coverage_target(transcript.segments) if full_captions else "") + BEYOND_VIDEO
                    + "Do not include external URLs.")
    llm.step = "final notes"
    return link_timestamps(llm.generate(instructions, notes), transcript.video_id)


def llm_summary_in_parts(transcript: Transcript, llm, output_language: str = "English", minutes: float = 8,
                         check: bool = True, store: PartStore | None = None) -> str:
    instructions = (GROUNDING + PART_STYLE.format(language=output_language) + BEYOND_VIDEO
                    + "Do not include external URLs. ")
    notes = write_in_parts(transcript, llm, output_language, minutes, instructions,
                           lambda text, material, start, end: llm.generate(text, json.dumps(material, ensure_ascii=False)),
                           check=check, store=store)
    return link_timestamps(notes, transcript.video_id)
