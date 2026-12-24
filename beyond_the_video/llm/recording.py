"""Keeping a log of every raw provider response."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


class RecordedLLM:
    """Wraps a provider client and appends every raw response, or error, to a JSON Lines file."""

    def __init__(self, llm, path: Path, provider: str):
        self.llm, self.path, self.provider = llm, path, provider
        self.model = getattr(llm, "model", None)
        self.step = None  # Set by callers to say what the next call is for.

    @property
    def usage(self):
        return getattr(self.llm, "usage", None)

    @property
    def low_thinking(self):
        return getattr(self.llm, "low_thinking", False)

    @low_thinking.setter
    def low_thinking(self, value):
        self.llm.low_thinking = value

    def generate(self, instructions: str, material: str) -> str:
        return self._record([], self.llm.generate, instructions, material)

    def generate_images(self, instructions: str, material: str, images: list[tuple[float, Path]]) -> str:
        return self._record(images, self.llm.generate_images, instructions, material, images)

    def _record(self, images, call, *args) -> str:
        self.llm.last_response = None
        calls, before = getattr(self.llm, "calls", None), dict(self.usage or {})
        started_at, started = datetime.now(timezone.utc), time.monotonic()
        error = None
        try:
            return call(*args)
        except BaseException as exc:  # Includes Ctrl+C: the tokens may already have been used.
            error = str(exc) or type(exc).__name__
            raise
        finally:
            if error is None or calls is None or self.llm.calls != calls:  # Skip calls refused before sending.
                raw = self.llm.last_response
                if isinstance(raw, dict) and isinstance(raw.get("message"), dict):  # Join streamed Ollama pieces.
                    raw = {**raw, "message": {key: "".join(value) if isinstance(value, list) else value
                                              for key, value in raw["message"].items()}}
                self._append({
                    "time": started_at.isoformat(timespec="seconds"), "provider": self.provider, "model": self.model,
                    "step": self.step, "frame_timestamps": [seconds for seconds, _ in images],
                    "duration_seconds": round(time.monotonic() - started, 1),
                    "tokens": {key: value - before.get(key, 0) for key, value in (self.usage or {}).items()
                               if key != "requests"},
                    "error": error, "raw_response": raw})

    def _append(self, entry: dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as exc:  # Never lose a paid response because the log could not be written.
            print(f"Warning: could not save the raw LLM response: {exc}", file=sys.stderr)
