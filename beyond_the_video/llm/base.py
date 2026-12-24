"""What every LLM provider has in common."""
from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from pathlib import Path

from ..errors import ClarityError
from ..transcript import timestamp
from .usage import new_usage


class LLMClient(ABC):
    """A provider client. Subclasses build the request and read the response in their provider's format."""

    def __init__(self, model: str, max_calls: int):
        if max_calls < 1:
            raise ClarityError("--max-calls must be positive.")
        self.model = model
        self.max_calls, self.calls = max_calls, 0
        self.low_thinking = False  # Set by callers for steps that need little reasoning; not every provider uses it.
        self.usage = new_usage()
        self.last_response = None  # The provider's unmodified response, kept for RecordedLLM.

    @abstractmethod
    def generate(self, instructions: str, material: str) -> str:
        """Return the model's answer to a text-only request."""

    @abstractmethod
    def generate_images(self, instructions: str, material: str, images: list[tuple[float, Path]]) -> str:
        """Return the model's answer to a request with video frames, given as (seconds, JPEG path)."""

    def _count_call(self) -> None:
        """Count a request before it is sent, and refuse it once the limit is reached."""
        if self.calls >= self.max_calls:
            raise ClarityError("LLM call limit reached. Increase --max-calls. Extracted source files remain saved.")
        self.calls += 1


def frame_label(seconds: float) -> str:
    """The text that tells the model when the frame next to it was on screen."""
    return f"Video frame at [{timestamp(seconds)}] ({seconds:.3f} seconds)"


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")
