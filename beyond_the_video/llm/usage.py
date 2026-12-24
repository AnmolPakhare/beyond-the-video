"""Counting the tokens that providers report."""
from __future__ import annotations


def new_usage() -> dict:
    """Token totals reported by the provider; counts it does not report stay 0."""
    return {"requests": 0, "input_tokens": 0, "image_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}


def add_usage(usage: dict, input_tokens=0, output_tokens=0, thinking_tokens=0, image_tokens=0) -> None:
    usage["requests"] += 1
    for key, value in (("input_tokens", input_tokens), ("output_tokens", output_tokens),
                       ("thinking_tokens", thinking_tokens), ("image_tokens", image_tokens)):
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            usage[key] += value


def format_usage(usage: dict) -> str:
    images = f" ({usage['image_tokens']:,} from images)" if usage["image_tokens"] else ""  # Few providers report this.
    text = (f"{usage['requests']} requests, {usage['input_tokens']:,} input tokens{images}, "
            f"{usage['output_tokens']:,} output tokens")
    return text + (f" (+{usage['thinking_tokens']:,} thinking)" if usage["thinking_tokens"] else "")
