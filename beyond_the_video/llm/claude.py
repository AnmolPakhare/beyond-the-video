"""Anthropic Messages API."""
from __future__ import annotations

import json
import sys
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

from ..errors import ClarityError
from .base import LLMClient, encode_image, frame_label
from .transport import error_message, send_request
from .usage import add_usage


class ClaudeLLM(LLMClient):
    """Anthropic Messages API provider."""

    def __init__(self, api_key: str, model: str, max_calls: int = 40, max_output_tokens: int = 32000):
        if not api_key or not model:
            raise ClarityError("LLM mode requires ANTHROPIC_API_KEY and --model (or CLAUDE_MODEL).")
        super().__init__(model, max_calls)
        self.api_key = api_key
        self.max_output_tokens = max_output_tokens  # Claude counts its thinking towards this limit.
        self.effort_adjustable = True

    def generate(self, instructions: str, material: str) -> str:
        return self._request(instructions, [{"type": "text", "text": material}])

    def generate_images(self, instructions: str, material: str, images: list[tuple[float, Path]]) -> str:
        content = []
        for seconds, path in images:  # Anthropic recommends placing images before the text about them.
            content.append({"type": "text", "text": frame_label(seconds)})
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg",
                "data": encode_image(path)}})
        return self._request(instructions, [*content, {"type": "text", "text": material}])

    def _request(self, instructions: str, content: list[dict]) -> str:
        self._count_call()
        body = {"model": self.model, "max_tokens": self.max_output_tokens, "system": instructions,
                "messages": [{"role": "user", "content": content}]}
        if self.effort_adjustable:  # Effort sets how much Claude thinks.
            body["output_config"] = {"effort": "low" if self.low_thinking else "medium"}
        request = Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
                          headers={"x-api-key": self.api_key, "anthropic-version": "2026-10-21",
                                   "Content-Type": "application/json"})
        try:
            data = self.last_response = send_request(request, "Claude", 600)
        except HTTPError as exc:
            message = error_message(exc.body)
            if exc.code == 400 and self.effort_adjustable and "effort" in message.lower():
                self.effort_adjustable = False  # Older models have no such setting, so use their default.
                return self._request(instructions, content)
            detail = f" Anthropic says: {message}" if message else ""
            raise ClarityError(
                f"Claude request failed (HTTP {exc.code}).{detail} "
                "Check the API key, model name, credit balance, and service status."
            ) from exc
        except (HTTPException, OSError) as exc:
            raise ClarityError("Could not reach the Claude service. Transcript is saved; retry later.") from exc
        except ValueError as exc:
            raise ClarityError("The Claude service returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise ClarityError("The Claude response was incomplete. No partial summary was accepted.")
        usage = data.get("usage")
        if isinstance(usage, dict):
            details = usage.get("output_tokens_details")
            thinking = details.get("thinking_tokens", 0) if isinstance(details, dict) else 0
            thinking = thinking if isinstance(thinking, int) else 0
            add_usage(self.usage, usage.get("input_tokens"), (usage.get("output_tokens") or 0) - thinking, thinking)
        stop = data.get("stop_reason")
        if stop == "refusal":  # Sending the same request again usually gets the same answer.
            details = data.get("stop_details")
            category = details.get("category") if isinstance(details, dict) else None
            raise ClarityError("Claude's safety checks declined this request" + (f" ({category})" if category else "")
                               + ". Try another model or provider for this video.")
        text = "\n".join(part.get("text", "") for part in data.get("content") or []
                         if isinstance(part, dict) and part.get("type") == "text").strip()
        if not text:
            raise ClarityError("Claude returned no summary text"
                               + (" because it reached its output limit." if stop == "max_tokens" else "."))
        if stop in ("max_tokens", "model_context_window_exceeded"):
            print("Warning: Claude reached its output limit, so part of the notes may be cut off.", file=sys.stderr)
        return text
