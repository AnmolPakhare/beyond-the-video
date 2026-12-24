"""Google Gemini API."""
from __future__ import annotations

import json
import re
import sys
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

from ..errors import ClarityError
from .base import LLMClient, encode_image, frame_label
from .transport import send_request
from .usage import add_usage


class GeminiLLM(LLMClient):
    def __init__(self, api_key: str, model: str, max_calls: int = 40, max_output_tokens: int = 48000):
        if not api_key or not model:
            raise ClarityError("Gemini mode requires GEMINI_API_KEY and --model (or GEMINI_MODEL).")
        super().__init__(model, max_calls)
        self.api_key = api_key
        self.max_output_tokens = max_output_tokens  # Gemini counts its thinking towards this limit.
        self.thinking_adjustable = True

    def generate(self, instructions: str, material: str) -> str:
        return self._request(instructions, [{"text": material}])

    def generate_images(self, instructions: str, material: str, images: list[tuple[float, Path]]) -> str:
        parts = [{"text": material}]
        for seconds, path in images:
            parts.append({"text": frame_label(seconds)})
            parts.append({"inlineData": {"mimeType": "image/jpeg",
                                         "data": encode_image(path)}})
        return self._request(instructions, parts)

    def _thinking_config(self) -> dict:
        """Ask for little thinking. This guides the model; only Gemini 2.5 treats it as a token budget."""
        if not self.low_thinking or not self.thinking_adjustable or re.search(r"gemini-(1|2\.0)|gemma", self.model):
            return {}
        return {"thinkingConfig": {"thinkingBudget": 1024} if "gemini-2.5" in self.model else {"thinkingLevel": "low"}}

    def _request(self, instructions: str, parts: list[dict]) -> str:
        self._count_call()
        thinking = self._thinking_config()
        payload = json.dumps({
            "systemInstruction": {"parts": [{"text": instructions}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"maxOutputTokens": self.max_output_tokens, **thinking},
        }).encode()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        request = Request(url, data=payload,
                          headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"})
        try:
            data = self.last_response = send_request(request, "Gemini", 600)
        except HTTPError as exc:
            detail = ""
            try:
                message = json.loads(exc.body).get("error", {}).get("message")
                if isinstance(message, str):
                    detail = f" {message}"
            except (ValueError, AttributeError):
                pass
            if exc.code == 400 and thinking and "thinking" in detail.lower():
                self.thinking_adjustable = False  # This model has no such setting, so use its default.
                return self._request(instructions, parts)
            if exc.code == 404:
                raise ClarityError(
                    f"Gemini model '{self.model}' was not found or is unavailable for this API key.{detail} "
                    "Use a model returned by the Gemini models list that supports generateContent and image input."
                ) from exc
            raise ClarityError(
                f"Gemini request failed (HTTP {exc.code}).{detail} "
                "Check the API key, model access, quota, and service status."
            ) from exc
        except (HTTPException, OSError) as exc:
            raise ClarityError("Could not reach the Gemini service. Transcript is saved; retry later.") from exc
        except ValueError as exc:
            raise ClarityError("The Gemini service returned invalid JSON.") from exc
        usage = data.get("usageMetadata") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            image_tokens = sum(item.get("tokenCount", 0) for item in usage.get("promptTokensDetails", [])
                               if isinstance(item, dict) and item.get("modality") == "IMAGE"
                               and isinstance(item.get("tokenCount"), int))
            add_usage(self.usage, usage.get("promptTokenCount"), usage.get("candidatesTokenCount"),
                       usage.get("thoughtsTokenCount"), image_tokens)
        text = "\n".join(part.get("text", "") for candidate in data.get("candidates", [])
                         for part in candidate.get("content", {}).get("parts", [])
                         if isinstance(part, dict)).strip()
        if not text:
            raise ClarityError("The Gemini response contained no summary text.")
        if any(candidate.get("finishReason") == "MAX_TOKENS" for candidate in data["candidates"]):
            print("Warning: Gemini reached its output limit, so part of the notes may be cut off.", file=sys.stderr)
        return text
