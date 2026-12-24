"""OpenAI Responses API."""
from __future__ import annotations

import json
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

from ..errors import ClarityError
from .base import LLMClient, encode_image, frame_label
from .transport import send_request
from .usage import add_usage


class OpenAILLM(LLMClient):
    def __init__(self, api_key: str, model: str, max_calls: int = 40):
        if not api_key or not model:
            raise ClarityError("LLM mode requires OPENAI_API_KEY and --model (or OPENAI_MODEL).")
        super().__init__(model, max_calls)
        self.api_key = api_key

    def generate(self, instructions: str, material: str) -> str:
        return self._request(instructions, material)

    def generate_images(self, instructions: str, material: str, images: list[tuple[float, Path]]) -> str:
        content = [{"type": "input_text", "text": material}]
        for seconds, path in images:
            content.append({"type": "input_text", "text": frame_label(seconds)})
            content.append({"type": "input_image", "detail": "high",
                            "image_url": "data:image/jpeg;base64," + encode_image(path)})
        return self._request(instructions, [{"role": "user", "content": content}])

    def _request(self, instructions: str, material) -> str:
        self._count_call()
        payload = json.dumps({"model": self.model, "instructions": instructions,
                              "input": material, "store": False, "max_output_tokens": 16000}).encode()
        request = Request("https://api.openai.com/v1/responses", data=payload,
                          headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"})
        try:
            data = self.last_response = send_request(request, "The LLM service", 300)
        except HTTPError as exc:
            raise ClarityError(f"LLM request failed (HTTP {exc.code}). Check the API key, model access, quota, and service status.") from exc
        except (HTTPException, OSError) as exc:
            raise ClarityError("Could not reach the LLM service. Transcript is saved; retry later.") from exc
        except ValueError as exc:
            raise ClarityError("The LLM service returned invalid JSON.") from exc
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            details = usage.get("output_tokens_details")
            reasoning = details.get("reasoning_tokens", 0) if isinstance(details, dict) else 0
            add_usage(self.usage, usage.get("input_tokens"),
                       (usage.get("output_tokens") or 0) - (reasoning if isinstance(reasoning, int) else 0), reasoning)
        if not isinstance(data, dict) or data.get("status") != "completed":
            raise ClarityError("The LLM response was incomplete. No partial summary was accepted.")
        text = "\n".join(part.get("text", "") for item in data.get("output", [])
                         if item.get("type") == "message" for part in item.get("content", [])
                         if part.get("type") == "output_text").strip()
        if not text:
            raise ClarityError("The LLM returned no summary text.")
        return text
