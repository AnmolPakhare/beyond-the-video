"""NVIDIA chat completions API."""
from __future__ import annotations

import json
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

from ..errors import ClarityError, ImageInputUnavailable
from .base import LLMClient, encode_image, frame_label
from .transport import error_message, send_request
from .usage import add_usage


class NvidiaLLM(LLMClient):
    """NVIDIA OpenAI-compatible chat completions provider."""

    def __init__(self, api_key: str, model: str, max_calls: int = 40,
                 base_url: str = "https://integrate.api.nvidia.com/v1"):
        if not api_key or not model:
            raise ClarityError("LLM mode requires NVIDIA_API_KEY and --model (or NVIDIA_MODEL).")
        super().__init__(model, max_calls)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def generate(self, instructions: str, material: str) -> str:
        return self._request(instructions, [{"role": "user", "content": material}])

    def generate_images(self, instructions: str, material: str, images: list[tuple[float, Path]]) -> str:
        content = [{"type": "text", "text": material}]
        for seconds, path in images:
            content.append({"type": "text", "text": frame_label(seconds)})
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + encode_image(path)}})
        return self._request(instructions, [{"role": "user", "content": content}])

    def _request(self, instructions: str, messages: list[dict]) -> str:
        self._count_call()
        payload = json.dumps({"model": self.model, "messages": [{"role": "system", "content": instructions}, *messages],
                              "stream": False, "max_tokens": 8192}).encode()
        request = Request(self.base_url + "/chat/completions", data=payload,
                          headers={"Authorization": "Bearer " + self.api_key,
                                   "Accept": "application/json", "Content-Type": "application/json"})
        try:
            data = self.last_response = send_request(request, "NVIDIA", 300, lambda body: b"safety screening" in body.lower())
        except HTTPError as exc:
            message = error_message(exc.body)
            # Retries cannot fix a failed image safety screening, so send_request gives up on it at once.
            safety_outage = "safety screening" in message.lower()
            detail = f" NVIDIA says: {message}" if message else ""
            if safety_outage:
                raise ImageInputUnavailable(
                    f"NVIDIA request failed (HTTP {exc.code}).{detail} NVIDIA's image safety screening is down, "
                    "so requests with frames are rejected. Retry vision mode later, use --mode llm, "
                    "or use another provider. Extracted frames remain saved."
                ) from exc
            raise ClarityError(
                f"NVIDIA request failed (HTTP {exc.code}).{detail} "
                "Check the API key, model access, quota, and service status."
            ) from exc
        except (HTTPException, OSError) as exc:
            raise ClarityError("Could not reach the NVIDIA LLM service. Transcript is saved; retry later.") from exc
        except ValueError as exc:
            raise ClarityError("The NVIDIA LLM service returned invalid JSON.") from exc
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            add_usage(self.usage, usage.get("prompt_tokens"), usage.get("completion_tokens"))
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ClarityError("The NVIDIA LLM response was incomplete. No partial summary was accepted.")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        text = message.get("content", "") if isinstance(message, dict) else ""
        if isinstance(text, list):
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        text = text.strip() if isinstance(text, str) else ""
        if not text:
            raise ClarityError("NVIDIA returned no summary text.")
        return text
