"""Local Ollama server."""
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


class OllamaLLM(LLMClient):
    def __init__(self, model: str, max_calls: int = 40, host: str = "http://localhost:11434",
                 num_ctx: int = 12288):
        if not model:
            raise ClarityError("Ollama mode requires --model (or OLLAMA_MODEL).")
        super().__init__(model, max_calls)
        if num_ctx < 1:
            raise ClarityError("--ollama-context must be positive.")
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx

    def generate(self, instructions: str, material: str) -> str:
        return self._request(instructions, material)

    def generate_images(self, instructions: str, material: str, images: list[tuple[float, Path]]) -> str:
        image_data = []
        image_notes = []
        for seconds, path in images:
            image_notes.append(frame_label(seconds))
            image_data.append(encode_image(path))
        prompt = material
        if image_notes:
            prompt += "\n\n" + "\n".join(image_notes)
        return self._request(instructions, prompt, image_data)

    def _request(self, instructions: str, material: str, images: list[str] | None = None) -> str:
        self._count_call()
        message: dict[str, object] = {"role": "user", "content": material}
        if images:
            message["images"] = images
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": instructions}, message],
            "stream": True,
            "options": {"num_ctx": self.num_ctx, "num_predict": 6000},
        }).encode()
        request = Request(self.host + "/api/chat", data=payload,
                          headers={"Content-Type": "application/json"})

        def read(response):
            parts, thinking = [], []
            complete = False
            for line in response:
                if not line.strip():
                    continue
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ClarityError("Ollama returned an invalid streaming response.")
                if isinstance(data.get("error"), str):
                    raise ClarityError(f"Ollama request failed: {data['error'][:500]}")
                response_message = data.get("message")
                if isinstance(response_message, dict):
                    text_part = response_message.get("content")
                    if isinstance(text_part, str):
                        parts.append(text_part)
                    if isinstance(response_message.get("thinking"), str):
                        thinking.append(response_message["thinking"])
                # The stream arrives in pieces, so keep the latest one with all the text so far.
                self.last_response = {**data, "message": {"content": parts, "thinking": thinking}}
                if data.get("done") is True:
                    complete = True
                    add_usage(self.usage, data.get("prompt_eval_count"), data.get("eval_count"))
            if not complete:
                raise ClarityError("The Ollama response was incomplete. No partial summary was accepted.")
            return {"message": {"content": "".join(parts)}, "done": True}

        try:
            # Ollama runs on this machine, so a refused connection means it is stopped, not briefly unavailable.
            data = send_request(request, "Ollama", 600, read=read, delays=(1, 2), reconnect=False)
        except HTTPError as exc:
            try:
                error_data = json.loads(exc.body)
            except ValueError:
                error_data = {}
            detail = error_data.get("error") if isinstance(error_data, dict) else None
            message = f"Ollama request failed (HTTP {exc.code})."
            if isinstance(detail, str) and detail.strip():
                message += f" Ollama: {detail.strip()[:500]}"
            else:
                message += " Check that Ollama is running and the model is available."
            raise ClarityError(message) from exc
        except (HTTPException, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            detail = str(reason).strip()
            message = "Could not reach Ollama"
            if detail:
                message += f" ({detail[:300]})"
            if "timed out" in detail.lower() or "timeout" in detail.lower():
                message += (
                    ". Ollama did not return data within 10 minutes. Check whether the model is still "
                    "loading or the machine is under memory pressure; try a smaller model or --chunk-size "
                    "6000. The transcript is saved."
                )
            else:
                message += (
                    ". Check that Ollama is running and responsive; restart it if it stopped while loading "
                    "the model. The transcript is saved."
                )
            raise ClarityError(message) from exc
        except ValueError as exc:
            raise ClarityError("Ollama returned invalid JSON.") from exc
        if not isinstance(data, dict) or data.get("done") is False:
            raise ClarityError("The Ollama response was incomplete. No partial summary was accepted.")
        response_message = data.get("message")
        if not isinstance(response_message, dict):
            raise ClarityError("Ollama returned no summary text.")
        text = response_message.get("content", "")
        if not isinstance(text, str) or not text.strip():
            raise ClarityError("Ollama returned no summary text.")
        return text.strip()
