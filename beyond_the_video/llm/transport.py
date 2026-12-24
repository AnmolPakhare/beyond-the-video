"""Sending requests to providers, with retries for problems that are likely to pass."""
from __future__ import annotations

import json
import math
import random
import re
import ssl
import sys
import time
from email.utils import parsedate_to_datetime
from http.client import HTTPException, InvalidURL
from urllib.error import HTTPError
from urllib.request import Request, urlopen


RETRY_DELAYS = (5, 10, 20, 40)  # Seconds before each retry, unless the provider asks for another wait.
MAX_RETRY_WAIT = 120  # A longer requested wait means a used-up quota, not a short outage.


def _requested_wait(exc: HTTPError) -> float | None:
    """Seconds the provider asks to wait, from the Retry-After header or Gemini's retryDelay."""
    value = exc.headers.get("Retry-After") if exc.headers else None
    if value:
        try:
            seconds = float(value)
        except ValueError:
            try:
                seconds = parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                seconds = math.nan
        if math.isfinite(seconds):
            return max(0.0, seconds)
    match = re.search(rb'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', exc.body)
    return float(match[1]) if match else None


def send_request(request: Request, name: str, timeout: float, give_up=lambda body: False, read=json.load,
          delays: tuple = RETRY_DELAYS, reconnect: bool = True):
    """Send a request and return read(response), retrying problems that are likely to pass.

    Raises the last error. HTTP errors carry their response as exc.body, because it can only be read once.
    """
    for attempt in range(len(delays) + 1):
        wait = None
        try:
            with urlopen(request, timeout=timeout) as response:
                return read(response)
        except HTTPError as exc:
            try:
                exc.body = exc.read() or b""
            except (OSError, HTTPException, AttributeError, KeyError, ValueError):
                exc.body = b""
            if exc.code not in (408, 429, 500, 502, 503, 504, 529) or attempt == len(delays) or give_up(exc.body):
                raise
            if re.search(rb'insufficient_quota|"quotaId"\s*:\s*"[^"]*PerDay', exc.body):
                raise  # Out of credit or over a daily limit: waiting a minute does not help.
            wait = _requested_wait(exc)
            if wait is not None and wait > MAX_RETRY_WAIT:
                print(f"  {name} asks to wait {wait / 60:.0f} minutes, so this request is not retried.", file=sys.stderr)
                raise
            problem = "is limiting requests" if exc.code == 429 else "is temporarily unavailable"
            problem += f" (HTTP {exc.code})"
        except (HTTPException, OSError) as exc:
            if isinstance(exc, TimeoutError):
                print(f"  {name} accepted the request but did not answer in time. It is not sent again, because the "
                      "provider may still charge for it.", file=sys.stderr)
                raise
            # An invalid address or certificate will not fix itself.
            if (not reconnect or attempt == len(delays) or isinstance(exc, InvalidURL)
                    or isinstance(getattr(exc, "reason", exc), ssl.SSLCertVerificationError)):
                raise
            problem = "could not be reached, or the connection dropped"
        # A little randomness keeps several runs from retrying at the same moment.
        wait = (delays[attempt] if wait is None else max(1, wait)) + random.random()
        print(f"  {name} {problem}. Trying again in {wait:.0f} seconds "
              f"(attempt {attempt + 2} of {len(delays) + 1})...", file=sys.stderr)
        time.sleep(wait)


def error_message(raw: bytes) -> str:
    """Return the error text from a provider's error response, or "" if there is none."""
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return raw.decode("utf-8", "replace").strip()[:300]
    error = data.get("error") if isinstance(data, dict) else None
    message = error.get("message") if isinstance(error, dict) else error
    if not isinstance(message, str) and isinstance(data, dict):
        message = data.get("detail") or data.get("message")
    return message.strip()[:300] if isinstance(message, str) else ""
