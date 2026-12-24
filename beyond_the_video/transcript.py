"""Captions: fetching, loading, cleaning, splitting and saving them."""
from __future__ import annotations

import html
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .errors import ClarityError


@dataclass(frozen=True)
class Segment:
    text: str
    start: float
    duration: float = 0


@dataclass
class Transcript:
    video_id: str
    language: str
    source: str
    segments: list[Segment]


def video_id(value: str) -> str:
    value = value.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value
    parsed = urlparse(value if "://" in value else "https://" + value)
    if parsed.scheme not in ("https", "http") or parsed.username or parsed.password:
        raise ClarityError("Use a YouTube video URL or an 11-character video ID.")
    host = (parsed.hostname or "").lower()
    parts = parsed.path.strip("/").split("/")
    candidate = ""
    if host in ("youtu.be", "www.youtu.be") and len(parts) == 1:
        candidate = parts[0]
    elif host in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        elif len(parts) == 2 and parts[0] in ("shorts", "embed", "live"):
            candidate = parts[1]
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        raise ClarityError("Use a YouTube video URL, not a channel or playlist URL.")
    return candidate


def clean_segments(rows: list[dict]) -> list[Segment]:
    result = []
    if not isinstance(rows, list):
        raise ClarityError("Transcript segments must be a JSON array.")
    for row in rows:
        try:
            if not isinstance(row["text"], str):
                raise ValueError()
            text = " ".join(html.unescape(re.sub(r"<[^>]+>", "", row["text"])).split())
            start, duration = float(row["start"]), float(row.get("duration", 0))
            if not all(math.isfinite(x) and x >= 0 for x in (start, duration)):
                raise ValueError()
            if result and start < result[-1].start:
                raise ValueError()
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ClarityError("Each segment needs text and finite, nonnegative timestamps in order.") from exc
        if text:
            segment = Segment(text, start, duration)
            if not result or segment != result[-1]:
                result.append(segment)
    if not result:
        raise ClarityError("The transcript contains no spoken text.")
    return result


def fetch_transcript(identifier: str, languages: list[str]) -> Transcript:
    try:
        from requests import Session
        from requests.exceptions import RequestException
        from youtube_transcript_api import YouTubeTranscriptApi
        from youtube_transcript_api._errors import YouTubeTranscriptApiException
    except ImportError as exc:
        raise ClarityError("Install dependencies with: python -m pip install -e .") from exc

    class TimeoutSession(Session):
        def request(self, *args, **kwargs):
            kwargs.setdefault("timeout", 30)
            return super().request(*args, **kwargs)

    try:
        with TimeoutSession() as session:
            fetched = YouTubeTranscriptApi(http_client=session).fetch(identifier, languages=languages)
        return Transcript(identifier, fetched.language_code,
                          "YouTube automatic captions" if fetched.is_generated else "YouTube manual captions",
                          clean_segments(fetched.to_raw_data()))
    except YouTubeTranscriptApiException as exc:
        raise ClarityError(
            f"YouTube could not provide captions ({type(exc).__name__}). "
            "Check that the video is public and captioned, or try --languages en hi. "
            "If YouTube blocks this network, retry later from a supported network, "
            "or use --transcript with a saved JSON transcript."
        ) from exc
    except RequestException as exc:
        raise ClarityError("Could not reach YouTube. Check your connection and retry.") from exc


def load_transcript(path: Path, identifier: str) -> Transcript:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ClarityError("Could not read transcript JSON.") from exc
    if isinstance(data, dict):
        if data.get("video_id", identifier) != identifier:
            raise ClarityError("The transcript video_id does not match the requested video.")
        rows, language = data.get("segments"), data.get("language", "unknown")
    else:
        rows, language = data, "unknown"
    return Transcript(identifier, str(language), "Imported transcript", clean_segments(rows))


def save_transcript(transcript: Transcript, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{transcript.video_id}.transcript.json"
    path.write_text(json.dumps(asdict(transcript), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def timestamp(seconds: float) -> str:
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"


def chunk_transcript(segments: list[Segment], limit: int = 12000) -> list[str]:
    """Keep every character, including unusually large individual caption rows."""
    if limit < 128:
        raise ClarityError("Chunk size must be at least 128 characters.")
    chunks, current = [], ""
    for segment in segments:
        prefix = f"[{timestamp(segment.start)}] "
        width = limit - len(prefix) - 1
        for offset in range(0, len(segment.text), width):
            line = prefix + segment.text[offset:offset + width] + "\n"
            if len(current) + len(line) > limit:
                chunks.append(current)
                current = ""
            current += line
    if current:
        chunks.append(current)
    return chunks
