"""Errors shown to the user as messages, without a traceback."""
from __future__ import annotations


class ClarityError(Exception):
    """An actionable error suitable for display without a traceback."""


class ImageInputUnavailable(ClarityError):
    """The provider is up but currently rejects requests that contain images."""
