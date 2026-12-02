"""Base protocol and data models for Perenna TTS engines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(slots=True)
class SynthesisRequest:
    """Normalized request passed to a TTS backend."""

    text: str
    voice: str
    speed: float = 1.0
    pitch: float = 0.0
    tone: str = ""
    mood: str = ""
    blend_moods: bool = True
    shift_pitch: bool = False
    language: str = "English"
    stress_terms: tuple[str, ...] = ()


@dataclass(slots=True)
class SynthesisResult:
    """Raw mono float32 audio returned by a TTS backend."""

    audio: np.ndarray
    sample_rate: int


class TTSBackend(Protocol):
    """Protocol implemented by all local TTS backends."""

    name: str
    model_id: str

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        """Synthesize one text chunk into mono float32 audio."""
        ...

    def list_voices(self) -> list[str]:
        """Return available voice identifiers for this backend."""
        ...

    def close(self) -> None:
        """Release model memory or background worker processes."""
        ...
