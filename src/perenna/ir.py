"""Intermediate representation between document parsing and audio synthesis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SpeechSegment:
    """One atomic synthesizable speech unit with prosody and timing metadata."""

    text: str
    role: str = "narrator"
    voice_override: str | None = None
    engine_override: str | None = None
    tone: str = ""
    mood: str = ""
    speed: float = 1.0
    pitch: float = 0.0
    stress_terms: tuple[str, ...] = ()
    pause_before_ms: int = 0
    pause_after_ms: int = 0
    explicit_pause_after: bool = False
    chime_before: bool = False
    chapter_title: str | None = None
    section_index: int = 0
    source_line: int = 0

    def effective_engine(self, default_engine: str) -> str:
        return (self.engine_override or default_engine).lower()


@dataclass(slots=True)
class DocumentScript:
    """Normalized narration script ready for synthesis and chapter assembly."""

    title: str
    source_path: Path | None
    detected_mode: str
    segments: list[SpeechSegment] = field(default_factory=list)
    frontmatter: dict[str, Any] = field(default_factory=dict)
    skipped_blocks: int = 0

    def estimated_seconds(self) -> float:
        """Rough listening duration estimate (~150 wpm + configured pauses)."""
        total_ms = 0.0
        for seg in self.segments:
            words = max(1, len(seg.text.split()))
            wpm = 150.0 * max(0.5, min(2.0, seg.speed))
            speech_ms = (words / wpm) * 60_000.0
            total_ms += seg.pause_before_ms + speech_ms + seg.pause_after_ms
        return total_ms / 1000.0
