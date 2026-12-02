"""Content-addressed SHA-256 audio segment cache."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE_SCHEMA_VERSION = "v9"


@dataclass(slots=True)
class CacheStats:
    """Summary of cached segment files on disk."""

    count: int
    total_bytes: int
    directory: Path


def compute_segment_key(
    *,
    engine: str,
    model_id: str,
    voice: str,
    speed: float,
    pitch: float = 0.0,
    tone: str,
    mood: str = "",
    blend_moods: bool = True,
    shift_pitch: bool = False,
    raw: bool = False,
    language: str,
    stress_terms: tuple[str, ...],
    text: str,
) -> str:
    """Compute a deterministic SHA-256 digest for one synthesized speech segment."""
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "engine": engine.lower(),
        "model": model_id,
        "voice": voice,
        "speed": round(float(speed), 3),
        "tone": tone.strip(),
        "mood": mood.strip().lower(),
        "blend_moods": bool(blend_moods),
        "shift_pitch": bool(shift_pitch),
        "language": language.strip(),
        "stress": list(stress_terms),
        "text": text,
    }
    if abs(float(pitch)) > 1e-4:
        payload["pitch"] = round(float(pitch), 3)
    if raw:
        payload["raw"] = True
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class SegmentCache:
    """Disk-backed WAV cache for individual speech chunks."""

    def __init__(self, cache_root: Path) -> None:
        self.directory = cache_root / "segments"
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path_for(self, key: str) -> Path:
        # Two-char shard prevents giant flat directories on large study libraries.
        shard = self.directory / key[:2]
        shard.mkdir(parents=True, exist_ok=True)
        return shard / f"{key}.wav"

    def get(self, key: str) -> tuple[np.ndarray, int] | None:
        path = self.directory / key[:2] / f"{key}.wav"
        if not path.exists():
            return None
        try:
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32767.0
            return pcm, sr
        except Exception:
            # Corrupted entry: drop it so it cleanly re-synthesizes.
            path.unlink(missing_ok=True)
            return None

    def put(self, key: str, audio: np.ndarray, sample_rate: int) -> Path:
        target = self._path_for(key)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pcm_i16 = (clipped * 32767.0).astype("<i2")
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm_i16.tobytes())
        os.replace(tmp, target)
        return target

    def stats(self) -> CacheStats:
        count = 0
        total_bytes = 0
        if self.directory.exists():
            for wav_file in self.directory.rglob("*.wav"):
                try:
                    total_bytes += wav_file.stat().st_size
                    count += 1
                except OSError:
                    pass
        return CacheStats(count=count, total_bytes=total_bytes, directory=self.directory)

    def clear(self) -> int:
        removed = 0
        if not self.directory.exists():
            return 0
        for wav_file in list(self.directory.rglob("*.wav")):
            try:
                wav_file.unlink()
                removed += 1
            except OSError:
                pass
        return removed
