"""Audio DSP, loudness normalization, MP3 encoding, ID3 chapters, and lock-safe output."""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from perenna.config import DEFAULT_SAMPLE_RATE

# Clean studio speech mastering chain (ffmpeg built-in filters, zero extra deps):
# 65 Hz highpass removes sub-bass rumble while keeping deep baritone fundamentals (e.g. 87 Hz Onyx)
# intact; zero presence-scooping EQ so vocal grit/clarity stays untouched; gentle 1.6:1 glue above
# -16 dBFS (makeup=1.08 = +0.67 dB, NOT +3.5 dB) preserves mood loudness contrast; and true-peak
# limiter keeps peaks safely below -0.72 dBFS with level=disabled (no auto-boost).
STUDIO_MASTER_AF = (
    "highpass=f=65,"
    "acompressor=threshold=-16dB:ratio=1.6:attack=18:release=160:makeup=1.08,"
    "alimiter=limit=0.92:attack=5:release=60:level=disabled"
)


@dataclass(slots=True)
class ChapterMark:
    """Chapter boundary inside a merged MP3 file."""

    title: str
    start_ms: int
    end_ms: int


@dataclass(slots=True)
class WriteResult:
    """Result of writing a final MP3 file (including Windows lock fallback info)."""

    output_path: Path
    duration_seconds: float
    chapters: list[ChapterMark]
    locked_fallback: bool = False
    requested_path: Path | None = None


def resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Lightweight high-precision linear resampler when sample rates differ."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if src_sr == dst_sr or audio.size == 0:
        return audio
    ratio = dst_sr / float(src_sr)
    new_len = max(1, int(round(audio.size * ratio)))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def trim_silence(
    audio: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    threshold_db: float = -50.0,
    pad_ms: int = 22,
    fade_ms: int = 5,
) -> np.ndarray:
    """Trim dead leading/trailing silence while protecting soft consonant onsets (/l/, /h/, breaths)."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio

    thresh = 10.0 ** (threshold_db / 20.0)
    active = np.flatnonzero(np.abs(audio) > thresh)
    if active.size == 0:
        return np.zeros(0, dtype=np.float32)

    pad = int(sample_rate * pad_ms / 1000.0)
    start = max(0, int(active[0]) - pad)
    end = min(audio.size, int(active[-1]) + 1 + pad)
    trimmed = audio[start:end].copy()
    return apply_edge_fade(trimmed, sample_rate=sample_rate, fade_ms=fade_ms)


def apply_edge_fade(
    audio: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    fade_ms: int = 5,
) -> np.ndarray:
    """Apply a short cosine fade-in/out to prevent clicks at clip joins."""
    if audio.size == 0:
        return audio
    fade_samples = min(audio.size // 2, int(sample_rate * fade_ms / 1000.0))
    if fade_samples <= 1:
        return audio
    out = audio.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)))
    out[:fade_samples] *= ramp
    out[-fade_samples:] *= ramp[::-1]
    return out


def normalize_speech(
    audio: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    target_rms_db: float = -19.0,
    max_gain_db: float = 14.0,
    peak_ceiling: float = 0.91,
    pad_ms: int = 22,
    fade_ms: int = 5,
) -> np.ndarray:
    """Normalize active speech RMS for consistent speaker playback with soft peak limiting."""
    audio = trim_silence(audio, sample_rate=sample_rate, pad_ms=pad_ms, fade_ms=fade_ms)
    if audio.size == 0:
        return audio

    # Remove tiny DC offset before measuring RMS.
    audio = audio - float(np.mean(audio))
    gate = 10.0 ** (-42.0 / 20.0)
    active_samples = audio[np.abs(audio) > gate]
    if active_samples.size == 0:
        active_samples = audio

    rms = float(np.sqrt(np.mean(np.square(active_samples)) + 1e-12))
    target_rms = 10.0 ** (target_rms_db / 20.0)
    max_gain = 10.0 ** (max_gain_db / 20.0)
    gain = min(max_gain, target_rms / max(rms, 1e-6))

    scaled = audio * np.float32(gain)
    # Soft tanh ceiling prevents harsh clipping on plosives.
    peak = float(np.max(np.abs(scaled)))
    if peak > peak_ceiling:
        scaled = np.tanh(scaled / peak_ceiling) * peak_ceiling
    return scaled.astype(np.float32)


def make_silence(duration_ms: int, sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    if duration_ms <= 0:
        return np.zeros(0, dtype=np.float32)
    samples = int(round(sample_rate * duration_ms / 1000.0))
    return np.zeros(samples, dtype=np.float32)


def concat_smooth(
    parts: list[np.ndarray],
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    crossfade_ms: int = 5,
) -> np.ndarray:
    """Concatenate audio buffers into one pre-allocated array with 5ms overlap-add on abutting clips."""
    non_empty = [np.asarray(p, dtype=np.float32).reshape(-1) for p in parts if p is not None and p.size > 0]
    if not non_empty:
        return np.zeros(0, dtype=np.float32)
    if len(non_empty) == 1:
        return non_empty[0].copy()

    xfade = max(0, int(round(sample_rate * crossfade_ms / 1000.0)))
    if xfade <= 1:
        total = sum(p.size for p in non_empty)
        out = np.empty(total, dtype=np.float32)
        pos = 0
        for p in non_empty:
            out[pos : pos + p.size] = p
            pos += p.size
        return out

    # Pre-detect which boundaries actually crossfade so we allocate the exact final buffer once.
    xfade_flags: list[bool] = [False] * len(non_empty)
    total = non_empty[0].size
    prev_len = non_empty[0].size
    for i in range(1, len(non_empty)):
        prev = non_empty[i - 1]
        nxt = non_empty[i]
        can_xfade = (
            prev_len >= xfade * 2
            and nxt.size >= xfade * 2
            and float(np.max(np.abs(prev[-xfade:]))) > 1e-4
            and float(np.max(np.abs(nxt[:xfade]))) > 1e-4
        )
        xfade_flags[i] = can_xfade
        if can_xfade:
            total += nxt.size - xfade
            prev_len = nxt.size - xfade
        else:
            total += nxt.size
            prev_len = nxt.size

    out = np.empty(total, dtype=np.float32)
    first = non_empty[0]
    out[: first.size] = first
    cursor = first.size

    ramp_up = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
    ramp_dn = np.float32(1.0) - ramp_up

    for i in range(1, len(non_empty)):
        nxt = non_empty[i]
        if xfade_flags[i]:
            out[cursor - xfade : cursor] = out[cursor - xfade : cursor] * ramp_dn + nxt[:xfade] * ramp_up
            tail_len = nxt.size - xfade
            out[cursor : cursor + tail_len] = nxt[xfade:]
            cursor += tail_len
        else:
            out[cursor : cursor + nxt.size] = nxt
            cursor += nxt.size
    return out


def make_chime(sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Generate a warm, unobtrusive two-note sine cue for section transitions."""
    t1 = np.linspace(0.0, 0.14, int(sample_rate * 0.14), endpoint=False, dtype=np.float32)
    t2 = np.linspace(0.0, 0.22, int(sample_rate * 0.22), endpoint=False, dtype=np.float32)

    note1 = (
        0.65 * np.sin(2.0 * np.pi * 523.25 * t1)
        + 0.20 * np.sin(2.0 * np.pi * 1046.5 * t1)
    ) * np.exp(-14.0 * t1)
    note2 = (
        0.65 * np.sin(2.0 * np.pi * 659.25 * t2)
        + 0.18 * np.sin(2.0 * np.pi * 1318.5 * t2)
    ) * np.exp(-10.0 * t2)

    gap = make_silence(45, sample_rate=sample_rate)
    chime = np.concatenate([note1, gap, note2]).astype(np.float32)
    chime *= np.float32(0.14)  # subtle, never louder than speech
    return apply_edge_fade(chime, sample_rate=sample_rate, fade_ms=6)


def resolve_ffmpeg() -> str:
    """Locate bundled imageio-ffmpeg binary (falling back to system ffmpeg on PATH)."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return "ffmpeg"


def write_mp3(
    audio: np.ndarray,
    target_path: Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    bitrate: str = "192k",
    title: str = "Untitled",
    album: str = "Perenna",
    chapters: list[ChapterMark] | None = None,
    master: bool = True,
) -> WriteResult:
    """Encode float32 PCM to MP3, tag ID3v2.3 chapters, and swap atomically."""
    target_path = target_path.expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")

    pcm = np.asarray(audio, dtype=np.float32).reshape(-1)
    if pcm.size == 0:
        pcm = make_silence(250, sample_rate=sample_rate)

    ffmpeg_exe = resolve_ffmpeg()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
    ]
    if master:
        cmd.extend(["-af", STUDIO_MASTER_AF])
    cmd.extend(
        [
            "-codec:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            "-f",
            "mp3",
            str(tmp_path),
        ]
    )
    # Stream 1 MB float32 chunks into ffmpeg stdin instead of duplicating the entire track via .tobytes().
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    stderr_chunks: list[bytes] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        try:
            stderr_chunks.append(proc.stderr.read())
        except Exception:
            pass

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()
    chunk_samples = 262_144  # 1 MiB of float32 PCM per write
    try:
        assert proc.stdin is not None
        for offset in range(0, pcm.size, chunk_samples):
            block = np.clip(pcm[offset : offset + chunk_samples], -1.0, 1.0).astype("<f4", copy=False)
            try:
                proc.stdin.write(block.tobytes())
            except BrokenPipeError:
                break
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        proc.wait()
        err_thread.join(timeout=5.0)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        tmp_path.unlink(missing_ok=True)
        raise

    if proc.returncode != 0:
        tmp_path.unlink(missing_ok=True)
        err = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg MP3 encoding failed: {err}")

    duration_seconds = pcm.size / float(sample_rate)
    chapter_list = chapters or []
    _write_id3_tags(tmp_path, title=title, album=album, chapters=chapter_list)

    final_path, locked_fallback = atomic_replace_with_fallback(tmp_path, target_path)
    return WriteResult(
        output_path=final_path,
        duration_seconds=duration_seconds,
        chapters=chapter_list,
        locked_fallback=locked_fallback,
        requested_path=target_path if locked_fallback else None,
    )


def _write_id3_tags(
    mp3_path: Path,
    *,
    title: str,
    album: str,
    chapters: list[ChapterMark],
) -> None:
    from mutagen.id3 import CHAP, CTOC, CTOCFlags, ID3, TALB, TIT2, TPE1

    try:
        tags = ID3(mp3_path)
    except Exception:
        tags = ID3()

    tags.add(TIT2(encoding=3, text=[title]))
    tags.add(TPE1(encoding=3, text=["Perenna"]))
    tags.add(TALB(encoding=3, text=[album]))

    if chapters:
        child_ids: list[str] = []
        for idx, ch in enumerate(chapters, start=1):
            eid = f"chp{idx:03d}"
            child_ids.append(eid)
            tags.add(
                CHAP(
                    element_id=eid,
                    start_time=max(0, int(ch.start_ms)),
                    end_time=max(int(ch.start_ms) + 1, int(ch.end_ms)),
                    sub_frames=[TIT2(encoding=3, text=[ch.title])],
                )
            )
        tags.add(
            CTOC(
                element_id="toc",
                flags=CTOCFlags.TOP_LEVEL | CTOCFlags.ORDERED,
                child_element_ids=child_ids,
                sub_frames=[TIT2(encoding=3, text=["Chapters"])],
            )
        )

    tags.save(mp3_path, v2_version=3)


def atomic_replace_with_fallback(
    tmp_path: Path,
    target_path: Path,
    *,
    retries: int = 5,
    delay_seconds: float = 0.15,
) -> tuple[Path, bool]:
    """Replace target atomically; on Windows player lock, fall back to `<stem>.latest.mp3`."""
    for attempt in range(retries):
        try:
            os.replace(tmp_path, target_path)
            return target_path, False
        except PermissionError:
            if attempt + 1 < retries:
                time.sleep(delay_seconds * (attempt + 1))

    fallback = target_path.with_name(f"{target_path.stem}.latest{target_path.suffix}")
    try:
        os.replace(tmp_path, fallback)
        return fallback, True
    except PermissionError:
        ts_fallback = target_path.with_name(
            f"{target_path.stem}.{int(time.time())}{target_path.suffix}"
        )
        os.replace(tmp_path, ts_fallback)
        return ts_fallback, True


def slugify_filename(text: str, max_len: int = 48) -> str:
    """Make a clean filesystem-safe slug for `--split` track names."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    if not slug:
        slug = "section"
    return slug[:max_len].rstrip("-")


def write_m3u_playlist(playlist_path: Path, tracks: list[tuple[str, float, Path]]) -> Path:
    """Write an extended `.m3u` playlist referencing split tracks by relative filename."""
    lines = ["#EXTM3U"]
    for title, duration, track_path in tracks:
        lines.append(f"#EXTINF:{int(round(duration))},{title}")
        lines.append(track_path.name)
    playlist_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return playlist_path
