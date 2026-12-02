"""Tests for loudness normalization, chime synthesis, MP3 ID3 chapters, and lock fallback."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
from mutagen.id3 import ID3

from perenna.audio import (
    ChapterMark,
    atomic_replace_with_fallback,
    make_chime,
    normalize_speech,
    write_mp3,
)


def test_normalize_speech_evens_loudness_and_caps_peaks() -> None:
    sr = 24000
    t = np.linspace(0.0, 0.4, int(sr * 0.4), endpoint=False, dtype=np.float32)
    quiet = 0.02 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    loud = 0.85 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)

    norm_q = normalize_speech(quiet, sample_rate=sr)
    norm_l = normalize_speech(loud, sample_rate=sr)

    rms_q = float(np.sqrt(np.mean(norm_q**2)))
    rms_l = float(np.sqrt(np.mean(norm_l**2)))
    assert abs(rms_q - rms_l) < 0.06
    assert float(np.max(np.abs(norm_l))) <= 0.90


def test_make_chime_is_nonempty_and_subtle() -> None:
    chime = make_chime(sample_rate=24000)
    assert chime.size > 4000
    assert float(np.max(np.abs(chime))) < 0.25


def test_write_mp3_embeds_id3_chapters(tmp_path: Path) -> None:
    sr = 24000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = 0.15 * np.sin(2.0 * np.pi * 330.0 * t).astype(np.float32)
    chapters = [
        ChapterMark(title="Question 1", start_ms=0, end_ms=500),
        ChapterMark(title="Question 2", start_ms=500, end_ms=1000),
    ]
    out_file = tmp_path / "study.mp3"
    res = write_mp3(tone, out_file, sample_rate=sr, title="Study Deck", album="Prep", chapters=chapters)

    assert res.output_path == out_file
    assert out_file.exists() and out_file.stat().st_size > 1000
    assert not res.locked_fallback

    tags = ID3(out_file)
    assert str(tags["TIT2"]) == "Study Deck"
    chap_frames = tags.getall("CHAP")
    assert len(chap_frames) == 2
    assert str(chap_frames[0].sub_frames["TIT2"]) == "Question 1"
    assert str(chap_frames[1].sub_frames["TIT2"]) == "Question 2"


def test_atomic_replace_falls_back_when_target_locked(tmp_path: Path) -> None:
    tmp_file = tmp_path / ".study.mp3.tmp"
    target = tmp_path / "study.mp3"
    tmp_file.write_bytes(b"new-mp3-data")
    target.write_bytes(b"locked-old-data")

    real_replace = __import__("os").replace

    def flaky_replace(src, dst):
        if Path(dst) == target:
            raise PermissionError("file locked by media player")
        return real_replace(src, dst)

    with mock.patch("perenna.audio.os.replace", side_effect=flaky_replace):
        final_path, fell_back = atomic_replace_with_fallback(tmp_file, target, retries=2, delay_seconds=0.01)

    assert fell_back is True
    assert final_path == tmp_path / "study.latest.mp3"
    assert final_path.read_bytes() == b"new-mp3-data"
