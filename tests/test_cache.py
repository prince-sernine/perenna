"""Tests for SHA-256 content-addressed segment cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from perenna.cache import SegmentCache, compute_segment_key


def test_cache_key_changes_when_any_prosody_field_changes() -> None:
    base = compute_segment_key(
        engine="kokoro",
        model_id="kokoro-v1.0-onnx",
        voice="am_michael",
        speed=1.0,
        tone="",
        language="English",
        stress_terms=(),
        text="Keep systems honest.",
    )
    diff_tone = compute_segment_key(
        engine="kokoro",
        model_id="kokoro-v1.0-onnx",
        voice="am_michael",
        speed=1.0,
        tone="calm, slower",
        language="English",
        stress_terms=(),
        text="Keep systems honest.",
    )
    diff_stress = compute_segment_key(
        engine="kokoro",
        model_id="kokoro-v1.0-onnx",
        voice="am_michael",
        speed=1.0,
        tone="",
        language="English",
        stress_terms=("honest",),
        text="Keep systems honest.",
    )
    assert base != diff_tone
    assert base != diff_stress


def test_cache_roundtrip_stats_and_clear(tmp_path: Path) -> None:
    cache = SegmentCache(tmp_path)
    key = compute_segment_key(
        engine="kokoro",
        model_id="m",
        voice="v",
        speed=1.0,
        tone="",
        language="English",
        stress_terms=(),
        text="Hello world",
    )
    assert cache.get(key) is None

    t = np.linspace(0.0, 0.2, 4800, endpoint=False, dtype=np.float32)
    wave_in = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    cache.put(key, wave_in, 24000)

    loaded = cache.get(key)
    assert loaded is not None
    wave_out, sr = loaded
    assert sr == 24000
    assert wave_out.shape == wave_in.shape
    assert np.max(np.abs(wave_out - wave_in)) < 1e-3

    st = cache.stats()
    assert st.count == 1
    assert st.total_bytes > 0

    removed = cache.clear()
    assert removed == 1
    assert cache.stats().count == 0
