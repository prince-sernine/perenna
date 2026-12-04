"""Regression tests for v1.0.1 memory/ORT hardening, clean cue scoping, IPA/pronounce fixes, and pipeline guardrails."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from perenna.audio import ChapterMark, concat_smooth, write_mp3
from perenna.backends import BackendPool, SynthesisRequest, SynthesisResult
from perenna.backends.kokoro import (
    KOKORO_STYLE_DIM,
    KOKORO_STYLE_LEN,
    KokoroBackend,
    _phonemize_segment_with_ipa,
    _phonemize_text,
)
from perenna.config import RenderConfig, resolve_mood
from perenna.hardware import NvidiaGpuInfo, detect_nvidia_gpu
from perenna.parser import chunk_text, parse_text
from perenna.pipeline import render_file
from perenna.pronounce import normalize_for_speech


class _RecordingSessionOptions:
    def __init__(self) -> None:
        self.log_severity_level = 2
        self.graph_optimization_level = None
        self.enable_mem_pattern = True
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0
        self.config_entries: dict[str, str] = {}

    def add_session_config_entry(self, key: str, value: str) -> None:
        self.config_entries[key] = value


class _RecordingORT:
    class GraphOptimizationLevel:
        ORT_ENABLE_ALL = 99

    def __init__(self, available: list[str]) -> None:
        self._available = available
        self.calls: list[dict] = []

    def SessionOptions(self) -> _RecordingSessionOptions:
        return _RecordingSessionOptions()

    def set_default_logger_severity(self, _level: int) -> None:
        pass

    def get_available_providers(self) -> list[str]:
        return list(self._available)

    def InferenceSession(self, model_path: str, sess_options=None, providers=None, provider_options=None):
        self.calls.append(
            {
                "model_path": model_path,
                "sess_options": sess_options,
                "providers": list(providers or []),
                "provider_options": list(provider_options or []),
            }
        )
        active = list(providers or [])
        return mock.Mock(get_providers=mock.Mock(return_value=active))


def test_ort_session_options_slim_cuda_and_disable_mem_pattern(tmp_path: Path) -> None:
    fake_ort = _RecordingORT(["CUDAExecutionProvider", "CPUExecutionProvider"])
    with mock.patch.dict("sys.modules", {"onnxruntime": fake_ort}):
        b_gpu = KokoroBackend(tmp_path, device="gpu")
        b_gpu._create_ort_session(tmp_path / "m.onnx", intra_op_threads=4)
        gpu_call = fake_ort.calls[-1]
        so = gpu_call["sess_options"]
        assert so.enable_mem_pattern is False
        assert so.intra_op_num_threads == 1
        assert so.config_entries["session.intra_op.allow_spinning"] == "0"
        assert so.config_entries["session.inter_op.allow_spinning"] == "0"
        assert gpu_call["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
        cuda_opts = gpu_call["provider_options"][0]
        assert cuda_opts["cudnn_conv_algo_search"] == "HEURISTIC"
        assert cuda_opts["cudnn_conv_use_max_workspace"] == "0"
        assert cuda_opts["arena_extend_strategy"] == "kSameAsRequested"

        b_cpu = KokoroBackend(tmp_path, device="cpu")
        b_cpu._create_ort_session(tmp_path / "m.onnx", intra_op_threads=3)
        cpu_call = fake_ort.calls[-1]
        assert cpu_call["sess_options"].enable_mem_pattern is False
        assert cpu_call["sess_options"].intra_op_num_threads == 3
        assert cpu_call["providers"] == ["CPUExecutionProvider"]
        assert cpu_call["provider_options"] == [{"arena_extend_strategy": "kSameAsRequested"}]


def test_free_vram_detection_and_worker_gating(tmp_path: Path) -> None:
    smi_5col = "NVIDIA GeForce GTX 1060, 6.1, 582.66, 6144, 4920\n"
    fake_proc = subprocess.CompletedProcess(["nvidia-smi"], 0, stdout=smi_5col, stderr="")
    with (
        mock.patch("perenna.hardware.shutil.which", return_value="nvidia-smi"),
        mock.patch("perenna.hardware.subprocess.run", return_value=fake_proc),
    ):
        gpu = detect_nvidia_gpu()
    assert gpu is not None
    assert gpu.vram_mib == 6144
    assert gpu.free_vram_mib == 4920

    b_gpu = KokoroBackend(tmp_path, device="gpu")
    b_gpu.active_provider = "CUDAExecutionProvider"
    # Plenty of free VRAM -> 2 workers.
    with mock.patch("perenna.backends.kokoro.detect_nvidia_gpu", return_value=gpu):
        assert b_gpu.recommended_workers(12, requested=0) == 2

    # Busy desktop holding 3 GB VRAM -> auto-drops to 1 worker to avoid WDDM shared-RAM spill.
    busy_gpu = NvidiaGpuInfo("NVIDIA GeForce GTX 1060", 6, 1, "582.66", 6144, free_vram_mib=2900)
    with mock.patch("perenna.backends.kokoro.detect_nvidia_gpu", return_value=busy_gpu):
        assert b_gpu.recommended_workers(12, requested=0) == 1

    # Legacy 5-arg NvidiaGpuInfo (free_vram_mib=0) stays backward-compatible.
    mock_gpu = NvidiaGpuInfo("NVIDIA GeForce GTX 1060", 6, 1, "582.66", 6144)
    with mock.patch("perenna.backends.kokoro.detect_nvidia_gpu", return_value=mock_gpu):
        assert b_gpu.recommended_workers(12, requested=0) == 2


def test_style_and_slerp_cache_reuses_vectors_and_closes_voices_handles(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    raw_vecs = {
        "am_onyx": rng.standard_normal((KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM)).astype(np.float32),
        "af_heart": rng.standard_normal((KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM)).astype(np.float32),
        "am_michael": rng.standard_normal((KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM)).astype(np.float32),
    }
    closed = {"flag": False}

    class _FakeVoices:
        def close(self) -> None:
            closed["flag"] = True

    class _CountingKokoro:
        def __init__(self) -> None:
            self.voices = _FakeVoices()
            self.get_calls = 0

        def get_voices(self) -> list[str]:
            return list(raw_vecs.keys())

        def get_voice_style(self, name: str) -> np.ndarray:
            self.get_calls += 1
            return raw_vecs[name]

    fake = _CountingKokoro()
    backend = KokoroBackend(tmp_path, device="cpu")
    backend._workers.append(fake)
    backend._kokoro = fake

    mood = resolve_mood("grounded")
    v1, lang1 = backend._resolve_voice_and_lang(
        fake,
        "0.7*am_onyx+0.3*am_michael@0.4*af_heart",
        mood_profile=mood,
        blend_moods=True,
        shift_pitch=False,
        pitch=-0.3,
    )
    calls_after_first = fake.get_calls
    v2, lang2 = backend._resolve_voice_and_lang(
        fake,
        "0.7*am_onyx+0.3*am_michael@0.4*af_heart",
        mood_profile=mood,
        blend_moods=True,
        shift_pitch=False,
        pitch=-0.3,
    )
    assert lang1 == lang2 == "en-us"
    assert fake.get_calls == calls_after_first  # 100% cache hit on repeated chunks
    assert np.array_equal(v1, v2)
    assert not v1.flags.writeable

    backend.close()
    assert closed["flag"] is True
    assert not backend._style_cache
    assert not backend._resolved_style_cache


def test_zero_copy_concat_smooth_and_streaming_write_mp3(tmp_path: Path) -> None:
    sr = 24000
    t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    a = 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    b = 0.25 * np.sin(2.0 * np.pi * 330.0 * t).astype(np.float32)
    gap = np.zeros(int(sr * 0.1), dtype=np.float32)
    c = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    joined = concat_smooth([a, b, gap, c], sample_rate=sr, crossfade_ms=5)
    xfade = int(round(sr * 5 / 1000.0))
    # Active->active crossfades (-xfade); silence->active does not crossfade.
    assert joined.size == a.size + b.size - xfade + gap.size + c.size
    ramp_up = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
    expected_blend = a[-xfade:] * (1.0 - ramp_up) + b[:xfade] * ramp_up
    assert np.allclose(joined[a.size - xfade : a.size], expected_blend, atol=1e-6)

    out_mp3 = tmp_path / "streamed.mp3"
    res = write_mp3(
        joined,
        out_mp3,
        sample_rate=sr,
        title="Streamed Test",
        chapters=[ChapterMark("Ch 1", 0, int(joined.size * 1000 / sr))],
        master=True,
    )
    assert res.output_path.exists()
    assert res.output_path.stat().st_size > 1000


def test_parser_clean_speaker_beats_h1_pitch_trailing_pause_and_ipa_chunking() -> None:
    md = """---
mode: narrator
speed: 1.0
---

<!-- voice: am_onyx | mood: hushed | pitch: -0.6 | speed: 0.92 -->
# Opening Title

Dark line with lowered pitch.

<!-- voice: af_heart -->
Fresh speaker starts with clean defaults.

<!-- mood: story | speed: 0.95 -->
Standalone mood keeps active voice.

<!-- /pitch -->
<!-- /speed -->
Back to base speed on active voice.

End with pause [mood: deadpan] line. [/mood] [pause: 1.5s]

Inline resets [speed: 1.15] fast [speed: reset] normal [mood: none] plain.

In ==March 2==, 2026 we shipped.
"""
    script = parse_text(md, RenderConfig())
    segs = script.segments

    # H1 inherits block-level pitch.
    assert segs[0].text == "Opening Title"
    assert segs[0].pitch == pytest.approx(-0.6)

    # Switching `<!-- voice: af_heart -->` starts a clean speaker beat (zero pitch/mood/speed leak).
    fresh = next(s for s in segs if "Fresh speaker" in s.text)
    assert fresh.voice_override == "af_heart"
    assert fresh.pitch == 0.0
    assert fresh.mood == ""
    assert fresh.speed == pytest.approx(1.0)

    # Standalone `<!-- mood: story | speed: 0.95 -->` preserves active voice.
    standalone = next(s for s in segs if "Standalone mood" in s.text)
    assert standalone.voice_override == "af_heart"
    assert standalone.mood == "story"
    assert standalone.speed == pytest.approx(0.95)

    # `<!-- /speed -->` resets speed back to config default.
    reset_spd = next(s for s in segs if "Back to base speed" in s.text)
    assert reset_spd.speed == pytest.approx(1.0)

    # Trailing `[pause: 1.5s]` after `[/mood]` is preserved on the preceding segment.
    p_seg = next(s for s in segs if s.text == "line.")
    assert p_seg.pause_after_ms == 1500
    assert p_seg.explicit_pause_after is True

    # Inline `[speed: reset]` and `[mood: none]` work cleanly.
    norm_seg = next(s for s in segs if s.text == "normal")
    assert norm_seg.speed == pytest.approx(1.0)
    plain_seg = next(s for s in segs if s.text == "plain.")
    assert plain_seg.mood == ""

    # Context-sensitive normalized `==March 2==, 2026` keeps its stress term matched.
    date_seg = next(s for s in segs if "March second" in s.text)
    assert date_seg.stress_terms == ("March second",)

    # `chunk_text` never slices a multi-word inline `[word here](/IPA/)` atom across chunks.
    long_ipa = "Wearing a custom [Margiela silk shirt](/mɑːɹdʒˈɛlə sˈɪlk ʃˈɜːɹt/) through the late rainstorm tonight."
    chunks = chunk_text(long_ipa, max_chars=45)
    assert any("[Margiela silk shirt](/mɑːɹdʒˈɛlə sˈɪlk ʃˈɜːɹt/)" in c for c in chunks)


def test_pronounce_protects_inline_ipa_supports_partial_ipa_and_common_slash_units() -> None:
    # Existing `[Margiela](/.../)` must NEVER be double-wrapped.
    out = normalize_for_speech(
        "Wearing [Margiela](/mɑːɹdʒˈɛlə/) and running A/B I/O tests 24/7 in 2.5s or 100MS.",
        overrides={"Margiela": "/mɑːɹdʒˈɛlə/", "prince-sernine": "prince /sɛɹnˈiːn/"},
    )
    assert "[[" not in out
    assert "[Margiela](/mɑːɹdʒˈɛlə/)" in out
    assert "[A B](/ˌeɪ bˈiː/)" in out
    assert "[I O](/ˌaɪ ˈoʊ/)" in out
    assert "twenty-four seven" in out
    assert "2.5 seconds" in out
    assert "100 milliseconds" in out

    partial = normalize_for_speech(
        "Built by prince-sernine.",
        overrides={"prince-sernine": "prince /sɛɹnˈiːn/"},
    )
    assert "prince [prince-sernine](/sɛɹnˈiːn/)" in partial


def test_kokoro_ipa_normalizes_ascii_g_joins_punctuation_and_preserves_stressed_ipa() -> None:
    class _StubTokenizer:
        def phonemize(self, text: str, lang: str = "en-us") -> str:
            mapping = {
                "Check": "tʃˈɛk",
                "please.": "plˈiːz.",
                "Wear": "wˈɛɹ",
                "now": "naʊ",
            }
            return " ".join(mapping.get(w, w) for w in text.split())

    tok = _StubTokenizer()
    # ASCII `g` becomes Kokoro IPA `ɡ` (U+0261), and comma joins cleanly without a stray space.
    ph = _phonemize_segment_with_ipa(tok, "Check [rag](/ɹæg/), please.", "en-us")
    assert "\u0261" in ph
    assert "g" not in ph
    assert "/ɹæg/" not in ph
    assert ph == "tʃˈɛk ɹæ\u0261, plˈiːz."

    # Stress inside `==...==` must NOT mutate explicit `/IPA/`, while stressing adjacent words.
    ph_stressed = _phonemize_text(
        tok,
        "Wear [Margiela](/mɑːɹdʒˈɛlə/) now",
        lang="en-us",
        stress_terms=("[Margiela](/mɑːɹdʒˈɛlə/) now",),
    )
    assert "mɑːɹdʒˈɛlə" in ph_stressed
    assert "mɑːɹdʒˈɛːlə" not in ph_stressed


def test_upfront_cast_validation_and_qwen_microbatch_fallback(tmp_path: Path) -> None:
    bad_cast_md = tmp_path / "bad_cast.md"
    bad_cast_md.write_text(
        "---\ncast:\n  hero: totally_fake_voice\n---\n\n<!-- voice: hero -->\nHello world.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid cast 'hero'"):
        render_file(bad_cast_md, RenderConfig(cache_dir=tmp_path / "cache", strict_voices=True))

    # Non-strict mode warns upfront and falls back cleanly instead of crashing mid-render.
    notices: list[str] = []

    class _StubKokoro:
        name = "kokoro"
        model_id = "stub-k"

        def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
            return SynthesisResult(audio=np.full(2400, 0.1, dtype=np.float32), sample_rate=24000)

        def close(self) -> None:
            pass

    class _FailingBatchQwen:
        name = "qwen"
        model_id = "stub-q"

        def recommended_batch_size(self) -> int:
            return 2

        def synthesize_batch(self, reqs: list[SynthesisRequest]) -> list[SynthesisResult]:
            raise RuntimeError("simulated CUDA OOM in Qwen batch")

        def close(self) -> None:
            pass

    pool = BackendPool(RenderConfig(cache_dir=tmp_path / "cache"))
    pool._backends["kokoro"] = _StubKokoro()
    pool._backends["qwen"] = _FailingBatchQwen()

    stats = render_file(
        bad_cast_md,
        RenderConfig(cache_dir=tmp_path / "cache", strict_voices=False),
        output_path=tmp_path / "out.mp3",
        pool=pool,
        on_status=notices.append,
    )
    assert stats.output.output_path.exists()
    assert any("cast 'hero: totally_fake_voice'" in m for m in notices)

    # Qwen micro-batch failure falls back to Kokoro cleanly when strict_engine=False.
    qwen_md = tmp_path / "qwen_batch.md"
    qwen_md.write_text(
        "<!-- engine: qwen -->\nFirst sentence.\n\nSecond sentence.\n",
        encoding="utf-8",
    )
    notices2: list[str] = []
    with mock.patch.object(pool, "is_qwen_available", return_value=True):
        stats2 = render_file(
            qwen_md,
            RenderConfig(cache_dir=tmp_path / "cache2", strict_engine=False),
            output_path=tmp_path / "out_qwen.mp3",
            pool=pool,
            on_status=notices2.append,
        )
    assert stats2.output.output_path.exists()
    assert any("Qwen3-TTS batch failed" in m for m in notices2)
