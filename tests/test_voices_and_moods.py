"""Tests for semantic voice triggers, frontmatter cast, mood contrast, --dynamic, and previews."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from mutagen.id3 import ID3

from perenna.backends import BackendPool, SynthesisRequest, SynthesisResult
from perenna.backends.qwen import build_qwen_instruct
from perenna.config import RenderConfig, infer_voice_gender, resolve_mood
from perenna.parser import _merge_frontmatter, parse_text
from perenna.preview import generate_audition_reel, preview_single_voice


class _StubBackend:
    name = "kokoro"
    model_id = "stub-v1"

    def __init__(self) -> None:
        self.requests: list[SynthesisRequest] = []

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self.requests.append(request)
        sr = 24000
        t = np.linspace(0.0, 0.22, int(sr * 0.22), endpoint=False, dtype=np.float32)
        audio = 0.2 * np.sin(2.0 * np.pi * 260.0 * t).astype(np.float32)
        return SynthesisResult(audio=audio, sample_rate=sr)

    def list_voices(self) -> list[str]:
        return ["am_michael", "af_heart", "bm_george", "bf_emma"]

    def close(self) -> None:
        pass


def test_semantic_voice_triggers_and_frontmatter_cast() -> None:
    md = """---
mode: qa
cast:
  host: bf_emma
  skeptic: bm_george
---

<!-- voice: skeptic | mood: skeptical -->
### 1. Does this scale under bursty load?

<!-- voice: female | mood: punchy -->
> Yes, backpressure bounds memory before latency spikes.

<!-- voice: host -->
### 2. What if a downstream stalls?

<!-- voice: male -->
> Circuit breakers trip fast and shed load cleanly.
"""
    cfg = RenderConfig(flow=False)
    script = parse_text(md, cfg)
    eff = _merge_frontmatter(cfg, script.frontmatter)

    q1 = next(s for s in script.segments if s.chapter_title == "1. Does this scale under bursty load?")
    assert eff.resolve_voice("kokoro", q1.role, q1.voice_override) == "bm_george"
    assert q1.mood == "skeptical"

    # With default flow=True, lower-tier cast/triggers auto-graft cleanly (register-locked SLERP by default).
    eff_flow = _merge_frontmatter(RenderConfig(), script.frontmatter)
    assert eff_flow.resolve_voice("kokoro", q1.role, q1.voice_override) == "bm_george@0.35*bf_emma+0.12*af_heart"

    a1 = next(s for s in script.segments if "backpressure bounds memory" in s.text)
    assert eff.resolve_voice("kokoro", a1.role, a1.voice_override) == "af_heart"
    assert eff.resolve_voice("qwen", a1.role, a1.voice_override) == "Serena"
    assert a1.mood == "punchy"

    q2 = next(s for s in script.segments if s.chapter_title == "2. What if a downstream stalls?")
    assert eff.resolve_voice("kokoro", q2.role, q2.voice_override) == "bf_emma"

    a2 = next(s for s in script.segments if "Circuit breakers" in s.text)
    assert eff.resolve_voice("kokoro", a2.role, a2.voice_override) == "am_michael"
    assert eff.resolve_voice("qwen", a2.role, a2.voice_override) == "Ryan"


def test_same_voice_auto_contrast_and_dynamic_rotation() -> None:
    md = """### 1. Question one?

> Answer one.

### 2. Question two?

> Answer two.

### 3. Question three?

> Answer three.
"""
    # Default: same voice forced for both Q and A still gets curious vs grounded mood contrast.
    cfg = RenderConfig(q_voice="am_michael", a_voice="am_michael", dynamic=False)
    script = parse_text(md, cfg)
    qs = [s for s in script.segments if s.role == "interviewer"]
    ans = [s for s in script.segments if s.role == "candidate"]
    assert all(q.mood == "curious" for q in qs)
    assert all(a.mood == "grounded" for a in ans)

    # Dynamic: answers rotate across distinct subtle moods.
    dyn_cfg = RenderConfig(q_voice="am_michael", a_voice="am_michael", dynamic=True)
    dyn_script = parse_text(md, dyn_cfg)
    dyn_ans_moods = [s.mood for s in dyn_script.segments if s.role == "candidate"]
    assert dyn_ans_moods == ["grounded", "story", "punchy"]


def test_qwen_instruct_and_gender_inference() -> None:
    instruct = build_qwen_instruct("slightly amused", 0.92, ("exact proof",), mood="skeptical")
    assert "skeptical" in instruct.lower()
    assert "slightly amused" in instruct
    assert "exact proof" in instruct
    assert "slower" in instruct.lower()

    assert infer_voice_gender("af_heart") == "female"
    assert infer_voice_gender("bf_emma") == "female"
    assert infer_voice_gender("am_michael") == "male"
    assert infer_voice_gender("Serena") == "female"
    assert infer_voice_gender("Ryan") == "male"
    assert resolve_mood("dry") is not None and resolve_mood("dry").name == "deadpan"


def test_preview_single_and_audition_reel_cached(tmp_path: Path) -> None:
    cfg = RenderConfig(cache_dir=tmp_path / "cache")
    stub = _StubBackend()
    pool = BackendPool(cfg)
    pool.register("kokoro", stub)

    single = preview_single_voice("female", cfg, mood="deadpan", pool=pool)
    assert single.voice_id == "af_heart"
    assert single.mp3_path.exists()
    assert single.cached is False

    single_again = preview_single_voice("female", cfg, mood="deadpan", pool=pool)
    assert single_again.cached is True

    reel = generate_audition_reel(cfg, show_all=False, pool=pool)
    assert reel.reel_path.exists()
    assert len(reel.items) == 10
    assert all(item.mp3_path.exists() for item in reel.items)

    tags = ID3(reel.reel_path)
    assert len(tags.getall("CHAP")) == 10
