"""Tests for split-half timbre@prosody grafting, prosody-first moods, and safe custom voicepacks."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from perenna.backends.kokoro import (
    KOKORO_STYLE_DIM,
    KOKORO_STYLE_LEN,
    KOKORO_TIMBRE_DIM,
    KokoroBackend,
    _align_stress_spans,
    _split_by_stress_terms,
    load_custom_voice_tensor,
)
from perenna.config import RenderConfig, apply_flow_graft, infer_voice_gender, resolve_mood
from perenna.parser import _merge_frontmatter


class _FakeKokoro:
    def __init__(self) -> None:
        self._voices: dict[str, np.ndarray] = {}
        for idx, name in enumerate(
            ("am_michael", "af_heart", "am_fenrir", "bf_emma", "bm_george", "am_puck", "af_kore")
        ):
            vec = np.zeros((KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM), dtype=np.float32)
            # Distinct constant signature for timbre [:128] vs prosody [128:].
            vec[..., :KOKORO_TIMBRE_DIM] = float(idx + 1)
            vec[..., KOKORO_TIMBRE_DIM:] = float((idx + 1) * 10)
            self._voices[name] = vec

    def get_voice_style(self, name: str) -> np.ndarray:
        return self._voices[name]

    def get_voices(self) -> list[str]:
        return list(self._voices.keys())


def test_split_half_graft_exact_and_weighted(tmp_path: Path) -> None:
    backend = KokoroBackend(tmp_path)
    fake = _FakeKokoro()

    # Bare A@~B (pitch-shift mode): 100% A timbre [:128], 100% raw B prosody [128:].
    vec_full, lang = backend._resolve_voice_and_lang(fake, "am_michael@~af_heart", blend_moods=False)
    assert lang == "en-us"
    assert np.allclose(vec_full[..., :KOKORO_TIMBRE_DIM], 1.0)
    assert np.allclose(vec_full[..., KOKORO_TIMBRE_DIM:], 20.0)

    # Weighted A@~0.5*B: 100% A timbre [:128], 50% A + 50% B raw prosody [128:].
    vec_half, lang_uk = backend._resolve_voice_and_lang(fake, "bm_george@~0.5*bf_emma", blend_moods=False)
    assert lang_uk == "en-gb"
    assert np.allclose(vec_half[..., :KOKORO_TIMBRE_DIM], 5.0)
    assert np.allclose(vec_half[..., KOKORO_TIMBRE_DIM:], 0.5 * 50.0 + 0.5 * 40.0)

    # Double-blend combo with @~: (timbre blend)@~(prosody blend).
    vec_combo, lang_combo = backend._resolve_voice_and_lang(
        fake, "0.6*am_fenrir+0.4*am_michael@~0.5*af_heart", blend_moods=False
    )
    assert lang_combo == "en-us"
    assert np.allclose(vec_combo[..., :KOKORO_TIMBRE_DIM], 0.6 * 3.0 + 0.4 * 1.0)
    assert np.allclose(vec_combo[..., KOKORO_TIMBRE_DIM:], 0.5 * (0.6 * 30.0 + 0.4 * 10.0) + 0.5 * 20.0)


def test_prosody_first_mood_blending_locks_speaker_timbre(tmp_path: Path) -> None:
    backend = KokoroBackend(tmp_path)
    fake = _FakeKokoro()
    punchy = resolve_mood("punchy")
    assert punchy is not None

    # Base am_michael + punchy mood (with shift_pitch=True on constant synthetic vectors): timbre locked at 1.0.
    vec, lang = backend._resolve_voice_and_lang(
        fake, "am_michael", mood_profile=punchy, blend_moods=True, shift_pitch=True
    )
    assert lang == "en-us"
    assert np.allclose(vec[..., :KOKORO_TIMBRE_DIM], 1.0)
    assert float(vec[0, 0, KOKORO_TIMBRE_DIM]) > 10.0

    # Grafted male voice STILL infers male gender (never pulls female mood partner).
    assert infer_voice_gender("am_michael@0.55*af_heart") == "male"
    assert infer_voice_gender("am_michael@~0.35*af_heart") == "male"
    assert infer_voice_gender("af_heart@0.45*bf_emma") == "female"


def test_flow_semantic_aliases_resolve_for_both_engines() -> None:
    cfg = RenderConfig()
    assert cfg.resolve_voice("kokoro", "narrator", "male-flow") == "am_michael@0.4*af_heart"
    assert cfg.resolve_voice("kokoro", "narrator", "deep-flow") == "am_fenrir@0.4*af_heart"
    assert cfg.resolve_voice("kokoro", "narrator", "uk-male-flow") == "bm_george@0.38*bf_emma"
    assert cfg.resolve_voice("kokoro", "narrator", "female-studio") == "af_heart@0.4*bf_emma"
    assert cfg.resolve_voice("qwen", "narrator", "male-flow") == "Ryan"
    assert cfg.resolve_voice("qwen", "narrator", "female-studio") == "Vivian"


def test_auto_flow_flag_grafts_lower_tiers_and_leaves_top_tiers_untouched() -> None:
    # Top-tier voices (A / A- / B-) stay pure.
    assert apply_flow_graft("af_heart") == "af_heart"
    assert apply_flow_graft("af_bella") == "af_bella"
    assert apply_flow_graft("bf_emma") == "bf_emma"
    assert apply_flow_graft("af_nicole") == "af_nicole"

    # Explicit grafts/blends stay untouched.
    assert apply_flow_graft("am_michael@0.85*af_heart") == "am_michael@0.85*af_heart"
    assert apply_flow_graft("am_onyx@~0.35*af_heart") == "am_onyx@~0.35*af_heart"
    assert apply_flow_graft("0.6*af_heart+0.4*af_bella") == "0.6*af_heart+0.4*af_bella"

    # Character-safe register-locked `--flow` lifts cadence without erasing distinctive vocal grit:
    # am_onyx stays raw by default so its signature ~86 Hz gravel stays pure unless grafted explicitly.
    assert apply_flow_graft("am_michael") == "am_michael@0.4*af_heart"
    assert apply_flow_graft("am_adam") == "am_adam@0.45*af_heart"
    assert apply_flow_graft("am_onyx") == "am_onyx"
    assert apply_flow_graft("bm_lewis") == "bm_lewis@0.3*bf_emma"
    assert apply_flow_graft("bm_george") == "bm_george@0.35*bf_emma+0.12*af_heart"
    assert apply_flow_graft("af_aoede") == "af_aoede@0.42*af_heart"
    assert apply_flow_graft("af_jessica") == "af_jessica@0.5*af_heart"
    assert apply_flow_graft("bf_alice") == "bf_alice@0.35*bf_emma+0.15*af_heart"

    # With shift_pitch=True, emits `@~` for voice discovery on auto-grafted voices:
    assert apply_flow_graft("am_onyx", shift_pitch=True) == "am_onyx"
    assert apply_flow_graft("am_michael", shift_pitch=True) == "am_michael@~0.4*af_heart"

    # RenderConfig(flow=True) applies to Kokoro roles/triggers but never mutates Qwen speakers.
    cfg = RenderConfig(flow=True)
    assert cfg.resolve_voice("kokoro", "candidate") == "am_michael@0.4*af_heart"
    assert cfg.resolve_voice("kokoro", "interviewer") == "bm_george@0.35*bf_emma+0.12*af_heart"
    assert cfg.resolve_voice("kokoro", "narrator", "female") == "af_heart"
    assert cfg.resolve_voice("qwen", "candidate") == "Ryan"

    # Frontmatter `flow: false` disables default flow=True cleanly.
    merged_off = _merge_frontmatter(RenderConfig(flow=True), {"flow": False})
    assert merged_off.flow is False


def test_all_mood_prosody_donors_meet_strict_grade_floor() -> None:
    """Guardrail: never allow Grade C/D/F voices, cross-accent UK leaks on US moods, or heavy weights."""
    from perenna.config import KOKORO_ENGLISH_VOICES, MOOD_PROFILES

    grades = {v.voice_id: v.grade for v in KOKORO_ENGLISH_VOICES}
    accents = {v.voice_id: v.accent for v in KOKORO_ENGLISH_VOICES}
    allowed = {"A", "A-", "B+", "B", "B-", "C+"}

    for prof in MOOD_PROFILES:
        assert prof.kokoro_blend_weight <= 0.40, f"{prof.name} blend weight too heavy"
        for partner in (prof.kokoro_male_blend, prof.kokoro_female_blend, prof.kokoro_fallback_blend):
            if partner is None:
                continue
            assert partner in grades, f"{prof.name} partner {partner} missing from catalog"
            assert grades[partner] in allowed, (
                f"{prof.name} uses low-tier partner {partner} (grade {grades[partner]})"
            )
            assert accents[partner] == "US", (
                f"{prof.name} uses non-US donor {partner} ({accents[partner]}), which corrupts US short-row endings"
            )


def test_safe_zero_pickle_custom_voice_loader(tmp_path: Path) -> None:
    arr = np.full((KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM), 0.42, dtype=np.float32)

    # 1. .npy
    npy_path = tmp_path / "custom_a.npy"
    np.save(npy_path, arr)
    loaded_npy = load_custom_voice_tensor(npy_path)
    assert loaded_npy.shape == (KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM)
    assert np.allclose(loaded_npy, 0.42)

    # 2. .npz (2D shape normalized to 3D)
    npz_path = tmp_path / "custom_b.npz"
    np.savez(npz_path, voice=arr.reshape(KOKORO_STYLE_LEN, KOKORO_STYLE_DIM))
    loaded_npz = load_custom_voice_tensor(npz_path)
    assert loaded_npz.shape == (KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM)

    # 3. Modern PyTorch zip `.pt` loaded purely from raw float32 bytes without pickle.
    pt_path = tmp_path / "custom_c.pt"
    with zipfile.ZipFile(pt_path, "w") as zf:
        zf.writestr("archive/data.pkl", b"not-executed-ever")
        zf.writestr("archive/data/0", arr.astype("<f4").tobytes())
    loaded_pt = load_custom_voice_tensor(pt_path)
    assert loaded_pt.shape == (KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM)
    assert np.allclose(loaded_pt, 0.42)

    # 4. Legacy non-zip raw pickle `.pt` is cleanly rejected (zero RCE).
    bad_pt = tmp_path / "legacy_pickle.pt"
    bad_pt.write_bytes(b"\x80\x04not a zip")
    with pytest.raises(ValueError, match="not a modern PyTorch zip archive"):
        load_custom_voice_tensor(bad_pt)

    # 5. Custom voice folder discovery inside KokoroBackend.
    backend = KokoroBackend(tmp_path)
    np.save(backend.custom_voices_dir / "sernine_custom.npy", arr)
    assert "sernine_custom" in backend.list_custom_voices()
    loaded_from_backend = backend._load_style_vector(_FakeKokoro(), "sernine_custom")
    assert np.allclose(loaded_from_backend, 0.42)


def test_prosody_mood_applies_to_blends_and_multi_donor_grafts_without_touching_timbre(tmp_path: Path) -> None:
    backend = KokoroBackend(tmp_path)
    fake = _FakeKokoro()
    punchy = resolve_mood("punchy")
    assert punchy is not None

    # Multi-donor UK auto-flow graft (`+` on prosody side) must STILL get mood shaping with timbre locked.
    spec_uk = "bm_george@~0.35*bf_emma+0.2*af_heart"
    vec_plain, _ = backend._resolve_voice_and_lang(fake, spec_uk, mood_profile=None, blend_moods=True, shift_pitch=True)
    vec_mood, _ = backend._resolve_voice_and_lang(fake, spec_uk, mood_profile=punchy, blend_moods=True, shift_pitch=True)
    assert np.allclose(vec_mood[..., :KOKORO_TIMBRE_DIM], vec_plain[..., :KOKORO_TIMBRE_DIM])
    assert not np.allclose(vec_mood[..., KOKORO_TIMBRE_DIM:], vec_plain[..., KOKORO_TIMBRE_DIM:])

    # Timbre cocktail + prosody graft (`+` on timbre side) must ALSO get mood shaping with timbre locked.
    spec_mix = "0.7*am_fenrir+0.3*am_michael@~0.4*af_heart"
    mix_plain, _ = backend._resolve_voice_and_lang(fake, spec_mix, mood_profile=None, blend_moods=True, shift_pitch=True)
    mix_mood, _ = backend._resolve_voice_and_lang(fake, spec_mix, mood_profile=punchy, blend_moods=True, shift_pitch=True)
    assert np.allclose(mix_mood[..., :KOKORO_TIMBRE_DIM], mix_plain[..., :KOKORO_TIMBRE_DIM])
    assert not np.allclose(mix_mood[..., KOKORO_TIMBRE_DIM:], mix_plain[..., KOKORO_TIMBRE_DIM:])


def test_stress_clause_alignment_avoids_mid_clause_stalls_and_slow_mo_floor(tmp_path: Path) -> None:
    # Unpunctuated lead-in before stress stays glued into ONE seamless clause.
    s1 = _align_stress_spans(_split_by_stress_terms("and I am not leaving her behind.", ("not leaving her behind",)))
    assert s1 == [("and I am not leaving her behind.", True)]

    # Comma-separated clause splits cleanly AT the comma instead of severing `"and I am"`.
    s2 = _align_stress_spans(
        _split_by_stress_terms(
            "I got one thing right in this life, and I am not leaving her behind.",
            ("not leaving her behind",),
        )
    )
    assert s2 == [
        ("I got one thing right in this life,", False),
        ("and I am not leaving her behind.", True),
    ]

    # Single stressed word inside an unpunctuated clause stays one smooth utterance.
    s3 = _align_stress_spans(_split_by_stress_terms("Sernine built Perenna on G R P C.", ("Perenna",)))
    assert s3 == [("Sernine built Perenna on G R P C.", True)]

    # Full sentence boundaries stay cleanly split into 3 clauses.
    s4 = _align_stress_spans(
        _split_by_stress_terms("First sentence. Never trust raw input. Then we ship.", ("Never trust raw input",))
    )
    assert s4 == [
        ("First sentence.", False),
        ("Never trust raw input.", True),
        ("Then we ship.", False),
    ]

    # Verify _synthesize_with_stress makes 1 call (not 2) for `"and I am ==not leaving her behind==."`
    # and enforces the >= 0.85 speed floor even on deliberate slow base speeds.
    calls: list[tuple[str, float]] = []

    class _RecordingKokoro(_FakeKokoro):
        def create(self, text: str, voice, speed: float, lang: str, is_phonemes: bool = False):
            calls.append((text, speed))
            sr = 24000
            t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
            return 0.2 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32), sr

    backend = KokoroBackend(tmp_path)
    rec = _RecordingKokoro()
    backend._synthesize_with_stress(
        rec,
        "and I am not leaving her behind.",
        "am_michael",
        "en-us",
        0.84,
        ("not leaving her behind",),
    )
    assert len(calls) == 1
    assert calls[0][0] == "and I am not leaving her behind."
    assert calls[0][1] >= 0.85


def test_explicit_inline_pause_is_not_inflated_by_mood_pause_delta() -> None:
    from perenna.parser import parse_text

    md = (
        "<!-- mood: deadpan -->\n"
        "First line. [pause: 0.4s] Second line.\n"
    )
    script = parse_text(md, RenderConfig(mode="narrator"))
    assert len(script.segments) == 2
    assert script.segments[0].pause_after_ms == 400
    assert script.segments[0].explicit_pause_after is True
    assert script.segments[1].explicit_pause_after is False


def test_register_locked_graft_projects_out_pitch_axis_while_preserving_orthogonal_cadence(tmp_path: Path) -> None:
    from perenna.cache import compute_segment_key
    from perenna.personas import validate_voice_spec

    # Build synthetic style tensors where prosody dim 0 is the pure female-minus-male pitch-register axis
    # and prosody dim 1 is an orthogonal cadence/phrasing dimension.
    class _RegisterFakeKokoro:
        def __init__(self) -> None:
            self._voices: dict[str, np.ndarray] = {}
            specs = {
                "am_onyx": (1.0, -5.0, -2.0),
                "am_michael": (2.0, -3.0, 2.0),
                "af_heart": (10.0, 5.0, 6.0),
                "bf_emma": (11.0, 4.0, -6.0),
            }
            for name, (timbre_v, reg_v, cad_v) in specs.items():
                vec = np.zeros((KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM), dtype=np.float32)
                vec[..., :KOKORO_TIMBRE_DIM] = timbre_v
                vec[..., KOKORO_TIMBRE_DIM] = reg_v
                vec[..., KOKORO_TIMBRE_DIM + 1] = cad_v
                self._voices[name] = vec

        def get_voice_style(self, name: str) -> np.ndarray:
            return self._voices[name]

        def get_voices(self) -> list[str]:
            return list(self._voices.keys())

    backend = KokoroBackend(tmp_path)
    fake = _RegisterFakeKokoro()
    axis = backend._get_register_axis(fake)
    assert axis is not None

    onyx = fake.get_voice_style("am_onyx")
    base_reg_proj = float(np.sum(onyx[0, 0, KOKORO_TIMBRE_DIM:] * axis[0, 0]))

    # 1. Default `@` preserves the EXACT register projection while transferring orthogonal cadence (dim 1);
    # `@~` (Pitch-Shift Discovery) intentionally shifts along the register axis!
    locked_vec, _ = backend._resolve_voice_and_lang(fake, "am_onyx@0.6*af_heart", blend_moods=False)
    shifted_vec, _ = backend._resolve_voice_and_lang(fake, "am_onyx@~0.6*af_heart", blend_moods=False)

    locked_reg_proj = float(np.sum(locked_vec[0, 0, KOKORO_TIMBRE_DIM:] * axis[0, 0]))
    shifted_reg_proj = float(np.sum(shifted_vec[0, 0, KOKORO_TIMBRE_DIM:] * axis[0, 0]))

    assert np.isclose(locked_reg_proj, base_reg_proj, atol=1e-4)
    assert abs(shifted_reg_proj - base_reg_proj) > 1.0
    # Timbre [:128] remains 100% locked AND orthogonal cadence moved toward af_heart!
    assert np.allclose(locked_vec[..., :KOKORO_TIMBRE_DIM], 1.0)
    assert float(locked_vec[0, 0, KOKORO_TIMBRE_DIM + 1]) > 1.0

    # 2. Even full 100% `am_onyx@af_heart` AND stacking a female-donor mood (`grounded` -> `af_heart`)
    # keeps the register projection strictly locked by default!
    grounded = resolve_mood("grounded")
    full_locked, _ = backend._resolve_voice_and_lang(
        fake, "am_onyx@af_heart", mood_profile=grounded, blend_moods=True
    )
    full_reg_proj = float(np.sum(full_locked[0, 0, KOKORO_TIMBRE_DIM:] * axis[0, 0]))
    assert np.isclose(full_reg_proj, base_reg_proj, atol=1e-4)

    # 3. Global `shift_pitch=True` unlocks pitch shifting on `@` grafts too, while `@=` keeps lock explicit.
    flag_shifted, _ = backend._resolve_voice_and_lang(
        fake, "am_onyx@0.6*af_heart", mood_profile=grounded, blend_moods=True, shift_pitch=True
    )
    assert abs(float(np.sum(flag_shifted[0, 0, KOKORO_TIMBRE_DIM:] * axis[0, 0])) - base_reg_proj) > 1.0

    explicit_locked, _ = backend._resolve_voice_and_lang(
        fake, "am_onyx@=0.6*af_heart", mood_profile=grounded, blend_moods=True, shift_pitch=True
    )
    assert np.isclose(float(np.sum(explicit_locked[0, 0, KOKORO_TIMBRE_DIM:] * axis[0, 0])), base_reg_proj, atol=1e-4)

    # 4. Validator rejects malformed syntax, accepts `@~` and `@=`, frontmatter `shift_pitch` works, and cache differs.
    assert validate_voice_spec("am_onyx@~0.35*af_heart", engine="kokoro")[0] is True
    assert validate_voice_spec("0.7*am_onyx+0.3*am_fenrir@~0.3*af_heart", engine="kokoro")[0] is True
    assert validate_voice_spec("am_onyx@af_heart@bf_emma", engine="kokoro")[0] is False
    assert validate_voice_spec("am_onyx@", engine="kokoro")[0] is False
    assert validate_voice_spec("bad*am_onyx", engine="kokoro")[0] is False

    merged_sp = _merge_frontmatter(RenderConfig(), {"shift_pitch": True})
    assert merged_sp.shift_pitch is True
    assert merged_sp.resolve_voice("kokoro", "narrator", "am_michael") == "am_michael@~0.4*af_heart"
    assert merged_sp.resolve_voice("kokoro", "narrator", "am_onyx") == "am_onyx"

    # Invented `@~` voices stay register-locked across subsequent calm/deep moods (preventing voice drift).
    invented_plain, _ = backend._resolve_voice_and_lang(fake, "am_onyx@~0.6*af_heart", blend_moods=False)
    invented_grounded, _ = backend._resolve_voice_and_lang(
        fake, "am_onyx@~0.6*af_heart", mood_profile=grounded, blend_moods=True
    )
    inv_plain_reg = float(np.sum(invented_plain[0, 0, KOKORO_TIMBRE_DIM:] * axis[0, 0]))
    inv_grnd_reg = float(np.sum(invented_grounded[0, 0, KOKORO_TIMBRE_DIM:] * axis[0, 0]))
    assert np.isclose(inv_grnd_reg, inv_plain_reg, atol=1e-4)

    k1 = compute_segment_key(
        engine="kokoro", model_id="m", voice="am_onyx@0.6*af_heart", speed=1.0,
        tone="", mood="grounded", blend_moods=True, shift_pitch=False, language="English",
        stress_terms=(), text="hi",
    )
    k2 = compute_segment_key(
        engine="kokoro", model_id="m", voice="am_onyx@0.6*af_heart", speed=1.0,
        tone="", mood="grounded", blend_moods=True, shift_pitch=True, language="English",
        stress_terms=(), text="hi",
    )
    assert k1 != k2

    # 5. Word-boundary stress splitting does NOT split `"do"` inside `"undo"`, and Italian/Portuguese langs infer cleanly.
    from perenna.backends.kokoro import _infer_kokoro_lang

    assert _align_stress_spans(_split_by_stress_terms("We do not undo it.", ("do",))) == [("We do not undo it.", True)]
    assert _infer_kokoro_lang("if_sara") == "it"
    assert _infer_kokoro_lang("pm_alex") == "pt-br"


def test_slerp_preserves_norm_fallback_moods_and_phoneme_stress_ipa(tmp_path: Path) -> None:
    from perenna.backends.kokoro import _graft_prosody_slerp, _phonemize_text

    # 1. Orthogonal 90-degree vectors stay at exact base L2 norm (0% collapse vs 29.3% Euclidean LERP drop).
    base = np.zeros((4, 1, KOKORO_TIMBRE_DIM), dtype=np.float32)
    donor = np.zeros((4, 1, KOKORO_TIMBRE_DIM), dtype=np.float32)
    base[..., 0] = -2.0
    base[..., 1] = 2.0
    donor[..., 0] = 2.0
    donor[..., 2] = 2.0
    axis = np.zeros((4, 1, KOKORO_TIMBRE_DIM), dtype=np.float32)
    axis[..., 0] = 1.0

    locked = _graft_prosody_slerp(base, donor, 0.5, register_axis=axis)
    free = _graft_prosody_slerp(base, donor, 0.5, register_axis=None)
    base_norm = np.linalg.norm(base, axis=-1)
    assert np.allclose(np.linalg.norm(locked, axis=-1), base_norm, atol=1e-4)
    assert np.allclose(np.linalg.norm(free, axis=-1), base_norm, atol=1e-4)
    assert np.allclose(locked[..., 0], -2.0, atol=1e-4)
    assert float(locked[0, 0, 2]) > 1.0

    # 2. Fallback mood donor prevents self-partner no-ops (af_bella + curious/story still shifts [128:]).
    class _DistinctFakeKokoro:
        def __init__(self) -> None:
            self._voices: dict[str, np.ndarray] = {}
            for idx, name in enumerate(("af_bella", "af_heart", "bf_emma", "af_nicole", "af_aoede", "af_kore"), start=1):
                v = np.zeros((KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM), dtype=np.float32)
                v[..., :KOKORO_TIMBRE_DIM] = float(idx)
                v[..., KOKORO_TIMBRE_DIM + idx] = 3.0
                self._voices[name] = v

        def get_voice_style(self, name: str) -> np.ndarray:
            return self._voices[name]

        def get_voices(self) -> list[str]:
            return list(self._voices.keys())

    backend = KokoroBackend(tmp_path)
    dfake = _DistinctFakeKokoro()
    curious = resolve_mood("curious")
    assert curious is not None and curious.kokoro_lock_register is False
    bella_plain = dfake.get_voice_style("af_bella")
    bella_curious, _ = backend._resolve_voice_and_lang(dfake, "af_bella", mood_profile=curious, blend_moods=True)
    assert np.allclose(bella_curious[..., :KOKORO_TIMBRE_DIM], bella_plain[..., :KOKORO_TIMBRE_DIM])
    assert not np.allclose(bella_curious[..., KOKORO_TIMBRE_DIM:], bella_plain[..., KOKORO_TIMBRE_DIM:])

    # 3. Phoneme-space ==stress== + inline [word](/IPA/) + `--` -> U+2014 run inside ONE continuous pass.
    class _DummyTokenizer:
        def phonemize(self, text: str, lang: str = "en-us") -> str:
            return text.lower().replace("not anymore", "nɑt ˌɛnimɔɹ")

    ph = _phonemize_text(
        _DummyTokenizer(),
        'Not anymore, [Margiela](/mɑːɹdʒˈɛlə/) -- love.',
        lang="en-us",
        stress_terms=("Not anymore",),
    )
    assert "mɑːɹdʒˈɛlə" in ph
    assert "\u2014" in ph
    assert "\u02c8" in ph and "\u02d0" in ph

    # 4. Inline [pitch: -1.1] shifts along register axis while preserving exact [128:] norm and [:128] timbre;
    # straight and curly double quotes are stripped before Kokoro phonemization (preventing token 11/14/15
    # theatrical accent glitches on short dialogue) while apostrophes in contractions stay intact.
    from perenna.backends.kokoro import _prepare_text_for_phonemizer
    from perenna.parser import parse_text

    assert _prepare_text_for_phonemizer('love."') == "love."
    assert _prepare_text_for_phonemizer('"Not anymore, love."') == "Not anymore, love."
    assert _prepare_text_for_phonemizer("\u201cYou're not in a fight club.\u201d") == "You're not in a fight club."

    # Verify US `af_heart`-led voices under `grounded` stay strictly on US donors (never pulling British `bf_emma`).
    loaded_partners: list[str] = []

    class _TrackingFakeKokoro(_DistinctFakeKokoro):
        def get_voice_style(self, name: str) -> np.ndarray:
            loaded_partners.append(name)
            return super().get_voice_style(name)

    tfake = _TrackingFakeKokoro()
    grounded = resolve_mood("grounded")
    backend._resolve_voice_and_lang(tfake, "0.7*af_heart+0.3*af_aoede", mood_profile=grounded, blend_moods=True)
    assert "bf_emma" not in loaded_partners
    assert "af_aoede" in loaded_partners

    p_script = parse_text(
        "Line one. [pause: 0.4s] [mood: hushed | pitch: -1.1] Line two. [/mood] [pitch: 0.6] Line three.\n",
        RenderConfig(mode="narrator"),
    )
    assert p_script.segments[0].pitch == 0.0
    assert p_script.segments[1].pitch == -1.1
    assert p_script.segments[1].mood == "hushed"
    assert p_script.segments[2].pitch == 0.6
