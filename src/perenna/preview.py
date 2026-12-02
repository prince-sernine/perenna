"""Voice preview generator, chaptered audition reels, and optional OS speaker playback."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from perenna.audio import (
    ChapterMark,
    make_silence,
    normalize_speech,
    resample_linear,
    slugify_filename,
    write_mp3,
)
from perenna.backends import BackendPool, SynthesisRequest
from perenna.cache import SegmentCache, compute_segment_key
from perenna.config import (
    DEFAULT_SPEECH_SPEED,
    KOKORO_ENGLISH_VOICES,
    QWEN_VOICE_CATALOG,
    RenderConfig,
    VoiceSpec,
    configure_ml_env,
    resolve_mood,
)
from perenna.personas import load_personas, validate_voice_spec

StatusCallback = Callable[[str], None]

_MOOD_SAMPLE_LINES: dict[str, str] = {
    "curious": "Walk me through the hardest failure you debugged in production?",
    "grounded": "Clear architecture beats clever code when a system is under load.",
    "punchy": "Cut the latency in half, prove it with traces, and ship clean.",
    "story": "We opened the logs at midnight and found the pipeline had been silent for three days.",
    "deadpan": "The benchmark looked great right up until real traffic hit the queue.",
    "skeptical": "That sounds neat on a slide, but how does it survive a partial outage?",
    "excited": "Once we fixed the bottleneck, throughput jumped five times on the first run!",
    "urgent": "Every second of stale telemetry puts the operator behind the real state.",
    "hushed": "Here is the quiet truth most teams only learn after their first incident.",
}


@dataclass(slots=True)
class PreviewItem:
    """Metadata and file path for one rendered voice preview clip."""

    voice_id: str
    label: str
    mp3_path: Path
    duration_seconds: float
    cached: bool


@dataclass(slots=True)
class AuditionReelResult:
    """Combined audition reel plus individual cached preview clips."""

    engine: str
    items: list[PreviewItem]
    reel_path: Path
    total_duration_seconds: float


def _voice_meta(engine: str, voice_id: str) -> VoiceSpec | None:
    catalog = QWEN_VOICE_CATALOG if engine.lower() == "qwen" else KOKORO_ENGLISH_VOICES
    low = voice_id.lower()
    for spec in catalog:
        if spec.voice_id.lower() == low:
            return spec
    return None


def _friendly_single_name(token: str) -> str:
    clean = token.split("*", 1)[1].strip() if "*" in token else token.strip()
    raw = clean.split("_", 1)[1] if "_" in clean and len(clean.split("_", 1)[0]) == 2 else clean
    return raw.replace("_", " ").replace("-", " ").strip().title()


def _friendly_voice_name(voice_id: str) -> str:
    if "@" in voice_id:
        left, right = voice_id.replace("@~", "@", 1).replace("@=", "@", 1).split("@", 1)
        return f"{_friendly_single_name(left.split('+', 1)[0])} with {_friendly_single_name(right.split('+', 1)[0])} flow"
    if "+" in voice_id:
        parts = [_friendly_single_name(p) for p in voice_id.split("+") if p.strip()]
        return " and ".join(parts[:2]) + " blend"
    return _friendly_single_name(voice_id)


def default_preview_text(engine: str, voice_id: str, mood: str = "") -> str:
    """Build a short self-introducing audition line for a voice and optional mood."""
    meta = _voice_meta(engine, voice_id)
    friendly = _friendly_voice_name(voice_id)
    accent_words = {"US": "American", "UK": "British", "EN": "English"}
    if meta is not None:
        accent = accent_words.get(meta.accent, meta.accent)
        intro = f"Hi, I am {friendly}, {accent} {meta.gender}."
    else:
        intro = f"Hi, I am {friendly}."

    prof = resolve_mood(mood)
    if prof is not None and prof.name != "neutral":
        line = _MOOD_SAMPLE_LINES.get(prof.name, _MOOD_SAMPLE_LINES["grounded"])
        return f"{intro} {prof.name.title()} mood. {line}"
    return f"{intro} {_MOOD_SAMPLE_LINES['grounded']}"


def _synth_cached_clip(
    *,
    engine: str,
    voice_id: str,
    text: str,
    mood: str,
    tone: str,
    speed: float,
    config: RenderConfig,
    pool: BackendPool,
    cache: SegmentCache,
) -> tuple[np.ndarray, bool]:
    sr = config.sample_rate
    backend = pool.get(engine)
    key = compute_segment_key(
        engine=engine,
        model_id=backend.model_id,
        voice=voice_id,
        speed=speed,
        tone=tone,
        mood=mood,
        blend_moods=config.blend_moods,
        shift_pitch=config.shift_pitch,
        language=config.language,
        stress_terms=(),
        text=text,
    )
    cached = cache.get(key) if config.use_cache else None
    if cached is not None:
        clip, clip_sr = cached
        if clip_sr != sr:
            clip = resample_linear(clip, clip_sr, sr)
        return clip, True

    res = backend.synthesize(
        SynthesisRequest(
            text=text,
            voice=voice_id,
            speed=speed,
            tone=tone,
            mood=mood,
            blend_moods=config.blend_moods,
            shift_pitch=config.shift_pitch,
            language=config.language,
            stress_terms=(),
        )
    )
    clip = resample_linear(res.audio, res.sample_rate, sr)
    clip = normalize_speech(clip, sample_rate=sr)
    mood_profile = resolve_mood(mood)
    if mood_profile is not None and mood_profile.gain_db != 0.0 and clip.size > 0:
        gain = np.float32(10.0 ** (mood_profile.gain_db / 20.0))
        clip = np.clip(clip * gain, -0.89, 0.89).astype(np.float32)
    if config.use_cache and clip.size > 0:
        cache.put(key, clip, sr)
    return clip, False


def preview_single_voice(
    voice_spec: str,
    config: RenderConfig,
    *,
    mood: str = "",
    tone: str = "",
    text: str | None = None,
    play: bool = False,
    pool: BackendPool | None = None,
    on_status: StatusCallback | None = None,
) -> PreviewItem:
    """Render one voice preview clip into the preview cache and optionally play it."""
    configure_ml_env(config.cache_dir)
    engine = config.engine.lower()
    config.personas = {**load_personas(config.cache_dir), **config.personas}

    custom_dir = config.cache_dir / "kokoro" / "custom"
    custom_stems: list[str] = []
    if custom_dir.exists():
        for ext in ("*.npy", "*.npz", "*.pt"):
            custom_stems.extend(p.stem for p in custom_dir.glob(ext))

    ok_v, bad_tok, sugg = validate_voice_spec(
        voice_spec,
        engine=engine,
        custom_voices=custom_stems,
        cast_names=config.cast.keys(),
        persona_names=config.personas.keys(),
    )
    if not ok_v:
        hint = f" (did you mean: {', '.join(sugg)}?)" if sugg else ""
        raise ValueError(f"Unknown voice '{bad_tok}'{hint}. Run `perenna voices` or `perenna persona list`.")

    persona = config.resolve_persona("narrator", voice_spec)
    eff_mood = mood or (str(persona.mood) if persona is not None and getattr(persona, "mood", "") else "")
    eff_speed = config.speed
    if (
        persona is not None
        and getattr(persona, "speed", None) is not None
        and abs(eff_speed - DEFAULT_SPEECH_SPEED) < 1e-6
    ):
        eff_speed = float(persona.speed)

    resolved_voice = config.resolve_voice(engine, "narrator", voice_spec)
    prof = resolve_mood(eff_mood)
    canon_mood = prof.name if prof is not None else eff_mood.strip().lower()
    spoken = text.strip() if text and text.strip() else default_preview_text(engine, resolved_voice, canon_mood)

    cache = SegmentCache(config.cache_dir)
    owns_pool = pool is None
    active_pool = pool if pool is not None else BackendPool(config, on_status=on_status)

    try:
        if on_status:
            mood_bit = f" [{canon_mood}]" if canon_mood else ""
            on_status(f"Previewing {engine}/{resolved_voice}{mood_bit}...")
        clip, was_cached = _synth_cached_clip(
            engine=engine,
            voice_id=resolved_voice,
            text=spoken,
            mood=canon_mood,
            tone=tone,
            speed=eff_speed,
            config=config,
            pool=active_pool,
            cache=cache,
        )

        preview_dir = config.cache_dir / "previews" / engine
        preview_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"_{slugify_filename(canon_mood)}" if canon_mood else ""
        if text and text.strip():
            suffix += "_custom"
        if any(ch in resolved_voice for ch in ("@", "+", "*")) or config.shift_pitch or not config.master:
            import hashlib

            sig = hashlib.sha256(
                f"{resolved_voice}|{canon_mood}|{config.shift_pitch}|{config.blend_moods}|{config.master}|{spoken}".encode("utf-8")
            ).hexdigest()[:6]
            suffix += f"_{sig}"
        mp3_path = preview_dir / f"{slugify_filename(resolved_voice)}{suffix}.mp3"

        meta = _voice_meta(engine, resolved_voice)
        label = (
            f"{resolved_voice} ({meta.accent} {meta.gender})"
            if meta is not None
            else resolved_voice
        )
        if canon_mood:
            label = f"{label} [{canon_mood}]"

        write_res = write_mp3(
            clip,
            mp3_path,
            sample_rate=config.sample_rate,
            bitrate=config.bitrate,
            title=label,
            album=f"Perenna {engine.title()} Previews",
            master=config.master,
        )
        if play:
            play_audio_samples(clip, config.sample_rate, tmp_dir=config.cache_dir / "tmp")

        return PreviewItem(
            voice_id=resolved_voice,
            label=label,
            mp3_path=write_res.output_path,
            duration_seconds=write_res.duration_seconds,
            cached=was_cached,
        )
    finally:
        if owns_pool:
            active_pool.close()


def generate_audition_reel(
    config: RenderConfig,
    *,
    show_all: bool = False,
    mood: str = "",
    play: bool = False,
    pool: BackendPool | None = None,
    on_status: StatusCallback | None = None,
) -> AuditionReelResult:
    """Render cached per-voice previews and stitch a chaptered audition reel MP3."""
    configure_ml_env(config.cache_dir)
    engine = config.engine.lower()
    catalog = QWEN_VOICE_CATALOG if engine == "qwen" else KOKORO_ENGLISH_VOICES
    selected = list(catalog) if show_all else [v for v in catalog if v.curated]

    prof = resolve_mood(mood)
    canon_mood = prof.name if prof is not None else mood.strip().lower()

    cache = SegmentCache(config.cache_dir)
    owns_pool = pool is None
    active_pool = pool if pool is not None else BackendPool(config, on_status=on_status)

    preview_dir = config.cache_dir / "previews" / engine
    preview_dir.mkdir(parents=True, exist_ok=True)
    sr = config.sample_rate
    gap = make_silence(850, sample_rate=sr)

    items: list[PreviewItem] = []
    reel_chunks: list[np.ndarray] = []
    chapters: list[ChapterMark] = []
    cursor_samples = 0

    try:
        total = len(selected)
        for idx, spec in enumerate(selected, start=1):
            resolved_vid = config.resolve_voice(engine, "narrator", spec.voice_id)
            spoken = default_preview_text(engine, resolved_vid, canon_mood)
            if on_status:
                on_status(f"[{idx}/{total}] Rendering preview: {resolved_vid} ({spec.accent} {spec.gender})")
            clip, was_cached = _synth_cached_clip(
                engine=engine,
                voice_id=resolved_vid,
                text=spoken,
                mood=canon_mood,
                tone=config.tone,
                speed=config.speed,
                config=config,
                pool=active_pool,
                cache=cache,
            )

            label = f"{resolved_vid} ({spec.accent} {spec.gender})"
            suffix = f"_{slugify_filename(canon_mood)}" if canon_mood else ""
            item_mp3 = preview_dir / f"{slugify_filename(resolved_vid)}{suffix}.mp3"
            item_res = write_mp3(
                clip,
                item_mp3,
                sample_rate=sr,
                bitrate=config.bitrate,
                title=label,
                album=f"Perenna {engine.title()} Previews",
                master=config.master,
            )
            items.append(
                PreviewItem(
                    voice_id=spec.voice_id,
                    label=label,
                    mp3_path=item_res.output_path,
                    duration_seconds=item_res.duration_seconds,
                    cached=was_cached,
                )
            )

            start_ms = int(round(cursor_samples * 1000.0 / sr))
            reel_chunks.append(clip)
            cursor_samples += clip.size
            end_ms = int(round(cursor_samples * 1000.0 / sr))
            chapters.append(ChapterMark(title=f"{idx}. {label}", start_ms=start_ms, end_ms=max(start_ms + 1, end_ms)))

            if idx < total:
                reel_chunks.append(gap)
                cursor_samples += gap.size

        full_audio = np.concatenate(reel_chunks).astype(np.float32) if reel_chunks else make_silence(250, sr)
        scope_tag = "all" if show_all else "curated"
        mood_tag = f"_{slugify_filename(canon_mood)}" if canon_mood else ""
        reel_path = preview_dir / f"{engine}_audition_reel_{scope_tag}{mood_tag}.mp3"
        reel_res = write_mp3(
            full_audio,
            reel_path,
            sample_rate=sr,
            bitrate=config.bitrate,
            title=f"Perenna {engine.title()} Voice Audition ({scope_tag})",
            album="Perenna Voice Previews",
            chapters=chapters,
            master=config.master,
        )
        if play:
            play_audio_samples(full_audio, sr, tmp_dir=config.cache_dir / "tmp")

        return AuditionReelResult(
            engine=engine,
            items=items,
            reel_path=reel_res.output_path,
            total_duration_seconds=reel_res.duration_seconds,
        )
    finally:
        if owns_pool:
            active_pool.close()


def play_audio_samples(audio: np.ndarray, sample_rate: int, *, tmp_dir: Path) -> None:
    """Play mono float32 audio through local speakers using OS-native playback."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, wav_name = tempfile.mkstemp(prefix="perenna_play_", suffix=".wav", dir=tmp_dir)
    os.close(fd)
    wav_path = Path(wav_name)

    try:
        clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pcm_i16 = (clipped * 32767.0).astype("<i2")
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm_i16.tobytes())

        if os.name == "nt":
            import winsound

            winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)
        elif sys.platform == "darwin" and shutil.which("afplay"):
            subprocess.run(["afplay", str(wav_path)], check=True)
        elif shutil.which("aplay"):
            subprocess.run(["aplay", "-q", str(wav_path)], check=True)
        elif shutil.which("ffplay"):
            subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(wav_path)], check=True)
        else:
            raise RuntimeError("No local audio playback utility found on this OS.")
    finally:
        wav_path.unlink(missing_ok=True)
