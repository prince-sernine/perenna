"""End-to-end orchestration: extract -> parse -> cached synthesis -> audio assembly."""

from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from perenna.audio import (
    ChapterMark,
    WriteResult,
    concat_smooth,
    make_chime,
    make_silence,
    normalize_speech,
    resample_linear,
    slugify_filename,
    trim_silence,
    write_m3u_playlist,
    write_mp3,
)
from perenna.backends import BackendPool, SynthesisRequest
from perenna.cache import SegmentCache, compute_segment_key
from perenna.config import DEFAULT_SPEECH_SPEED, RenderConfig, configure_ml_env, resolve_mood
from perenna.extractors import SUPPORTED_EXTENSIONS, extract_document
from perenna.ir import DocumentScript
from perenna.parser import _merge_frontmatter, parse_document
from perenna.personas import load_personas, validate_voice_spec
from perenna.progress import ProgressReporter

StatusCallback = Callable[[str], None]


@dataclass(slots=True)
class RenderStats:
    """Metrics and paths produced by rendering one document."""

    source_path: Path
    script: DocumentScript
    output: WriteResult
    total_segments: int
    cache_hits: int
    synthesized: int
    elapsed_seconds: float
    split_tracks: list[Path] = field(default_factory=list)
    playlist_path: Path | None = None


def discover_inputs(target: Path, *, recursive: bool = False) -> list[Path]:
    """Return supported document files from a single file or directory path."""
    resolved = target.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Path not found: {resolved}")
    if resolved.is_file():
        return [resolved]

    iterator = resolved.rglob("*") if recursive else resolved.iterdir()
    files: list[Path] = []
    for item in iterator:
        if not item.is_file():
            continue
        if any(part.startswith(".") for part in item.relative_to(resolved).parts):
            continue
        if item.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(item)
    return sorted(files)


def inspect_file(input_path: Path, config: RenderConfig) -> DocumentScript:
    """Extract and parse a file into its narration script without synthesizing audio."""
    doc = extract_document(input_path)
    return parse_document(doc, config)


def resolve_output_path(input_path: Path, explicit_output: Path | None = None) -> Path:
    """Compute the destination MP3 path beside the source file or under an explicit path."""
    if explicit_output is None:
        return input_path.with_suffix(".mp3")
    resolved = explicit_output.expanduser().resolve()
    if resolved.exists() and resolved.is_dir():
        return resolved / f"{input_path.stem}.mp3"
    if explicit_output.suffix == "":
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved / f"{input_path.stem}.mp3"
    return resolved


def _list_custom_voice_stems(cache_dir: Path) -> list[str]:
    custom_dir = cache_dir / "kokoro" / "custom"
    if not custom_dir.exists():
        return []
    stems: set[str] = set()
    for ext in ("*.npy", "*.npz", "*.pt"):
        for p in custom_dir.glob(ext):
            stems.add(p.stem)
    return sorted(stems)


def _format_voice_error(prefix: str, bad_tok: str, suggestions: list[str]) -> str:
    hint = f" (did you mean: {', '.join(suggestions)}?)" if suggestions else ""
    return f"{prefix}: unknown voice '{bad_tok}'{hint}. Run `perenna voices` or `perenna persona list`."


def render_file(
    input_path: Path,
    config: RenderConfig,
    *,
    output_path: Path | None = None,
    pool: BackendPool | None = None,
    on_status: StatusCallback | None = None,
    progress: ProgressReporter | None = None,
    show_progress: bool = False,
    json_mode: bool = False,
    status_file: Path | None = None,
    quiet: bool = False,
) -> RenderStats:
    """Render a document file to MP3 (and optional split tracks + M3U playlist)."""
    started = time.perf_counter()
    configure_ml_env(config.cache_dir)

    doc = extract_document(input_path)
    script = parse_document(doc, config)
    eff_cfg = _merge_frontmatter(config, script.frontmatter)
    eff_cfg.personas = {**load_personas(eff_cfg.cache_dir), **eff_cfg.personas}

    if not script.segments:
        raise ValueError(f"No speakable text found in {input_path}")

    target_mp3 = resolve_output_path(doc.source_path, output_path)
    total = len(script.segments)

    reporter = progress
    if reporter is None and (show_progress or json_mode or status_file is not None):
        reporter = ProgressReporter(
            source_path=doc.source_path,
            output_path=target_mp3,
            total_segments=total,
            engine=eff_cfg.engine,
            cache_dir=eff_cfg.cache_dir,
            json_mode=json_mode,
            quiet=quiet,
            status_file=status_file,
        )

    def _emit_notice(msg: str) -> None:
        if reporter is not None:
            reporter.log_notice(msg)
        elif on_status is not None and not quiet:
            on_status(msg)

    cache = SegmentCache(eff_cfg.cache_dir)
    owns_pool = pool is None
    active_pool = pool if pool is not None else BackendPool(eff_cfg, on_status=_emit_notice)

    sr = eff_cfg.sample_rate
    chime_wave = make_chime(sample_rate=sr) if eff_cfg.chime else None

    chunks_audio: list[np.ndarray] = []
    chapters: list[ChapterMark] = []
    section_buffers: dict[int, tuple[str, list[np.ndarray]]] = {}

    cursor_samples = 0
    cache_hits = 0
    synthesized = 0
    qwen_fallback_warned = False
    unknown_voice_warned: set[str] = set()
    custom_stems = _list_custom_voice_stems(eff_cfg.cache_dir)
    cast_names = list(eff_cfg.cast.keys())
    persona_names = list(eff_cfg.personas.keys())

    def _append_audio(arr: np.ndarray, section_idx: int, section_title: str) -> None:
        nonlocal cursor_samples
        if arr.size == 0:
            return
        chunks_audio.append(arr)
        cursor_samples += arr.size
        if eff_cfg.split:
            if section_idx not in section_buffers:
                section_buffers[section_idx] = (section_title, [])
            section_buffers[section_idx][1].append(arr)

    try:
        # Phase 0: Fail fast on invalid explicit CLI voice flags and frontmatter cast targets before synthesis starts.
        default_check_eng = (
            "kokoro"
            if eff_cfg.engine == "qwen" and not eff_cfg.strict_engine and not active_pool.is_qwen_available()
            else eff_cfg.engine
        )
        for flag_label, flag_val in (
            ("--voice", eff_cfg.voice),
            ("--q-voice", eff_cfg.q_voice),
            ("--a-voice", eff_cfg.a_voice),
        ):
            if not flag_val:
                continue
            ok_v, bad_tok, sugg = validate_voice_spec(
                flag_val,
                engine=default_check_eng,
                custom_voices=custom_stems,
                cast_names=cast_names,
                persona_names=persona_names,
            )
            if not ok_v:
                raise ValueError(_format_voice_error(f"Invalid {flag_label}", bad_tok, sugg))

        if eff_cfg.cast:
            script_engines: set[str] = {default_check_eng}
            for seg in script.segments:
                eng_s = seg.effective_engine(eff_cfg.engine)
                if eng_s == "qwen" and not eff_cfg.strict_engine and not active_pool.is_qwen_available():
                    eng_s = "kokoro"
                script_engines.add(eng_s)
            bad_cast_keys: list[str] = []
            for alias, target in eff_cfg.cast.items():
                ok_any = False
                last_bad, last_sugg = target, []
                for eng_cand in sorted(script_engines):
                    ok_c, bad_c, sugg_c = validate_voice_spec(
                        target,
                        engine=eng_cand,
                        custom_voices=custom_stems,
                        cast_names=(),
                        persona_names=persona_names,
                    )
                    if ok_c:
                        ok_any = True
                        break
                    last_bad, last_sugg = bad_c, sugg_c
                if not ok_any:
                    if eff_cfg.strict_voices:
                        raise ValueError(
                            _format_voice_error(f"Invalid cast '{alias}'", last_bad, last_sugg)
                        )
                    hint = f" (did you mean: {', '.join(last_sugg)}?)" if last_sugg else ""
                    _emit_notice(
                        f"Note: frontmatter cast '{alias}: {target}' has unknown voice '{last_bad}'{hint}; "
                        "falling back to default voice."
                    )
                    bad_cast_keys.append(alias)
            if bad_cast_keys:
                eff_cfg.cast = {k: v for k, v in eff_cfg.cast.items() if k not in bad_cast_keys}
                cast_names = list(eff_cfg.cast.keys())

        # Phase 1: Resolve effective engine, voice, persona mood/speed, and cache key per segment.
        plan: list[tuple[int, object, str, str, str, float, object, str, str]] = []
        current_section_title = script.title
        for idx, seg in enumerate(script.segments, start=1):
            if seg.chapter_title:
                current_section_title = seg.chapter_title
            engine_name = seg.effective_engine(eff_cfg.engine)
            if (
                engine_name == "qwen"
                and not eff_cfg.strict_engine
                and not active_pool.is_qwen_available()
            ):
                engine_name = "kokoro"
                if not qwen_fallback_warned:
                    qwen_fallback_warned = True
                    _emit_notice(
                        "Note: inline 'engine: qwen' directive fell back to Kokoro "
                        "(Qwen3-TTS not installed on this host; run `perenna setup qwen` on an NVIDIA GPU)."
                    )

            seg_voice_override = seg.voice_override
            if seg_voice_override:
                ok_v, bad_tok, sugg = validate_voice_spec(
                    seg_voice_override,
                    engine=engine_name,
                    custom_voices=custom_stems,
                    cast_names=cast_names,
                    persona_names=persona_names,
                )
                if not ok_v:
                    if eff_cfg.strict_voices:
                        raise ValueError(
                            _format_voice_error(
                                f"Line {seg.source_line or idx} in {doc.source_path.name}",
                                bad_tok,
                                sugg,
                            )
                        )
                    warn_key = f"{engine_name}:{seg_voice_override.lower()}"
                    if warn_key not in unknown_voice_warned:
                        unknown_voice_warned.add(warn_key)
                        hint = f" (did you mean: {', '.join(sugg)}?)" if sugg else ""
                        _emit_notice(
                            f"Note: line {seg.source_line or idx} voice '{seg_voice_override}' not found{hint}; "
                            "falling back to default voice."
                        )
                    seg_voice_override = None

            persona = eff_cfg.resolve_persona(seg.role, seg_voice_override)
            eff_mood = seg.mood
            if not eff_mood and persona is not None and getattr(persona, "mood", ""):
                eff_mood = str(persona.mood)
            eff_speed = seg.speed
            if (
                persona is not None
                and getattr(persona, "speed", None) is not None
                and abs(eff_speed - eff_cfg.speed) < 1e-6
                and (
                    abs(eff_cfg.speed - DEFAULT_SPEECH_SPEED) < 1e-6
                    or bool(seg_voice_override)
                )
            ):
                eff_speed = float(persona.speed)

            voice = eff_cfg.resolve_voice(engine_name, seg.role, seg_voice_override)
            backend = active_pool.get(engine_name)
            key = compute_segment_key(
                engine=engine_name,
                model_id=backend.model_id,
                voice=voice,
                speed=eff_speed,
                pitch=seg.pitch,
                tone=seg.tone,
                mood=eff_mood,
                blend_moods=eff_cfg.blend_moods,
                shift_pitch=eff_cfg.shift_pitch,
                raw=not eff_cfg.master,
                language=eff_cfg.language,
                stress_terms=seg.stress_terms,
                text=seg.text,
            )
            plan.append((idx, seg, engine_name, voice, eff_mood, eff_speed, backend, key, current_section_title))

        def _postprocess_clip(raw_audio: np.ndarray, raw_sr: int, eff_mood: str, key: str) -> np.ndarray:
            clip = resample_linear(raw_audio, raw_sr, sr)
            if eff_cfg.master:
                mood_profile = resolve_mood(eff_mood)
                # Keep quiet short trailing words (e.g. "love." / "gone." under hushed) intimate instead of cranking +14 dB.
                short_quiet = (
                    mood_profile is not None
                    and mood_profile.gain_db < 0.0
                    and clip.size < int(0.95 * sr)
                )
                clip = normalize_speech(
                    clip,
                    sample_rate=sr,
                    max_gain_db=4.0 if short_quiet else 14.0,
                )
                if mood_profile is not None and mood_profile.gain_db != 0.0 and clip.size > 0:
                    gain = np.float32(10.0 ** (mood_profile.gain_db / 20.0))
                    clip = np.clip(clip * gain, -0.92, 0.92).astype(np.float32)
            else:
                # True --raw-audio bypasses RMS re-leveling and soft-clipping; trim dead edges only.
                clip = trim_silence(clip, sample_rate=sr, pad_ms=22, fade_ms=5)
                if clip.size > 0:
                    peak = float(np.max(np.abs(clip)))
                    if peak > 0.98:
                        clip = (clip * np.float32(0.98 / peak)).astype(np.float32)
            if eff_cfg.use_cache and clip.size > 0:
                cache.put(key, clip, sr)
            return clip

        def _synth_one(seg, voice: str, eff_mood: str, eff_speed: float, backend, key: str) -> tuple[np.ndarray, float]:
            nonlocal qwen_fallback_warned
            t_synth = time.perf_counter()
            req = SynthesisRequest(
                text=seg.text,
                voice=voice,
                speed=eff_speed,
                pitch=seg.pitch,
                tone=seg.tone,
                mood=eff_mood,
                blend_moods=eff_cfg.blend_moods,
                shift_pitch=eff_cfg.shift_pitch,
                language=eff_cfg.language,
                stress_terms=seg.stress_terms,
            )
            try:
                res = backend.synthesize(req)
            except Exception as exc:
                if getattr(backend, "name", "") == "qwen" and not eff_cfg.strict_engine:
                    if not qwen_fallback_warned:
                        qwen_fallback_warned = True
                        _emit_notice(
                            f"Note: inline Qwen3-TTS failed ({exc}); falling back to Kokoro."
                        )
                    fb_backend = active_pool.get("kokoro")
                    fb_voice = eff_cfg.resolve_voice("kokoro", seg.role, seg.voice_override)
                    res = fb_backend.synthesize(
                        SynthesisRequest(
                            text=seg.text,
                            voice=fb_voice,
                            speed=eff_speed,
                            pitch=seg.pitch,
                            tone=seg.tone,
                            mood=eff_mood,
                            blend_moods=eff_cfg.blend_moods,
                            shift_pitch=eff_cfg.shift_pitch,
                            language=eff_cfg.language,
                            stress_terms=seg.stress_terms,
                        )
                    )
                else:
                    raise
            seg_compute_s = time.perf_counter() - t_synth
            clip = _postprocess_clip(res.audio, res.sample_rate, eff_mood, key)
            return clip, seg_compute_s

        # Phase 2: Pre-check segment cache and fan out Kokoro (thread pool) or Qwen (Ampere+ micro-batch).
        clips_by_key: dict[str, np.ndarray] = {}
        key_occurrences: dict[str, int] = {}
        kokoro_jobs: dict[str, tuple[int, object, str, str, float, object, str]] = {}
        qwen_jobs: dict[str, tuple[int, object, str, str, float, object, str]] = {}
        kokoro_backend = None
        qwen_backend = None
        cached_keys: set[str] = set()

        for idx, seg, engine_name, voice, eff_mood, eff_speed, backend, key, ch_title in plan:
            key_occurrences[key] = key_occurrences.get(key, 0) + 1
            if key in clips_by_key:
                continue
            cached = cache.get(key) if eff_cfg.use_cache else None
            if cached is not None:
                clip, clip_sr = cached
                if clip_sr != sr:
                    clip = resample_linear(clip, clip_sr, sr)
                clips_by_key[key] = clip
                cached_keys.add(key)
            elif engine_name == "kokoro" and key not in kokoro_jobs:
                kokoro_jobs[key] = (idx, seg, voice, eff_mood, eff_speed, backend, ch_title)
                kokoro_backend = backend
            elif engine_name == "qwen" and key not in qwen_jobs:
                qwen_jobs[key] = (idx, seg, voice, eff_mood, eff_speed, backend, ch_title)
                qwen_backend = backend

        completed_reported = 0
        reported_indices: set[int] = set()

        def _emit_cached_hits_upfront() -> None:
            nonlocal cache_hits, completed_reported
            for idx, _seg, _eng, voice, eff_mood, _spd, backend, key, ch_title in plan:
                if key in cached_keys and idx not in reported_indices:
                    cache_hits += 1
                    reported_indices.add(idx)
                    completed_reported += 1
                    if reporter is not None:
                        reporter.on_segment_done(
                            completed=completed_reported,
                            cached=True,
                            voice=voice,
                            mood=eff_mood,
                            chapter=ch_title,
                            clip_seconds=clips_by_key[key].size / float(sr),
                            compute_seconds=0.0,
                            device_label=getattr(backend, "device_label", _eng),
                        )

        target_workers = 1
        if kokoro_backend is not None and len(kokoro_jobs) >= 2:
            if hasattr(kokoro_backend, "recommended_workers"):
                target_workers = kokoro_backend.recommended_workers(
                    len(kokoro_jobs),
                    requested=eff_cfg.workers,
                )
            elif eff_cfg.workers > 1:
                target_workers = max(1, min(8, eff_cfg.workers, len(kokoro_jobs)))

        if target_workers > 1 and kokoro_backend is not None:
            actual_workers = (
                kokoro_backend.prepare_workers(target_workers)
                if hasattr(kokoro_backend, "prepare_workers")
                else target_workers
            )
            _emit_cached_hits_upfront()
            last_wall = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=actual_workers) as executor:
                future_map = {
                    executor.submit(_synth_one, seg, voice, eff_mood, eff_speed, backend, key): (
                        key,
                        idx,
                        seg,
                        voice,
                        eff_mood,
                        backend,
                        ch_title,
                    )
                    for key, (idx, seg, voice, eff_mood, eff_speed, backend, ch_title) in kokoro_jobs.items()
                }
                for fut in concurrent.futures.as_completed(list(future_map)):
                    key, _idx, seg, voice, eff_mood, backend, ch_title = future_map.pop(fut)
                    clip, _single_compute = fut.result()
                    now_wall = time.perf_counter()
                    wall_delta = max(0.001, now_wall - last_wall)
                    last_wall = now_wall
                    clips_by_key[key] = clip
                    synthesized += 1
                    occ = key_occurrences.get(key, 1)
                    if occ > 1:
                        cache_hits += occ - 1
                    completed_reported += occ
                    if reporter is not None:
                        reporter.on_segment_done(
                            completed=completed_reported,
                            cached=False,
                            voice=voice,
                            mood=eff_mood,
                            chapter=ch_title,
                            clip_seconds=clip.size / float(sr),
                            compute_seconds=wall_delta,
                            device_label=getattr(backend, "device_label", "kokoro"),
                        )
            for idx, _seg, _eng, _v, _m, _s, _b, key, _ch in plan:
                if key in kokoro_jobs:
                    reported_indices.add(idx)

        # Optional Qwen GPU micro-batching on >= 8 GB Ampere+ bfloat16 hosts (OOM-safe fallback in worker).
        qwen_bs = (
            qwen_backend.recommended_batch_size()
            if qwen_backend is not None and hasattr(qwen_backend, "recommended_batch_size")
            else 1
        )
        if qwen_bs > 1 and qwen_backend is not None and len(qwen_jobs) >= 2 and hasattr(qwen_backend, "synthesize_batch"):
            _emit_cached_hits_upfront()
            q_items = list(qwen_jobs.items())
            for offset in range(0, len(q_items), qwen_bs):
                sub = q_items[offset : offset + qwen_bs]
                reqs = [
                    SynthesisRequest(
                        text=seg.text,
                        voice=voice,
                        speed=eff_speed,
                        pitch=seg.pitch,
                        tone=seg.tone,
                        mood=eff_mood,
                        blend_moods=eff_cfg.blend_moods,
                        language=eff_cfg.language,
                        stress_terms=seg.stress_terms,
                    )
                    for _k, (_i, seg, voice, eff_mood, eff_speed, _b, _ch) in sub
                ]
                t_b = time.perf_counter()
                try:
                    batch_res = qwen_backend.synthesize_batch(reqs)
                except Exception as exc:
                    if not eff_cfg.strict_engine:
                        if not qwen_fallback_warned:
                            qwen_fallback_warned = True
                            _emit_notice(
                                f"Note: inline Qwen3-TTS batch failed ({exc}); falling back to Kokoro."
                            )
                        fb_backend = active_pool.get("kokoro")
                        batch_res = [
                            fb_backend.synthesize(
                                SynthesisRequest(
                                    text=seg.text,
                                    voice=eff_cfg.resolve_voice("kokoro", seg.role, seg.voice_override),
                                    speed=eff_speed,
                                    pitch=seg.pitch,
                                    tone=seg.tone,
                                    mood=eff_mood,
                                    blend_moods=eff_cfg.blend_moods,
                                    shift_pitch=eff_cfg.shift_pitch,
                                    language=eff_cfg.language,
                                    stress_terms=seg.stress_terms,
                                )
                            )
                            for _k, (_i, seg, _v, eff_mood, eff_speed, _b, _ch) in sub
                        ]
                    else:
                        raise
                batch_s = time.perf_counter() - t_b
                per_item_s = batch_s / max(1, len(sub))
                for (key, (_i, seg, voice, eff_mood, _spd, backend, ch_title)), res in zip(sub, batch_res):
                    clip = _postprocess_clip(res.audio, res.sample_rate, eff_mood, key)
                    clips_by_key[key] = clip
                    synthesized += 1
                    occ = key_occurrences.get(key, 1)
                    if occ > 1:
                        cache_hits += occ - 1
                    completed_reported += occ
                    if reporter is not None:
                        reporter.on_segment_done(
                            completed=completed_reported,
                            cached=False,
                            voice=voice,
                            mood=eff_mood,
                            chapter=ch_title,
                            clip_seconds=clip.size / float(sr),
                            compute_seconds=per_item_s,
                            device_label=getattr(backend, "device_label", "qwen"),
                        )
            for idx, _seg, _eng, _v, _m, _s, _b, key, _ch in plan:
                if key in qwen_jobs:
                    reported_indices.add(idx)

        # Phase 3: Strict sequential assembly in document order (deterministic joins and chapters).
        prev_was_tight_join = False
        for plan_i, (idx, seg, engine_name, voice, eff_mood, eff_speed, backend, key, ch_title) in enumerate(plan):
            if key in clips_by_key:
                clip = clips_by_key[key]
                if idx not in reported_indices:
                    cache_hits += 1
                    completed_reported += 1
                    if reporter is not None:
                        reporter.on_segment_done(
                            completed=completed_reported,
                            cached=True,
                            voice=voice,
                            mood=eff_mood,
                            chapter=ch_title,
                            clip_seconds=clip.size / float(sr),
                            compute_seconds=0.0,
                            device_label=getattr(backend, "device_label", engine_name),
                        )
            else:
                if reporter is None and on_status and not quiet:
                    preview = seg.text if len(seg.text) <= 58 else seg.text[:55] + "..."
                    mood_tag = f" [{eff_mood}]" if eff_mood else ""
                    on_status(f"[{idx}/{total}] {engine_name}/{voice}{mood_tag}: {preview}")
                clip, seg_compute_s = _synth_one(seg, voice, eff_mood, eff_speed, backend, key)
                clips_by_key[key] = clip
                synthesized += 1
                completed_reported += 1
                if reporter is not None:
                    reporter.on_segment_done(
                        completed=completed_reported,
                        cached=False,
                        voice=voice,
                        mood=eff_mood,
                        chapter=ch_title,
                        clip_seconds=clip.size / float(sr),
                        compute_seconds=seg_compute_s,
                        device_label=getattr(backend, "device_label", engine_name),
                    )

            # Pause before segment belongs to the end of previous spacing; start chapter right before chime/speech.
            if seg.pause_before_ms > 0:
                _append_audio(make_silence(seg.pause_before_ms, sample_rate=sr), seg.section_index, ch_title)
                prev_was_tight_join = False

            if seg.chapter_title:
                start_ms = int(round(cursor_samples * 1000.0 / sr))
                if chapters:
                    chapters[-1].end_ms = max(chapters[-1].start_ms + 1, start_ms)
                chapters.append(ChapterMark(title=seg.chapter_title, start_ms=start_ms, end_ms=start_ms + 1))

            if seg.chime_before and chime_wave is not None:
                _append_audio(chime_wave, seg.section_index, ch_title)
                _append_audio(make_silence(220, sample_rate=sr), seg.section_index, ch_title)
                prev_was_tight_join = False

            next_seg = plan[plan_i + 1][1] if plan_i + 1 < len(plan) else None
            tight_after = (
                seg.pause_after_ms == 0
                and next_seg is not None
                and next_seg.pause_before_ms == 0
                and not next_seg.chime_before
            )
            emit_clip = clip
            if (prev_was_tight_join or tight_after) and emit_clip.size > 0:
                # Tighten abutting edges on seamless 0ms mid-sentence pivots so concat_smooth overlaps cleanly.
                tightened = trim_silence(emit_clip, sample_rate=sr, threshold_db=-48.0, pad_ms=6, fade_ms=3)
                if tightened.size > 0:
                    emit_clip = tightened
            _append_audio(emit_clip, seg.section_index, ch_title)
            prev_was_tight_join = tight_after

            if seg.pause_after_ms > 0:
                pause_ms = seg.pause_after_ms
                mood_prof = resolve_mood(eff_mood)
                if seg.explicit_pause_after:
                    # Compensate for combined ~30ms trim_silence edge pads so [pause: 0.2s] measures ~200ms on waveform.
                    pause_ms = max(0, pause_ms - 30)
                elif (
                    mood_prof is not None
                    and mood_prof.pause_delta_ms != 0
                    and pause_ms <= 700
                ):
                    pause_ms = max(80, pause_ms + mood_prof.pause_delta_ms)
                if pause_ms > 0:
                    _append_audio(
                        make_silence(pause_ms, sample_rate=sr),
                        seg.section_index,
                        ch_title,
                    )

        total_ms = int(round(cursor_samples * 1000.0 / sr))
        if chapters:
            chapters[-1].end_ms = max(chapters[-1].start_ms + 1, total_ms)

        if reporter is not None:
            reporter.on_encoding()

        full_audio = concat_smooth(chunks_audio, sample_rate=sr) if chunks_audio else make_silence(250, sr)
        chunks_audio.clear()
        clips_by_key.clear()
        write_res = write_mp3(
            full_audio,
            target_mp3,
            sample_rate=sr,
            bitrate=eff_cfg.bitrate,
            title=script.title,
            album=doc.source_path.stem,
            chapters=chapters,
            master=eff_cfg.master,
        )
        del full_audio

        split_tracks: list[Path] = []
        playlist_path: Path | None = None
        if eff_cfg.split and section_buffers:
            split_dir = target_mp3.parent / f"{target_mp3.stem}_audio"
            split_dir.mkdir(parents=True, exist_ok=True)
            playlist_entries: list[tuple[str, float, Path]] = []
            for track_num, sec_idx in enumerate(sorted(section_buffers.keys()), start=1):
                sec_title, buf_list = section_buffers.pop(sec_idx)
                if not buf_list:
                    continue
                sec_audio = concat_smooth(buf_list, sample_rate=sr)
                buf_list.clear()
                track_name = f"{track_num:02d}_{slugify_filename(sec_title)}.mp3"
                track_res = write_mp3(
                    sec_audio,
                    split_dir / track_name,
                    sample_rate=sr,
                    bitrate=eff_cfg.bitrate,
                    title=sec_title,
                    album=script.title,
                    master=eff_cfg.master,
                )
                del sec_audio
                split_tracks.append(track_res.output_path)
                playlist_entries.append((sec_title, track_res.duration_seconds, track_res.output_path))
            if playlist_entries:
                playlist_path = write_m3u_playlist(split_dir / f"{target_mp3.stem}.m3u", playlist_entries)

        if reporter is not None:
            reporter.on_complete(write_res.output_path, write_res.duration_seconds, len(chapters))

        elapsed = time.perf_counter() - started
        return RenderStats(
            source_path=doc.source_path,
            script=script,
            output=write_res,
            total_segments=total,
            cache_hits=cache_hits,
            synthesized=synthesized,
            elapsed_seconds=elapsed,
            split_tracks=split_tracks,
            playlist_path=playlist_path,
        )
    except Exception as exc:
        if reporter is not None:
            reporter.on_error(str(exc))
        raise
    finally:
        if owns_pool:
            active_pool.close()
