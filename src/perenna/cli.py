"""Perenna CLI entrypoint with grouped studio commands and interactive Persona Studio."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import click
from click.core import ParameterSource

from perenna import __codename__, __version__
from perenna.backends import KokoroBackend
from perenna.cache import SegmentCache
from perenna.config import (
    DEFAULT_QWEN_MODEL,
    DEFAULT_SPEECH_SPEED,
    KOKORO_ENGLISH_VOICES,
    KOKORO_ROLE_VOICES,
    MOOD_PROFILES,
    PRESETS,
    QWEN_ROLE_VOICES,
    QWEN_VOICE_CATALOG,
    SEMANTIC_VOICE_ALIASES,
    RenderConfig,
    configure_ml_env,
    infer_voice_gender,
    resolve_cache_dir,
    resolve_cuda_lib_dirs,
    resolve_qwen_python,
)
from perenna.extractors import extract_to_voice_markdown
from perenna.hardware import (
    detect_nvidia_gpu,
    has_complete_cuda_runtime,
    run_doctor,
    validate_gpu_for_kokoro,
    validate_gpu_for_qwen,
)
from perenna.personas import (
    PersonaSpec,
    cache_personas_path,
    check_cross_gender_timbre_warning,
    delete_persona,
    global_personas_path,
    load_personas,
    save_persona,
    validate_voice_spec,
)
from perenna.pipeline import RenderStats, discover_inputs, inspect_file, render_file
from perenna.preview import generate_audition_reel, preview_single_voice
from perenna.progress import list_recent_jobs
from perenna.style import err_line, header, kv, ok_line, paint, section, warn_line
from perenna.watcher import watch_and_render

_COMMAND_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Narrate", ("render", "extract", "inspect", "presets")),
    ("Voice Studio", ("persona", "voices", "preview")),
    ("System & Agents", ("doctor", "status", "setup", "cache")),
)


class DefaultRenderGroup(click.Group):
    """Click group that routes `perenna <path> [flags]` to `render` and prints grouped help."""

    def resolve_command(self, ctx: click.Context, args: list[str]):
        if args and args[0] not in self.commands and not args[0].startswith("-"):
            return "render", self.commands["render"], args
        return super().resolve_command(ctx, args)

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        listed: set[str] = set()
        for group_title, names in _COMMAND_GROUPS:
            rows: list[tuple[str, str]] = []
            for name in names:
                cmd = self.get_command(ctx, name)
                if cmd is None or cmd.hidden:
                    continue
                listed.add(name)
                help_txt = cmd.get_short_help_str(limit=formatter.width)
                rows.append((name, help_txt))
            if rows:
                with formatter.section(group_title):
                    formatter.write_dl(rows)

        extras: list[tuple[str, str]] = []
        for name in self.list_commands(ctx):
            if name in listed:
                continue
            cmd = self.get_command(ctx, name)
            if cmd is None or cmd.hidden:
                continue
            extras.append((name, cmd.get_short_help_str(limit=formatter.width)))
        if extras:
            with formatter.section("Other Commands"):
                formatter.write_dl(extras)


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    return f"{mins}m {secs:02d}s"


def _print_render_summary(stats: RenderStats) -> None:
    dur = _format_duration(stats.output.duration_seconds)
    ch_count = len(stats.output.chapters)
    click.echo(
        f"{paint('Done', 'bold', 'mint')} -> {stats.output.output_path} "
        f"({dur}, {ch_count} chapters, {stats.cache_hits}/{stats.total_segments} cached, "
        f"{stats.elapsed_seconds:.1f}s)"
    )
    if stats.output.locked_fallback and stats.output.requested_path:
        click.echo(
            "  "
            + warn_line(
                f"{stats.output.requested_path.name} is open in a player; "
                f"wrote {stats.output.output_path.name} instead."
            )
        )
    if stats.playlist_path:
        click.echo(
            f"  Split: {len(stats.split_tracks)} tracks + playlist -> {stats.playlist_path}"
        )


def _resolve_device_flag(gpu: bool, cpu: bool) -> str:
    if gpu and cpu:
        raise click.UsageError("Cannot combine --gpu and --cpu.")
    if gpu:
        return "gpu"
    if cpu:
        return "cpu"
    return "auto"


def _merge_preset_values(
    ctx: click.Context,
    preset_name: str | None,
    values: dict[str, Any],
) -> dict[str, Any]:
    """Apply preset defaults for any parameter not explicitly set on the command line."""
    if not preset_name:
        return values
    spec = PRESETS[preset_name.lower()]
    merged = dict(values)
    for key, val in spec.settings.items():
        param_name = {
            "normalize_tech": "no_normalize_tech",
            "master": "raw_audio",
        }.get(key, key)
        src = ctx.get_parameter_source(param_name)
        if src != ParameterSource.COMMANDLINE:
            merged[key] = val
    return merged


def _parse_workers_flag(raw: str) -> int:
    val = raw.strip().lower()
    if val in ("auto", "0", ""):
        return 0
    try:
        n = int(val)
    except ValueError as exc:
        raise click.BadParameter("Use 'auto' or an integer between 1 and 8.") from exc
    if n < 1 or n > 8:
        raise click.BadParameter("Worker count must be between 1 and 8 (or 'auto').")
    return n


def _build_config(
    *,
    engine: str,
    device: str,
    mode: str,
    spoken_only: bool,
    voice: str | None,
    q_voice: str | None,
    a_voice: str | None,
    speed: float,
    tone: str,
    mood: str,
    language: str,
    recall: bool,
    chime: bool,
    dynamic: bool,
    auto_contrast: bool,
    blend_moods: bool,
    flow: bool,
    shift_pitch: bool = False,
    master: bool,
    normalize_tech: bool,
    dialogue_contrast: bool,
    strict_engine: bool,
    strict_voices: bool,
    split: bool,
    bitrate: str,
    cache_dir: str | None,
    no_cache: bool,
    workers: int = 0,
) -> RenderConfig:
    resolved_cache = resolve_cache_dir(Path(cache_dir) if cache_dir else None)
    return RenderConfig(
        engine=engine.lower(),
        device=device.lower(),
        mode=mode.lower(),
        spoken_only=spoken_only,
        voice=voice,
        q_voice=q_voice,
        a_voice=a_voice,
        speed=speed,
        tone=tone,
        mood=mood,
        language=language,
        recall=recall,
        chime=chime,
        dynamic=dynamic,
        auto_contrast=auto_contrast,
        blend_moods=blend_moods,
        flow=flow,
        shift_pitch=shift_pitch,
        master=master,
        normalize_tech=normalize_tech,
        dialogue_contrast=dialogue_contrast,
        strict_engine=strict_engine,
        strict_voices=strict_voices,
        split=split,
        bitrate=bitrate,
        cache_dir=resolved_cache,
        qwen_python=resolve_qwen_python(),
        use_cache=not no_cache,
        workers=workers,
    )


def _persona_store_path(cache_dir: str | None) -> Path:
    if cache_dir:
        return cache_personas_path(resolve_cache_dir(Path(cache_dir)))
    return global_personas_path()


def _custom_stems(cache_dir: Path) -> list[str]:
    return KokoroBackend(cache_dir).list_custom_voices()


@click.group(cls=DefaultRenderGroup, context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="perenna", message="%(prog)s %(version)s (" + __codename__ + ")")
def main() -> None:
    """Perenna - local document-to-MP3 compiler with studio mastering, prosody grafting, and saved personas.

    \b
    Quick start:
      perenna notes.md                         Render .md / .pdf / .epub / .txt directly
      perenna prep.md --preset interview -w    Two-voice Q&A live watch mode
      perenna book.epub --preset novel         Audiobook with quoted-dialogue contrast
      perenna persona                          Interactive Voice Persona Studio (mix, play, save)
      perenna doctor                           Inspect CPU, GPU/CUDA, engines, and ffmpeg
    """


@main.command("render")
@click.argument("target", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--out", "output_path", type=click.Path(path_type=Path), default=None, help="Output MP3 file or directory (default: beside input file).")
@click.option("--preset", type=click.Choice(list(PRESETS.keys()), case_sensitive=False), default=None, help="Apply a curated workflow preset (see `perenna presets`).")
@click.option("-e", "--engine", type=click.Choice(["kokoro", "qwen"], case_sensitive=False), default="kokoro", show_default=True, help="Local TTS backend.")
@click.option("--gpu", is_flag=True, help="Force CUDA GPU execution (fails loudly if GPU/CUDA is unavailable).")
@click.option("--cpu", is_flag=True, help="Force CPU execution even when GPU acceleration is installed.")
@click.option("--workers", default="auto", show_default=True, help="Parallel Kokoro worker count ('auto' or 1-8; stays 1 on tiny/cached runs).")
@click.option("--mode", type=click.Choice(["auto", "qa", "narrator"], case_sensitive=False), default="auto", show_default=True, help="Parsing mode: auto-detect Q&A, force Q&A, or single narrator.")
@click.option("--spoken-only", is_flag=True, help="Read only headings, blockquotes, and explicit voice blocks (skips coaching notes).")
@click.option("-v", "--voice", default=None, help="Default narrator voice (ID, saved persona, alias, or Kokoro graft/blend).")
@click.option("--q-voice", default=None, help="Interviewer/question voice override.")
@click.option("--a-voice", default=None, help="Candidate/answer voice override.")
@click.option("--speed", type=float, default=DEFAULT_SPEECH_SPEED, show_default=True, help="Base speaking speed multiplier (0.5 - 2.0).")
@click.option("--mood", default="", help="Default mood preset (curious, grounded, punchy, story, deadpan, skeptical, excited, urgent, hushed, neutral).")
@click.option("--tone", default="", help="Freeform tone instruction (drives Qwen3-TTS instruct and Kokoro pacing).")
@click.option("--language", default="English", show_default=True, help="Spoken language for Qwen3-TTS.")
@click.option("--recall", is_flag=True, help="Active recall pacing (~4s silence after each question).")
@click.option("--chime", is_flag=True, help="Insert a subtle soft chime before each new question.")
@click.option("--dynamic", is_flag=True, help="Subtly rotate delivery moods across answers to keep long sessions fresh.")
@click.option("--dialogue-contrast", is_flag=True, help="Apply subtle mood contrast to multi-word quoted dialogue in narrator mode.")
@click.option("--flow/--no-flow", default=True, show_default=True, help="Auto-apply register-locked Heart/Emma prosody grafting to lower-tier Kokoro voices.")
@click.option("--shift-pitch", is_flag=True, help="Unlock pitch-register blending on `@` grafts, `--flow`, and moods to discover new voice registers (same as `@~` per voice).")
@click.option("--no-contrast", is_flag=True, help="Disable automatic Q-vs-A mood contrast (curious vs grounded).")
@click.option("--no-blend", is_flag=True, help="Disable Kokoro mood voice-vector micro-blending.")
@click.option("--raw-audio", is_flag=True, help="Bypass the studio EQ/de-ess/compression/limiter mastering chain.")
@click.option("--no-normalize-tech", is_flag=True, help="Disable automatic tech acronym/currency/version speech normalization.")
@click.option("--strict-voices", is_flag=True, help="Fail upfront on unknown inline `<!-- voice: ... -->` directives instead of warning and falling back.")
@click.option("--split", is_flag=True, help="Also emit per-section MP3 tracks and an .m3u playlist.")
@click.option("--bitrate", default="192k", show_default=True, help="MP3 output bitrate.")
@click.option("-w", "--watch", is_flag=True, help="Watch file or directory and incrementally regenerate MP3 on save.")
@click.option("--recursive", is_flag=True, help="When target is a directory, include subdirectories.")
@click.option("--debounce", type=float, default=1.2, show_default=True, help="Watch mode quiet window in seconds.")
@click.option("--json", "json_mode", is_flag=True, help="Emit NDJSON progress/completion events on stdout for scripts and agents.")
@click.option("--status-file", type=click.Path(path_type=Path), default=None, help="Also mirror live JSON progress telemetry to this file path.")
@click.option("-q", "--quiet", is_flag=True, help="Suppress progress bar and summary output (telemetry file still updates).")
@click.option("--cache-dir", default=None, help="Override Perenna cache directory (default: PERENNA_CACHE_DIR).")
@click.option("--no-cache", is_flag=True, help="Bypass segment cache and synthesize every chunk fresh.")
@click.pass_context
def render_cmd(
    ctx: click.Context,
    target: Path,
    output_path: Path | None,
    preset: str | None,
    engine: str,
    gpu: bool,
    cpu: bool,
    workers: str,
    mode: str,
    spoken_only: bool,
    voice: str | None,
    q_voice: str | None,
    a_voice: str | None,
    speed: float,
    mood: str,
    tone: str,
    language: str,
    recall: bool,
    chime: bool,
    dynamic: bool,
    dialogue_contrast: bool,
    flow: bool,
    shift_pitch: bool,
    no_contrast: bool,
    no_blend: bool,
    raw_audio: bool,
    no_normalize_tech: bool,
    strict_voices: bool,
    split: bool,
    bitrate: str,
    watch: bool,
    recursive: bool,
    debounce: float,
    json_mode: bool,
    status_file: Path | None,
    quiet: bool,
    cache_dir: str | None,
    no_cache: bool,
) -> None:
    """Render .md, .txt, .pdf, or .epub files (or folders) to chaptered MP3."""
    device = _resolve_device_flag(gpu, cpu)
    worker_count = _parse_workers_flag(workers)
    strict_engine = ctx.get_parameter_source("engine") == ParameterSource.COMMANDLINE

    opts = _merge_preset_values(
        ctx,
        preset,
        {
            "mode": mode,
            "spoken_only": spoken_only,
            "voice": voice,
            "q_voice": q_voice,
            "a_voice": a_voice,
            "speed": speed,
            "tone": tone,
            "mood": mood,
            "recall": recall,
            "chime": chime,
            "dynamic": dynamic,
            "dialogue_contrast": dialogue_contrast,
            "flow": flow,
            "shift_pitch": shift_pitch,
            "master": not raw_audio,
            "normalize_tech": not no_normalize_tech,
        },
    )

    cfg = _build_config(
        engine=engine,
        device=device,
        mode=opts["mode"],
        spoken_only=opts["spoken_only"],
        voice=opts["voice"],
        q_voice=opts["q_voice"],
        a_voice=opts["a_voice"],
        speed=opts["speed"],
        tone=opts["tone"],
        mood=opts["mood"],
        language=language,
        recall=opts["recall"],
        chime=opts["chime"],
        dynamic=opts["dynamic"],
        auto_contrast=not no_contrast,
        blend_moods=not no_blend,
        flow=opts["flow"],
        shift_pitch=opts["shift_pitch"],
        master=opts["master"],
        normalize_tech=opts["normalize_tech"],
        dialogue_contrast=opts["dialogue_contrast"],
        strict_engine=strict_engine,
        strict_voices=strict_voices,
        split=split,
        bitrate=bitrate,
        cache_dir=cache_dir,
        no_cache=no_cache,
        workers=worker_count,
    )

    status_cb = None if (json_mode or quiet) else (lambda msg: click.echo(msg, err=True))
    rendered_cb = None if (json_mode or quiet) else _print_render_summary

    try:
        if watch:
            watch_and_render(
                target,
                cfg,
                output_path=output_path,
                recursive=recursive,
                debounce_seconds=debounce,
                show_progress=not quiet,
                json_mode=json_mode,
                status_file=status_file,
                quiet=quiet,
                on_status=status_cb,
                on_rendered=rendered_cb,
                on_error=lambda p, exc: click.echo(err_line(f"{p.name}: {exc}"), err=True),
            )
            return

        inputs = discover_inputs(target, recursive=recursive)
        if not inputs:
            raise click.ClickException(f"No supported documents found at {target}")

        if len(inputs) == 1:
            stats = render_file(
                inputs[0],
                cfg,
                output_path=output_path,
                show_progress=True,
                json_mode=json_mode,
                status_file=status_file,
                quiet=quiet,
            )
            if rendered_cb:
                rendered_cb(stats)
            return

        from perenna.backends import BackendPool

        with BackendPool(cfg, on_status=status_cb) as pool:
            for doc_path in inputs:
                stats = render_file(
                    doc_path,
                    cfg,
                    output_path=output_path if (output_path and output_path.is_dir()) else None,
                    pool=pool,
                    show_progress=True,
                    json_mode=json_mode,
                    status_file=status_file,
                    quiet=quiet,
                )
                if rendered_cb:
                    rendered_cb(stats)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


@main.command("extract")
@click.argument("target", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--out", "output_path", type=click.Path(path_type=Path), default=None, help="Destination .voice.md path (default: <stem>.voice.md beside input).")
@click.option("--mode", type=click.Choice(["narrator", "qa"], case_sensitive=False), default="narrator", show_default=True, help="Default frontmatter mode for the generated script.")
@click.option("--force", is_flag=True, help="Overwrite destination file if it already exists.")
def extract_cmd(target: Path, output_path: Path | None, mode: str, force: bool) -> None:
    """Extract .pdf, .epub, .txt, or .md into an editable .voice.md skeleton."""
    resolved = target.expanduser().resolve()
    dest = (
        output_path.expanduser().resolve()
        if output_path is not None
        else resolved.with_name(f"{resolved.stem}.voice.md")
    )
    if dest.exists() and not force:
        raise click.ClickException(
            f"Destination already exists: {dest} (pass --force to overwrite or -o to pick a new path)."
        )
    content = extract_to_voice_markdown(resolved, mode=mode.lower())
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    lines = content.count("\n")
    click.echo(ok_line(f"Extracted -> {dest} ({lines} lines)"))
    click.echo(f"  Next: edit cues (or run an AI agent with skills/perenna-script/SKILL.md on it), then run `perenna \"{dest}\"`")


@main.command("inspect")
@click.argument("target", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--preset", type=click.Choice(list(PRESETS.keys()), case_sensitive=False), default=None, help="Apply a workflow preset before inspecting.")
@click.option("-e", "--engine", type=click.Choice(["kokoro", "qwen"], case_sensitive=False), default="kokoro", show_default=True)
@click.option("--mode", type=click.Choice(["auto", "qa", "narrator"], case_sensitive=False), default="auto", show_default=True)
@click.option("--spoken-only", is_flag=True, help="Keep only headings, blockquotes, and explicit voice blocks.")
@click.option("--mood", default="", help="Default mood override.")
@click.option("--dynamic", is_flag=True, help="Enable subtle dynamic answer mood rotation.")
@click.option("--dialogue-contrast", is_flag=True, help="Enable quoted-dialogue mood contrast.")
@click.option("--flow/--no-flow", default=True, show_default=True, help="Auto-apply register-locked Heart/Emma prosody grafting to lower-tier Kokoro voices.")
@click.option("--shift-pitch", is_flag=True, help="Preview voice resolution with pitch-bending `@~` voice discovery enabled.")
@click.option("--no-contrast", is_flag=True, help="Disable automatic Q-vs-A contrast.")
@click.option("--no-normalize-tech", is_flag=True, help="Disable tech pronunciation normalization.")
@click.option("--recall", is_flag=True)
@click.option("--chime", is_flag=True)
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
@click.option("--limit", type=int, default=40, show_default=True, help="Max segments to display (0 = all).")
@click.pass_context
def inspect_cmd(
    ctx: click.Context,
    target: Path,
    preset: str | None,
    engine: str,
    mode: str,
    spoken_only: bool,
    mood: str,
    dynamic: bool,
    dialogue_contrast: bool,
    flow: bool,
    shift_pitch: bool,
    no_contrast: bool,
    no_normalize_tech: bool,
    recall: bool,
    chime: bool,
    cache_dir: str | None,
    limit: int,
) -> None:
    """Dry-run chapters, voices, moods, validation warnings, and runtime estimate."""
    from perenna.parser import _merge_frontmatter

    opts = _merge_preset_values(
        ctx,
        preset,
        {
            "mode": mode,
            "spoken_only": spoken_only,
            "voice": None,
            "mood": mood,
            "dynamic": dynamic,
            "dialogue_contrast": dialogue_contrast,
            "flow": flow,
            "normalize_tech": not no_normalize_tech,
            "recall": recall,
            "chime": chime,
            "speed": DEFAULT_SPEECH_SPEED,
        },
    )
    resolved_cache = resolve_cache_dir(Path(cache_dir) if cache_dir else None)
    cfg = RenderConfig(
        engine=engine.lower(),
        mode=opts["mode"].lower(),
        spoken_only=opts["spoken_only"],
        voice=opts["voice"],
        mood=opts["mood"],
        dynamic=opts["dynamic"],
        dialogue_contrast=opts["dialogue_contrast"],
        flow=opts["flow"],
        shift_pitch=shift_pitch,
        normalize_tech=opts["normalize_tech"],
        auto_contrast=not no_contrast,
        recall=opts["recall"],
        chime=opts["chime"],
        speed=opts["speed"],
        cache_dir=resolved_cache,
        personas=load_personas(resolved_cache),
    )
    script = inspect_file(target, cfg)
    eff_cfg = _merge_frontmatter(cfg, script.frontmatter)
    eff_cfg.personas = {**load_personas(eff_cfg.cache_dir), **eff_cfg.personas}
    stems = _custom_stems(eff_cfg.cache_dir)

    click.echo(f"Title:    {script.title}")
    click.echo(
        f"Mode:     {script.detected_mode} (spoken_only={eff_cfg.spoken_only}, "
        f"dynamic={eff_cfg.dynamic}, contrast={eff_cfg.auto_contrast})"
    )
    click.echo(f"Segments: {len(script.segments)} (skipped blocks: {script.skipped_blocks})")
    click.echo(f"Est time: ~{_format_duration(script.estimated_seconds())}")

    # Surface unknown inline voices right in inspect before a user commits to rendering.
    warnings_seen: set[str] = set()
    for seg in script.segments:
        if not seg.voice_override:
            continue
        eng = seg.effective_engine(eff_cfg.engine)
        ok_v, bad_tok, sugg = validate_voice_spec(
            seg.voice_override,
            engine=eng,
            custom_voices=stems,
            cast_names=eff_cfg.cast.keys(),
            persona_names=eff_cfg.personas.keys(),
        )
        if not ok_v and f"{eng}:{seg.voice_override.lower()}" not in warnings_seen:
            warnings_seen.add(f"{eng}:{seg.voice_override.lower()}")
            hint = f" (did you mean: {', '.join(sugg)}?)" if sugg else ""
            click.echo(warn_line(f"Line {seg.source_line}: voice '{bad_tok}' not found{hint}"))

    click.echo(paint("-" * 72, "dim"))

    shown = script.segments if limit <= 0 else script.segments[:limit]
    for idx, seg in enumerate(shown, start=1):
        eng = seg.effective_engine(eff_cfg.engine)
        persona = eff_cfg.resolve_persona(seg.role, seg.voice_override)
        eff_mood = seg.mood or (str(persona.mood) if persona is not None and getattr(persona, "mood", "") else "")
        eff_speed = seg.speed
        if (
            persona is not None
            and getattr(persona, "speed", None) is not None
            and abs(eff_speed - eff_cfg.speed) < 1e-6
            and (abs(eff_cfg.speed - DEFAULT_SPEECH_SPEED) < 1e-6 or bool(seg.voice_override))
        ):
            eff_speed = float(persona.speed)
        voice = eff_cfg.resolve_voice(eng, seg.role, seg.voice_override)
        tags: list[str] = [f"{eng}:{voice}", f"{eff_speed:.2f}x"]
        if eff_mood:
            tags.append(f"mood={eff_mood}")
        if abs(seg.pitch) > 1e-4:
            tags.append(f"pitch={seg.pitch:+.1f}")
        if seg.tone:
            tags.append(f"tone={seg.tone}")
        if seg.stress_terms:
            tags.append(f"stress={list(seg.stress_terms)}")
        if seg.pause_before_ms:
            tags.append(f"+{seg.pause_before_ms}ms pre")
        if seg.pause_after_ms:
            tags.append(f"+{seg.pause_after_ms}ms post")
        if seg.chime_before:
            tags.append("chime")
        if seg.chapter_title:
            click.echo(f"\n{paint('[Chapter]', 'bold', 'cyan')} {seg.chapter_title}")
        click.echo(f"  {idx:03d} ({', '.join(tags)})")
        click.echo(f"      {seg.text}")

    if limit > 0 and len(script.segments) > limit:
        click.echo(f"\n... ({len(script.segments) - limit} more segments; pass --limit 0 to show all)")


@main.command("presets")
def presets_cmd() -> None:
    """Show workflow presets and signature Kokoro voice grafts."""
    click.echo(header("Perenna Workflow Presets", "Pass --preset <name> and override any single flag on the CLI"))
    for spec in PRESETS.values():
        click.echo(f"  {paint(f'{spec.name:<12}', 'bold', 'mint')} {spec.summary}")
        click.echo(f"               {paint(spec.example, 'dim')}")

    click.echo(section("Kokoro Voice Algebra: `@` (OG pitch locked) | `@~` (pitch-shift discovery) | `+` (timbre mix)"))
    combos = (
        ("am_onyx@0.28*af_heart", "OG ~87 Hz Onyx grit preserved + clean Heart cadence"),
        ("am_michael@0.4*af_heart", "OG Michael register locked + natural Heart flow (`male-flow`)"),
        ("bm_george@0.35*bf_emma+0.12*af_heart", "Crisp UK male with OG pitch locked + lifted phrasing"),
        ("af_heart@0.4*bf_emma", "Warm Heart timbre projected with dry studio poise (`female-studio`)"),
        ("am_onyx@~0.3*af_heart", "Pitch-shift discovery: warmer mid-gravel baritone (~112 Hz)"),
        ("0.75*am_onyx+0.25*am_fenrir@~0.28*af_heart", "Custom blended dark timbre + pitch-bent brand-new voice"),
        ("af_bella@~0.3*af_aoede", "Pitch-shift discovery: warm, calm alto with crisp phrasing"),
    )
    for expr, desc in combos:
        click.echo(f"  {paint(f'{expr:<44}', 'cyan')} {desc}")
    click.echo(f"\n  {paint('Tip:', 'bold')} Mix, audition live, and save reusable personas with `perenna persona`.")


@main.group("persona", invoke_without_command=True)
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
@click.pass_context
def persona_group(ctx: click.Context, cache_dir: str | None) -> None:
    """Interactive Voice Persona Studio (mix, audition live, save)."""
    ctx.ensure_object(dict)
    ctx.obj["cache_dir"] = cache_dir
    if ctx.invoked_subcommand is None:
        _run_persona_lab(cache_dir=cache_dir)


@persona_group.command("lab")
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
@click.pass_context
def persona_lab_cmd(ctx: click.Context, cache_dir: str | None) -> None:
    """Launch the interactive Kokoro voice mixing & live audition playground."""
    _run_persona_lab(cache_dir=cache_dir or ctx.obj.get("cache_dir"))


@persona_group.command("list")
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
@click.pass_context
def persona_list_cmd(ctx: click.Context, cache_dir: str | None) -> None:
    """List all saved reusable voice personas."""
    cd = cache_dir or ctx.obj.get("cache_dir")
    resolved = resolve_cache_dir(Path(cd) if cd else None)
    personas = load_personas(resolved, include_global=(cd is None))
    click.echo(header("Saved Voice Personas", f"Store: {_persona_store_path(cd)}"))
    if not personas:
        click.echo("  No saved personas yet.")
        click.echo("  Start the playground with `perenna persona` or save directly:")
        click.echo("    perenna persona save noir \"0.6*am_fenrir+0.4*am_michael@0.5*af_heart\" --mood deadpan")
        return
    for spec in sorted(personas.values(), key=lambda p: p.name.lower()):
        meta: list[str] = []
        if spec.mood:
            meta.append(f"mood={spec.mood}")
        if spec.speed is not None:
            meta.append(f"speed={spec.speed:.2f}x")
        if spec.qwen_voice:
            meta.append(f"qwen={spec.qwen_voice}")
        suffix = f" ({', '.join(meta)})" if meta else ""
        click.echo(f"  {paint(f'{spec.name:<18}', 'bold', 'mint')} {paint(spec.voice, 'cyan')}{suffix}")
        if spec.notes:
            click.echo(f"                     {paint(spec.notes, 'dim')}")


@persona_group.command("save")
@click.argument("name")
@click.argument("voice_expr")
@click.option("--mood", default="", help="Optional default mood for this persona.")
@click.option("--speed", type=float, default=None, help="Optional default speed multiplier (0.5 - 2.0).")
@click.option("--qwen", "qwen_voice", default="", help="Optional Qwen3-TTS speaker pairing (e.g. Ryan, Serena, Uncle_Fu).")
@click.option("--notes", default="", help="Short description for `perenna persona list`.")
@click.option("--cache-dir", default=None, help="Save inside this cache dir instead of ~/.config/perenna/personas.yml.")
@click.pass_context
def persona_save_cmd(
    ctx: click.Context,
    name: str,
    voice_expr: str,
    mood: str,
    speed: float | None,
    qwen_voice: str,
    notes: str,
    cache_dir: str | None,
) -> None:
    """Save a custom Kokoro voice mix/graft as a reusable named persona."""
    cd = cache_dir or ctx.obj.get("cache_dir")
    resolved = resolve_cache_dir(Path(cd) if cd else None)
    ok_v, bad_tok, sugg = validate_voice_spec(
        voice_expr,
        engine="kokoro",
        custom_voices=_custom_stems(resolved),
    )
    if not ok_v:
        hint = f" (did you mean: {', '.join(sugg)}?)" if sugg else ""
        raise click.ClickException(f"Unknown Kokoro voice '{bad_tok}' in '{voice_expr}'{hint}.")

    gender_warn = check_cross_gender_timbre_warning(voice_expr)
    if gender_warn:
        click.echo(warn_line(gender_warn))

    if speed is not None and not (0.5 <= speed <= 2.0):
        raise click.ClickException("Speed must be between 0.5 and 2.0.")

    if not qwen_voice:
        qwen_voice = "Serena" if infer_voice_gender(voice_expr) == "female" else "Ryan"

    spec = PersonaSpec(
        name=name.strip(),
        voice=voice_expr.strip(),
        mood=mood.strip().lower(),
        speed=speed,
        qwen_voice=qwen_voice.strip(),
        notes=notes.strip(),
    )
    try:
        dest = save_persona(spec, target_path=_persona_store_path(cd))
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(ok_line(f"Saved persona '{spec.name}' -> {dest}"))
    click.echo(f"  Use in CLI:    perenna notes.md --voice {spec.name}")
    click.echo(f"  Use in script: <!-- voice: {spec.name} -->")


@persona_group.command("test")
@click.argument("name")
@click.option("--text", default=None, help="Custom sample line to speak.")
@click.option("--mood", default="", help="Override persona mood for this audition.")
@click.option("--play", is_flag=True, help="Play immediately on local speakers.")
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
@click.pass_context
def persona_test_cmd(
    ctx: click.Context,
    name: str,
    text: str | None,
    mood: str,
    play: bool,
    cache_dir: str | None,
) -> None:
    """Render (and optionally play) a saved persona or raw voice expression."""
    cd = cache_dir or ctx.obj.get("cache_dir")
    resolved = resolve_cache_dir(Path(cd) if cd else None)
    cfg = RenderConfig(
        engine="kokoro",
        cache_dir=resolved,
        qwen_python=resolve_qwen_python(),
        personas=load_personas(resolved, include_global=(cd is None)),
    )
    try:
        item = preview_single_voice(
            name,
            cfg,
            mood=mood,
            text=text,
            play=play,
            on_status=lambda m: click.echo(m, err=True),
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    tag = "cached" if item.cached else "new"
    click.echo(ok_line(f"{item.label} ({item.duration_seconds:.1f}s, {tag}) -> {item.mp3_path}"))


@persona_group.command("delete")
@click.argument("name")
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
@click.pass_context
def persona_delete_cmd(ctx: click.Context, name: str, cache_dir: str | None) -> None:
    """Delete a saved persona by name."""
    cd = cache_dir or ctx.obj.get("cache_dir")
    deleted = delete_persona(name, target_path=_persona_store_path(cd))
    if not deleted:
        raise click.ClickException(f"Persona '{name}' not found in {_persona_store_path(cd)}.")
    click.echo(ok_line(f"Deleted persona '{name}'."))


def _run_persona_lab(*, cache_dir: str | None = None) -> None:
    """Interactive Kokoro voice mixer, live speaker previewer, and persona saver."""
    resolved = resolve_cache_dir(Path(cache_dir) if cache_dir else None)
    stems = _custom_stems(resolved)

    click.echo(header("Perenna Persona Studio (Kokoro Voice Lab)", "Upgrade OG voices, bend pitch to discover new ones, listen live, and save"))
    click.echo("  Three operators to know:")
    click.echo(f"    {paint('+', 'bold', 'cyan')}   {paint('Timbre Mix [:128]', 'bold')}         Blend two vocal tracts (e.g. `0.7*am_onyx+0.3*am_fenrir`) for a new texture.")
    click.echo(f"    {paint('@', 'bold', 'mint')}   {paint('OG Upgrade [128:]', 'bold')}         Lock OG high/low pitch register, graft donor cadence & feeling (default).")
    click.echo(f"    {paint('@~', 'bold', 'amber')}  {paint('Pitch-Shift Discovery', 'bold')}     Unlock pitch blending (`am_onyx@~0.35*af_heart`) to invent brand-new voices.")
    click.echo("")
    click.echo("  Curated voices to mix from:")
    click.echo("    US Male:    am_onyx (D, 88Hz grit), am_michael (C+, steady), am_fenrir (C+, deep), am_puck (C+, lively)")
    click.echo("    UK Male:    bm_george (C, crisp), bm_fable (C, storyteller), bm_lewis (D+, 91Hz formal)")
    click.echo("    US Female:  af_heart (A, gold flow), af_bella (A-, warm soothing), af_aoede (C+, calm), af_nicole (B-, husky)")
    click.echo("    UK Female:  bf_emma (B-, studio crisp), bf_isabella (C, warm)")
    click.echo("")

    saved_personas = load_personas(resolved, include_global=(cache_dir is None))
    sample_line = "Latency dropped four times once we bounded the queue and moved replay off the critical path."

    while True:
        use_flow_preview = True
        base = click.prompt("  Base timbre voice (saved persona, voice ID, or full expr)", default="am_michael").strip()
        saved_match = saved_personas.get(base.lower())
        if saved_match is not None:
            click.echo(f"  Loaded saved persona '{saved_match.name}': {paint(saved_match.voice, 'cyan')}")
            expr = saved_match.voice
            use_flow_preview = "@" in expr or "+" in expr
        elif "@" in base or "+" in base:
            ok_e, bad_e, sugg_e = validate_voice_spec(base, engine="kokoro", custom_voices=stems)
            if not ok_e:
                hint = f" (did you mean: {', '.join(sugg_e)}?)" if sugg_e else ""
                click.echo(err_line(f"Invalid voice expression '{bad_e}'{hint}. Try again."))
                continue
            gw = check_cross_gender_timbre_warning(base)
            if gw:
                click.echo(warn_line(gw))
            expr = base
        else:
            ok_b, bad_b, sugg_b = validate_voice_spec(base, engine="kokoro", custom_voices=stems)
            if not ok_b:
                hint = f" (did you mean: {', '.join(sugg_b)}?)" if sugg_b else ""
                click.echo(err_line(f"Unknown voice '{bad_b}'{hint}. Try again."))
                continue
            blend_v = click.prompt("  Optional 2nd timbre voice to blend (Enter to skip)", default="", show_default=False).strip()
            timbre_part = base
            if blend_v:
                ok_2, bad_2, sugg_2 = validate_voice_spec(blend_v, engine="kokoro", custom_voices=stems)
                if not ok_2:
                    hint = f" (did you mean: {', '.join(sugg_2)}?)" if sugg_2 else ""
                    click.echo(err_line(f"Unknown voice '{bad_2}'{hint}. Skipping 2nd timbre."))
                else:
                    w2 = click.prompt(f"  Weight for {blend_v} (0.1 - 0.8)", type=float, default=0.35)
                    w2 = max(0.05, min(0.95, w2))
                    w1 = round(1.0 - w2, 2)
                    timbre_part = f"{w1:.2g}*{base}+{w2:.2g}*{blend_v}"
                    gender_warn = check_cross_gender_timbre_warning(timbre_part)
                    if gender_warn:
                        click.echo(warn_line(gender_warn))

            graft_v = click.prompt("  Prosody graft donor after `@` (Enter for none)", default="af_heart").strip()
            if graft_v:
                ok_g, bad_g, sugg_g = validate_voice_spec(graft_v, engine="kokoro", custom_voices=stems)
                if not ok_g:
                    hint = f" (did you mean: {', '.join(sugg_g)}?)" if sugg_g else ""
                    click.echo(err_line(f"Unknown graft voice '{bad_g}'{hint}. Skipping graft."))
                    expr = timbre_part
                    use_flow_preview = False
                else:
                    gw = click.prompt(f"  Prosody graft strength for {graft_v} (0.1 - 1.0)", type=float, default=0.4)
                    gw = max(0.05, min(1.0, gw))
                    allow_shift = click.confirm("  Allow pitch shift to discover a new voice register (@~)? (N keeps OG pitch locked)", default=False)
                    op = "@~" if allow_shift else "@"
                    expr = f"{timbre_part}{op}{graft_v}" if gw >= 0.99 else f"{timbre_part}{op}{gw:.2g}*{graft_v}"
            else:
                expr = timbre_part
                use_flow_preview = False

        default_mood = saved_match.mood if (saved_match is not None and saved_match.mood) else "grounded"
        default_spd = (
            float(saved_match.speed)
            if (saved_match is not None and saved_match.speed is not None)
            else DEFAULT_SPEECH_SPEED
        )
        mood = click.prompt("  Default mood (grounded/story/deadpan/punchy/curious/hushed or Enter)", default=default_mood).strip().lower()
        speed = click.prompt("  Default speed (0.75 - 1.25)", type=float, default=default_spd)
        speed = max(0.5, min(2.0, speed))

        click.echo(f"\n  {paint('Recipe:', 'bold')} {paint(expr, 'cyan')} | mood={mood or 'none'} | speed={speed:.2f}x")

        while True:
            action = click.prompt("  Action: [p] play preview, [t] edit test line, [s] save persona, [r] remix, [q] quit", default="p").strip().lower()
            if action == "p":
                cfg = RenderConfig(
                    engine="kokoro",
                    speed=speed,
                    flow=use_flow_preview,
                    cache_dir=resolved,
                    qwen_python=resolve_qwen_python(),
                )
                try:
                    item = preview_single_voice(
                        expr,
                        cfg,
                        mood=mood,
                        text=sample_line,
                        play=True,
                        on_status=lambda m: click.echo(m, err=True),
                    )
                    click.echo(ok_line(f"Played ({item.duration_seconds:.1f}s) -> {item.mp3_path}"))
                except Exception as exc:
                    click.echo(err_line(str(exc)))
            elif action == "t":
                sample_line = click.prompt("  Sample line", default=sample_line).strip() or sample_line
            elif action == "s":
                pname = click.prompt("  Save persona name (e.g. noir_detective, calm_founder)").strip()
                notes = click.prompt("  Short note (optional)", default="", show_default=False).strip()
                qwen_default = "Serena" if infer_voice_gender(expr) == "female" else "Ryan"
                qwen_spk = click.prompt("  Qwen fallback speaker", default=qwen_default).strip() or qwen_default
                try:
                    dest = save_persona(
                        PersonaSpec(
                            name=pname,
                            voice=expr,
                            mood=mood,
                            speed=speed,
                            qwen_voice=qwen_spk,
                            notes=notes,
                        ),
                        target_path=_persona_store_path(cache_dir),
                    )
                    click.echo(ok_line(f"Saved '{pname}' -> {dest}"))
                    click.echo(f"  Use anywhere: `perenna notes.md --voice {pname}` or `<!-- voice: {pname} -->`")
                except ValueError as exc:
                    click.echo(err_line(str(exc)))
            elif action == "r":
                break
            elif action == "q":
                return


@main.command("voices")
@click.option("--all", "show_all", is_flag=True, help="Show all 28 English Kokoro voices (and all 9 Qwen speakers).")
@click.option("--preview", is_flag=True, help="Render cached per-voice MP3s + a chaptered audition reel and print all paths.")
@click.option("-e", "--engine", type=click.Choice(["kokoro", "qwen"], case_sensitive=False), default="kokoro", show_default=True, help="Engine to render previews for when --preview is set.")
@click.option("--gpu", is_flag=True, help="Force CUDA GPU when rendering previews.")
@click.option("--cpu", is_flag=True, help="Force CPU when rendering previews.")
@click.option("--flow/--no-flow", default=True, show_default=True, help="Auto-apply register-locked Heart/Emma prosody grafting to lower-tier Kokoro voices.")
@click.option("--shift-pitch", is_flag=True, help="Unlock pitch-register blending on `@` grafts, `--flow`, and moods during `--preview`.")
@click.option("--mood", default="", help="Optional mood to apply across the preview reel.")
@click.option("--play", is_flag=True, help="Play the audition reel on local speakers after generating.")
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
def voices_cmd(
    show_all: bool,
    preview: bool,
    engine: str,
    gpu: bool,
    cpu: bool,
    flow: bool,
    shift_pitch: bool,
    mood: str,
    play: bool,
    cache_dir: str | None,
) -> None:
    """List voices, saved personas, and moods - or render audition reels."""
    resolved = resolve_cache_dir(Path(cache_dir) if cache_dir else None)
    if preview:
        device = _resolve_device_flag(gpu, cpu)
        cfg = RenderConfig(
            engine=engine.lower(),
            device=device,
            flow=flow,
            shift_pitch=shift_pitch,
            cache_dir=resolved,
            qwen_python=resolve_qwen_python(),
        )
        reel = generate_audition_reel(
            cfg,
            show_all=show_all,
            mood=mood,
            play=play,
            on_status=lambda m: click.echo(m, err=True),
        )
        click.echo(f"\nAudition reel ({_format_duration(reel.total_duration_seconds)}, {len(reel.items)} voices):")
        click.echo(f"  {reel.reel_path}")
        click.echo("\nIndividual voice preview MP3s:")
        for item in reel.items:
            tag = "cached" if item.cached else "new"
            click.echo(f"  {item.voice_id:14s} ({item.duration_seconds:4.1f}s, {tag:6s}) -> {item.mp3_path}")
        return

    click.echo(header("Perenna Voice Catalog", "Use any voice ID, alias, saved persona, or Kokoro graft in CLI or scripts"))

    saved_personas = load_personas(resolved, include_global=(cache_dir is None))
    if saved_personas:
        click.echo(section("Saved Personas (`perenna persona`)"))
        for spec in sorted(saved_personas.values(), key=lambda p: p.name.lower()):
            mood_bit = f" [{spec.mood}]" if spec.mood else ""
            click.echo(f"  {paint(f'{spec.name:<14}', 'bold', 'mint')} {spec.voice}{mood_bit}")

    click.echo(section("Role & Semantic Voice Triggers"))
    for role in ("narrator", "interviewer", "candidate"):
        click.echo(f"  {role:14s} kokoro={KOKORO_ROLE_VOICES[role]:25s} qwen={QWEN_ROLE_VOICES[role]}")
    for alias in SEMANTIC_VOICE_ALIASES:
        click.echo(f"  {alias:14s} kokoro={KOKORO_ROLE_VOICES[alias]:25s} qwen={QWEN_ROLE_VOICES[alias]}")

    click.echo(section("Built-In Moods (`<!-- mood: ... -->` or `--mood`)"))
    for prof in MOOD_PROFILES:
        aliases = f" (aliases: {', '.join(prof.aliases)})" if prof.aliases else ""
        click.echo(f"  {prof.name:12s} {prof.description}{aliases}")

    kokoro_list = KOKORO_ENGLISH_VOICES if show_all else [v for v in KOKORO_ENGLISH_VOICES if v.curated]
    label = "All 28 English Kokoro-82M Voices" if show_all else "Curated Kokoro-82M Voices (pass --all for all 28)"
    click.echo(section(label))
    for v in kokoro_list:
        grade_tag = f"{v.grade:2s}" if v.grade else "  "
        click.echo(f"  {v.voice_id:14s} [{v.accent} {v.gender:6s} | {grade_tag}] {v.summary}")

    qwen_list = QWEN_VOICE_CATALOG if show_all else [v for v in QWEN_VOICE_CATALOG if v.curated]
    click.echo(section("Qwen3-TTS 0.6B CustomVoice Speakers"))
    for v in qwen_list:
        click.echo(f"  {v.voice_id:14s} [{v.accent:6s} {v.gender:6s}] {v.summary}")

    custom_dir = resolved / "kokoro" / "custom"
    custom_voices = KokoroBackend(resolved).list_custom_voices()
    if custom_voices:
        click.echo(section(f"Custom Kokoro Voicepacks ({custom_dir})"))
        click.echo("  " + ", ".join(custom_voices))

    click.echo(
        f"\n  {paint('Tips:', 'bold')} Mix and save custom personas with `perenna persona`, "
        "audition live with `perenna preview \"am_michael@0.5*af_heart\" --play`, "
        "or render a full reel with `perenna voices --preview`."
    )


@main.command("preview")
@click.argument("voice")
@click.option("-e", "--engine", type=click.Choice(["kokoro", "qwen"], case_sensitive=False), default="kokoro", show_default=True)
@click.option("--gpu", is_flag=True, help="Force CUDA GPU execution.")
@click.option("--cpu", is_flag=True, help="Force CPU execution.")
@click.option("--flow/--no-flow", default=True, show_default=True, help="Auto-apply register-locked Heart/Emma prosody grafting to lower-tier Kokoro voices.")
@click.option("--shift-pitch", is_flag=True, help="Unlock pitch-register blending on `@` grafts, `--flow`, and moods for voice discovery.")
@click.option("--mood", default="", help="Test a named mood (e.g. skeptical, deadpan, punchy, story, hushed).")
@click.option("--tone", default="", help="Test a freeform tone instruction.")
@click.option("--text", default=None, help="Custom sentence to speak instead of the default intro.")
@click.option("--speed", type=float, default=DEFAULT_SPEECH_SPEED, show_default=True)
@click.option("--no-blend", is_flag=True, help="Disable Kokoro mood voice-vector micro-blending.")
@click.option("--raw-audio", is_flag=True, help="Bypass studio mastering on the preview clip.")
@click.option("--play", is_flag=True, help="Play the rendered preview directly on your speakers.")
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
def preview_cmd(
    voice: str,
    engine: str,
    gpu: bool,
    cpu: bool,
    flow: bool,
    shift_pitch: bool,
    mood: str,
    tone: str,
    text: str | None,
    speed: float,
    no_blend: bool,
    raw_audio: bool,
    play: bool,
    cache_dir: str | None,
) -> None:
    """Audition any voice, saved persona, custom blend/graft, or mood live."""
    device = _resolve_device_flag(gpu, cpu)
    resolved = resolve_cache_dir(Path(cache_dir) if cache_dir else None)
    gender_warn = check_cross_gender_timbre_warning(voice) if engine.lower() == "kokoro" else None
    if gender_warn:
        click.echo(warn_line(gender_warn), err=True)

    cfg = RenderConfig(
        engine=engine.lower(),
        device=device,
        flow=flow,
        shift_pitch=shift_pitch,
        speed=speed,
        blend_moods=not no_blend,
        master=not raw_audio,
        cache_dir=resolved,
        qwen_python=resolve_qwen_python(),
        personas=load_personas(resolved, include_global=(cache_dir is None)),
    )
    try:
        item = preview_single_voice(
            voice,
            cfg,
            mood=mood,
            tone=tone,
            text=text,
            play=play,
            on_status=lambda m: click.echo(m, err=True),
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    tag = "cached" if item.cached else "new"
    click.echo(f"{item.label} ({item.duration_seconds:.1f}s, {tag}) -> {item.mp3_path}")


@main.command("doctor")
@click.option("--json", "as_json", is_flag=True, help="Output diagnostics as machine-readable JSON.")
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
def doctor_cmd(as_json: bool, cache_dir: str | None) -> None:
    """Inspect CPU cores, NVIDIA GPU/CUDA readiness, engines, ffmpeg, and disk."""
    root = resolve_cache_dir(Path(cache_dir) if cache_dir else None)
    report = run_doctor(root)

    if as_json:
        payload = {
            "os": report.os_label,
            "python": report.python_version,
            "physical_cores": report.physical_cores,
            "logical_cores": report.logical_cores,
            "gpu": asdict(report.gpu) if report.gpu else None,
            "ort_providers": report.ort_providers,
            "cuda_lib_dirs": [str(p) for p in report.cuda_lib_dirs],
            "kokoro_weights_ready": report.kokoro_weights_ready,
            "qwen_python": str(report.qwen_python) if report.qwen_python else None,
            "ffmpeg": report.ffmpeg_path,
            "cache_dir": str(report.cache_dir),
            "cache_free_gb": round(report.cache_free_gb, 2),
            "warnings": report.warnings,
        }
        click.echo(json.dumps(payload, indent=2))
        return

    click.echo(header(f"Perenna {__version__} - {__codename__} | Diagnostics"))
    click.echo(kv("OS / Python:", f"{report.os_label} | Python {report.python_version}"))
    click.echo(kv("CPU Cores:", f"{report.physical_cores} physical / {report.logical_cores} logical"))
    if report.gpu:
        g = report.gpu
        click.echo(
            kv(
                "NVIDIA GPU:",
                f"{g.name} ({g.arch_family} {g.sm_label}, {g.vram_mib} MiB VRAM, driver {g.driver_version})",
                tone="mint",
            )
        )
        click.echo(kv("Recommended:", f"{g.recommended_ort_spec} | Qwen dtype: {g.qwen_dtype}"))
    else:
        click.echo(kv("NVIDIA GPU:", "none detected via nvidia-smi (Kokoro CPU default)"))
    click.echo(kv("ORT Providers:", ", ".join(report.ort_providers) or "unavailable"))
    if report.cuda_lib_dirs:
        click.echo(kv("CUDA Libs:", f"{report.cuda_lib_dirs[0]} ({len(report.cuda_lib_dirs)} dir)"))
    else:
        click.echo(kv("CUDA Libs:", "none auto-discovered"))
    click.echo(kv("Kokoro Model:", "ready" if report.kokoro_weights_ready else "not downloaded yet", tone="mint" if report.kokoro_weights_ready else "amber"))
    click.echo(kv("Qwen Worker:", str(report.qwen_python) if report.qwen_python else "not installed"))
    click.echo(kv("ffmpeg:", report.ffmpeg_path))
    click.echo(kv("Cache Dir:", f"{report.cache_dir} ({report.cache_free_gb:.1f} GB free)"))

    if report.warnings:
        click.echo(section("Notes"))
        for w in report.warnings:
            click.echo(f"  {warn_line(w)}")
    else:
        click.echo(f"\n{ok_line('Status: all checks passed.')}")


@main.command("status")
@click.option("--json", "as_json", is_flag=True, help="Output recent/active jobs as JSON (for AI agents and scripts).")
@click.option("--limit", type=int, default=10, show_default=True, help="Maximum number of recent jobs to show.")
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
def status_cmd(as_json: bool, limit: int, cache_dir: str | None) -> None:
    """Inspect active or recently completed background render jobs."""
    root = resolve_cache_dir(Path(cache_dir) if cache_dir else None)
    jobs = list_recent_jobs(root, limit=limit)
    if as_json:
        click.echo(json.dumps(jobs, indent=2))
        return
    click.echo(header("Perenna Render Jobs", f"Telemetry: {root / 'status'}"))
    if not jobs:
        click.echo("  No recent Perenna jobs recorded.")
        return
    for job in jobs:
        jid = str(job.get("job_id", ""))[:10]
        st = str(job.get("status", "unknown"))
        pct = float(job.get("percent", 0.0))
        comp = int(job.get("completed", 0))
        tot = int(job.get("total", 0))
        spd = job.get("realtime_speed")
        spd_txt = f"{spd:.1f}x" if isinstance(spd, (int, float)) else "--"
        dev = str(job.get("device", ""))
        out_name = Path(str(job.get("output_path", ""))).name
        st_color = "mint" if st == "completed" else ("red" if st == "failed" else "cyan")
        click.echo(f"  {paint(jid, 'dim')}  {paint(f'{st:9s}', st_color)}  {pct:5.1f}% ({comp}/{tot})  {spd_txt:6s}  {dev:20s}  {out_name}")


@main.command("cache")
@click.option("--clear", is_flag=True, help="Delete cached WAV audio segments (keeps downloaded model weights).")
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
def cache_cmd(clear: bool, cache_dir: str | None) -> None:
    """Inspect or wipe the SHA-256 audio segment cache."""
    root = resolve_cache_dir(Path(cache_dir) if cache_dir else None)
    cache = SegmentCache(root)
    if clear:
        removed = cache.clear()
        click.echo(ok_line(f"Cleared {removed} cached audio segments in {cache.directory}"))
        return

    st = cache.stats()
    mb = st.total_bytes / (1024 * 1024)
    click.echo(f"Cache root:  {root}")
    click.echo(f"Segments:    {st.count} files ({mb:.2f} MB) in {st.directory}")
    kokoro_model = root / "kokoro" / "kokoro-v1.0.onnx"
    click.echo(f"Kokoro ONNX: {'installed' if kokoro_model.exists() else 'not downloaded yet'}")
    qwen_py = resolve_qwen_python()
    cuda_dirs = resolve_cuda_lib_dirs(qwen_py)
    ort_providers: list[str] = []
    try:
        import onnxruntime as ort

        ort_providers = list(ort.get_available_providers())
    except Exception:
        pass
    has_cuda_ep = "CUDAExecutionProvider" in ort_providers
    if has_cuda_ep and cuda_dirs:
        click.echo(f"Kokoro GPU:  ready (CUDAExecutionProvider, {len(cuda_dirs)} CUDA lib dir)")
    elif has_cuda_ep:
        click.echo("Kokoro GPU:  onnxruntime-gpu installed (CUDA libs from system PATH)")
    else:
        click.echo("Kokoro GPU:  CPU only (run `perenna setup gpu` on NVIDIA machines)")
    click.echo(f"Qwen worker: {qwen_py if qwen_py else 'not configured (run `perenna setup qwen`)'}")


@main.command("setup")
@click.argument("target", type=click.Choice(["kokoro", "gpu", "qwen", "all"], case_sensitive=False))
@click.option("--cache-dir", default=None, help="Override Perenna cache directory.")
@click.option("--cuda-index", default="auto", show_default=True, help="PyTorch wheel index URL for Qwen setup ('auto' picks cu124 for Pascal..Ada, cu128 for Blackwell).")
@click.option("--ort-version", default="auto", show_default=True, help="onnxruntime-gpu version for `setup gpu` ('auto' picks 1.26.0 for sm_60..sm_90, 'latest' for Blackwell).")
@click.option("--refresh", is_flag=True, help="Force re-download of Kokoro ONNX model and voicepack weights.")
@click.option("--allow-cpu", is_flag=True, help="Allow installing Qwen3-TTS on a CPU-only host without an NVIDIA GPU (slow).")
@click.option("--force", is_flag=True, help="Bypass NVIDIA GPU / driver safety checks.")
def setup_cmd(
    target: str,
    cache_dir: str | None,
    cuda_index: str,
    ort_version: str,
    refresh: bool,
    allow_cpu: bool,
    force: bool,
) -> None:
    """Download Kokoro weights, enable guarded CUDA GPU, or provision Qwen3-TTS."""
    root = resolve_cache_dir(Path(cache_dir) if cache_dir else None)
    configure_ml_env(root)
    want = target.lower()

    pip_env = os.environ.copy()
    pip_cache = root / "pip"
    tmp_dir = root / "tmp"
    pip_cache.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pip_env["PIP_CACHE_DIR"] = str(pip_cache)
    pip_env["TMP"] = str(tmp_dir)
    pip_env["TEMP"] = str(tmp_dir)
    pip_env["HF_HOME"] = str(root / "hf")
    pip_env["HUGGINGFACE_HUB_CACHE"] = str(root / "hf" / "hub")
    pip_env["TORCH_HOME"] = str(root / "torch")

    gpu = detect_nvidia_gpu()

    if want in ("kokoro", "all"):
        backend = KokoroBackend(root, on_status=lambda m: click.echo(m, err=True))
        model_p, voices_p = backend.ensure_weights(refresh=refresh)
        click.echo(ok_line(f"Kokoro ready: {model_p.name}, {voices_p.name}"))

    if want in ("gpu", "all"):
        ok, reason = validate_gpu_for_kokoro(gpu)
        if not ok and not force:
            if want == "gpu":
                raise click.ClickException(f"{reason} (Pass --force to override.)")
            click.echo(warn_line(f"Skipping Kokoro GPU setup: {reason}"))
        else:
            click.echo(ok_line(reason))
            if ort_version.strip().lower() == "auto":
                ort_spec = gpu.recommended_ort_spec if gpu is not None else "onnxruntime-gpu==1.26.0"
            elif ort_version.strip().lower() == "latest":
                ort_spec = "onnxruntime-gpu"
            else:
                ort_spec = f"onnxruntime-gpu=={ort_version.strip()}"

            click.echo(f"Swapping CPU onnxruntime -> {ort_spec} in {Path(sys.executable).parent.parent} ...")
            subprocess.run(
                [sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime", "onnxruntime-directml"],
                check=False,
                env=pip_env,
            )
            try:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "--upgrade", ort_spec],
                    check=True,
                    env=pip_env,
                )
            except subprocess.CalledProcessError as exc:
                click.echo(warn_line(f"Install of {ort_spec} failed; restoring CPU onnxruntime so Perenna stays working..."), err=True)
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "--upgrade", "onnxruntime"],
                    check=False,
                    env=pip_env,
                )
                raise click.ClickException(
                    f"Failed to install {ort_spec} (restored CPU onnxruntime). Check network/CUDA compatibility and retry."
                ) from exc

            existing_cuda = resolve_cuda_lib_dirs(resolve_qwen_python())
            if has_complete_cuda_runtime(existing_cuda) and (gpu is None or gpu.compute_cap < (10, 0)):
                click.echo(ok_line(f"Reusing existing CUDA + cuDNN libraries in {existing_cuda[0]}"))
            else:
                cuda_wheels = (
                    gpu.recommended_cuda_wheels
                    if gpu is not None
                    else (
                        "nvidia-cuda-runtime-cu12",
                        "nvidia-cublas-cu12",
                        "nvidia-cudnn-cu12",
                        "nvidia-cufft-cu12",
                    )
                )
                click.echo(f"Installing lightweight CUDA runtime wheels ({', '.join(cuda_wheels)})...")
                try:
                    subprocess.run(
                        [sys.executable, "-m", "pip", "install", "--upgrade", *cuda_wheels],
                        check=True,
                        env=pip_env,
                    )
                except subprocess.CalledProcessError as exc:
                    click.echo(
                        warn_line("CUDA wheel install failed; restoring CPU onnxruntime so Perenna stays working..."),
                        err=True,
                    )
                    subprocess.run(
                        [sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime-gpu"],
                        check=False,
                        env=pip_env,
                    )
                    subprocess.run(
                        [sys.executable, "-m", "pip", "install", "--upgrade", "onnxruntime"],
                        check=False,
                        env=pip_env,
                    )
                    raise click.ClickException(
                        "Failed to install NVIDIA CUDA/cuDNN runtime wheels (restored CPU onnxruntime)."
                    ) from exc
            click.echo(ok_line("Kokoro GPU ready (supports both CUDA GPU and --cpu from the same environment)."))

    if want in ("qwen", "all"):
        ok, reason = validate_gpu_for_qwen(gpu, allow_cpu=allow_cpu)
        if not ok and not force:
            if want == "qwen":
                raise click.ClickException(reason)
            click.echo(warn_line(f"Skipping Qwen3-TTS setup: {reason}"))
        else:
            click.echo(ok_line(reason))
            qwen_py = resolve_qwen_python()
            if qwen_py is None:
                repo_root = Path(__file__).resolve().parents[2]
                venv_base = repo_root if (repo_root / "pyproject.toml").exists() else root
                venv_dir = venv_base / ".venv-qwen"
                click.echo(f"Creating isolated Qwen3-TTS venv at {venv_dir} ...")
                subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
                qwen_py = (
                    venv_dir / "Scripts" / "python.exe"
                    if os.name == "nt"
                    else venv_dir / "bin" / "python"
                )

            if gpu is None and allow_cpu:
                resolved_index = "https://download.pytorch.org/whl/cpu"
                torch_pkgs = ("torch==2.6.0", "torchaudio==2.6.0")
            else:
                resolved_index = (
                    gpu.recommended_torch_index
                    if cuda_index.strip().lower() == "auto" and gpu is not None
                    else (cuda_index if cuda_index.strip().lower() != "auto" else "https://download.pytorch.org/whl/cu124")
                )
                torch_pkgs = gpu.recommended_torch_packages if gpu is not None else ("torch==2.6.0", "torchaudio==2.6.0")

            click.echo(f"Installing PyTorch ({resolved_index}) + qwen-tts into {qwen_py.parent.parent} ...")
            subprocess.run(
                [
                    str(qwen_py),
                    "-m",
                    "pip",
                    "install",
                    "--upgrade",
                    *torch_pkgs,
                    "--index-url",
                    resolved_index,
                ],
                check=True,
                env=pip_env,
            )
            # Pin installed torch/torchaudio specs during qwen-tts install so pip never replaces CUDA wheels with CPU torch.
            qwen_install_cmd = [str(qwen_py), "-m", "pip", "install", "--upgrade", "qwen-tts"]
            if all("==" in pkg for pkg in torch_pkgs):
                qwen_install_cmd.extend(torch_pkgs)
                qwen_install_cmd.extend(["--extra-index-url", resolved_index])
            subprocess.run(
                qwen_install_cmd,
                check=True,
                env=pip_env,
            )
            click.echo(f"Downloading {DEFAULT_QWEN_MODEL} weights into {root / 'hf'} ...")
            subprocess.run(
                [
                    str(qwen_py),
                    "-c",
                    f"from huggingface_hub import snapshot_download; snapshot_download('{DEFAULT_QWEN_MODEL}')",
                ],
                check=True,
                env=pip_env,
            )
            click.echo(ok_line(f"Qwen3-TTS ready ({qwen_py})."))


if __name__ == "__main__":
    main()
