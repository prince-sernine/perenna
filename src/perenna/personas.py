"""Saved custom voice personas, cross-gender mix diagnostics, and upfront voice validation."""

from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

from perenna.config import (
    KOKORO_ENGLISH_VOICES,
    KOKORO_ROLE_VOICES,
    QWEN_BUILTIN_SPEAKERS,
    QWEN_ROLE_VOICES,
    QWEN_TO_KOKORO_FALLBACK,
    infer_voice_gender,
)

_PERSONA_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}$")

# Non-English prefixes supported inside Kokoro v1.0 voices-v1.0.bin.
_KOKORO_NON_EN_PREFIXES = ("jf_", "jm_", "zf_", "zm_", "ef_", "em_", "ff_", "fm_", "hf_", "hm_", "if_", "im_", "pf_", "pm_")


@dataclass(frozen=True, slots=True)
class PersonaSpec:
    """Reusable named voice persona persisted in `personas.yml`."""

    name: str
    voice: str
    mood: str = ""
    speed: float | None = None
    qwen_voice: str = ""
    notes: str = ""


def global_personas_path() -> Path:
    return Path.home() / ".config" / "perenna" / "personas.yml"


def cache_personas_path(cache_dir: Path) -> Path:
    return cache_dir / "personas.yml"


def load_personas(cache_dir: Path | None = None, *, include_global: bool = True) -> dict[str, PersonaSpec]:
    """Load saved user personas from `~/.config/perenna/personas.yml` and `<cache>/personas.yml`."""
    candidates: list[Path] = []
    if include_global:
        candidates.append(global_personas_path())
    if cache_dir is not None:
        candidates.append(cache_personas_path(cache_dir))

    merged: dict[str, PersonaSpec] = {}
    for path in candidates:
        if not path.exists() or not path.is_file():
            continue
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        entries = raw.get("personas", raw)
        if not isinstance(entries, dict):
            continue
        for key, val in entries.items():
            clean_name = str(key).strip()
            if not clean_name:
                continue
            if isinstance(val, str) and val.strip():
                merged[clean_name.lower()] = PersonaSpec(name=clean_name, voice=val.strip())
            elif isinstance(val, dict) and val.get("voice"):
                spd_raw = val.get("speed")
                spd: float | None = None
                if spd_raw is not None and str(spd_raw).strip() != "":
                    try:
                        spd = max(0.5, min(2.0, float(spd_raw)))
                    except ValueError:
                        spd = None
                merged[clean_name.lower()] = PersonaSpec(
                    name=clean_name,
                    voice=str(val["voice"]).strip(),
                    mood=str(val.get("mood") or "").strip().lower(),
                    speed=spd,
                    qwen_voice=str(val.get("qwen_voice") or "").strip(),
                    notes=str(val.get("notes") or "").strip(),
                )
    return merged


def save_persona(
    spec: PersonaSpec,
    *,
    target_path: Path | None = None,
) -> Path:
    """Persist a named persona cleanly (atomic write)."""
    name = spec.name.strip()
    if not _PERSONA_NAME_RE.match(name):
        raise ValueError(
            f"Invalid persona name {name!r}. Use letters, digits, hyphens, or underscores (1-40 chars)."
        )
    if not spec.voice.strip():
        raise ValueError("Persona voice expression cannot be empty.")

    dest = target_path or global_personas_path()
    dest.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict] = {}
    if dest.exists():
        try:
            loaded = yaml.safe_load(dest.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                root = loaded.get("personas", loaded)
                if isinstance(root, dict):
                    for k, v in root.items():
                        if isinstance(v, dict):
                            existing[str(k)] = v
                        elif isinstance(v, str):
                            existing[str(k)] = {"voice": v}
        except Exception:
            pass

    # Replace case-insensitively so renaming `Noir` -> `noir` never duplicates.
    for old_key in [k for k in existing if k.lower() == name.lower()]:
        existing.pop(old_key, None)

    record: dict[str, object] = {"voice": spec.voice.strip()}
    if spec.mood.strip():
        record["mood"] = spec.mood.strip().lower()
    if spec.speed is not None:
        record["speed"] = round(float(spec.speed), 3)
    if spec.qwen_voice.strip():
        record["qwen_voice"] = spec.qwen_voice.strip()
    if spec.notes.strip():
        record["notes"] = spec.notes.strip()

    existing[name] = record
    payload = yaml.safe_dump({"personas": existing}, sort_keys=True, allow_unicode=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, dest)
    return dest


def delete_persona(name: str, *, target_path: Path | None = None) -> bool:
    """Remove a saved persona by name (case-insensitive). Returns True if deleted."""
    dest = target_path or global_personas_path()
    if not dest.exists():
        return False
    try:
        loaded = yaml.safe_load(dest.read_text(encoding="utf-8-sig"))
    except Exception:
        return False
    if not isinstance(loaded, dict):
        return False
    root = loaded.get("personas", loaded)
    if not isinstance(root, dict):
        return False

    removed = False
    for key in [k for k in root if str(k).lower() == name.strip().lower()]:
        root.pop(key, None)
        removed = True
    if not removed:
        return False

    payload = yaml.safe_dump({"personas": root}, sort_keys=True, allow_unicode=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, dest)
    return True


def check_cross_gender_timbre_warning(voice_expr: str) -> str | None:
    """Warn gently when opposite genders are mixed on the TIMBRE (`+`) side before `@`.

    Cross-gender `@` prosody grafts (`am_michael@0.5*af_heart`) are intentional and clean;
    mixing male + female on the `+` timbre side (`0.5*am_michael+0.5*af_heart`) blends vocal
    tracts into an androgynous voice, so give users clear guidance without blocking them.
    """
    timbre_side = voice_expr.split("@", 1)[0].strip()
    if "+" not in timbre_side:
        return None

    parts = [p.strip() for p in timbre_side.split("+") if p.strip()]
    weighted: list[tuple[float, str, str]] = []
    for part in parts:
        if "*" in part:
            w_s, name = part.split("*", 1)
            try:
                w = float(w_s.strip())
            except ValueError:
                w = 1.0
        else:
            w, name = 1.0, part
        tok = name.strip()
        if tok:
            weighted.append((max(0.0, w), tok, infer_voice_gender(tok)))

    total_w = sum(w for w, _, _ in weighted) or 1.0
    genders = {g for _, _, g in weighted}
    if len(genders) < 2:
        return None

    male_share = sum(w for w, _, g in weighted if g == "male") / total_w
    female_share = sum(w for w, _, g in weighted if g == "female") / total_w
    minority = min(male_share, female_share)
    if minority >= 0.25:
        return (
            f"Heads up: mixing male ({male_share*100:.0f}%) + female ({female_share*100:.0f}%) on the timbre "
            "side (`+`) blends vocal tracts into an androgynous voice. For pure male or female timbre with "
            "another voice's cadence, put the second voice after `@` instead (e.g. `am_michael@0.5*af_heart`)."
        )
    return None


def _extract_atomic_voice_tokens(expr: str) -> list[str] | None:
    """Extract atomic voice names from a single ID, `+` blend, or `@`/`@~`/`@=` graft.

    Returns `None` if syntax is structurally malformed (multiple `@`, empty side, invalid weight).
    """
    normalized = expr.replace("@~", "@").replace("@=", "@")
    sides = normalized.split("@")
    if len(sides) > 2:
        return None
    tokens: list[str] = []
    for side in sides:
        if not side.strip():
            return None
        parts = side.split("+")
        for part in parts:
            cleaned = part.strip()
            if not cleaned:
                return None
            if "*" in cleaned:
                w_str, name = cleaned.split("*", 1)
                try:
                    w = float(w_str.strip())
                except ValueError:
                    return None
                if w < 0:
                    return None
                cleaned = name.strip()
            if not cleaned:
                return None
            tokens.append(cleaned)
    return tokens


def known_kokoro_voice_names(
    *,
    custom_voices: Iterable[str] = (),
    cast_names: Iterable[str] = (),
    persona_names: Iterable[str] = (),
) -> set[str]:
    names = {v.voice_id.lower() for v in KOKORO_ENGLISH_VOICES}
    names.update(k.lower() for k in KOKORO_ROLE_VOICES)
    names.update(k.lower() for k in QWEN_TO_KOKORO_FALLBACK)
    names.update(str(c).strip().lower() for c in custom_voices if str(c).strip())
    names.update(str(c).strip().lower() for c in cast_names if str(c).strip())
    names.update(str(p).strip().lower() for p in persona_names if str(p).strip())
    return names


def known_qwen_voice_names(
    *,
    cast_names: Iterable[str] = (),
    persona_names: Iterable[str] = (),
) -> set[str]:
    names = {s.lower() for s in QWEN_BUILTIN_SPEAKERS}
    names.update(k.lower() for k in QWEN_ROLE_VOICES)
    names.update(str(c).strip().lower() for c in cast_names if str(c).strip())
    names.update(str(p).strip().lower() for p in persona_names if str(p).strip())
    return names


def validate_voice_spec(
    voice_spec: str,
    *,
    engine: str,
    custom_voices: Iterable[str] = (),
    cast_names: Iterable[str] = (),
    persona_names: Iterable[str] = (),
) -> tuple[bool, str, list[str]]:
    """Validate a voice spec, blend, graft, alias, cast name, or saved persona.

    Returns `(is_valid, bad_token, fuzzy_suggestions)`.
    """
    spec = voice_spec.strip()
    if not spec:
        return True, "", []

    eng = engine.lower().strip()
    if eng == "qwen":
        valid = known_qwen_voice_names(cast_names=cast_names, persona_names=persona_names)
        if spec.lower() in valid:
            return True, "", []
        suggestions = difflib.get_close_matches(spec.lower(), sorted(valid), n=3, cutoff=0.45)
        return False, spec, suggestions

    # Kokoro supports direct custom file paths and compound `a+b@c+d` expressions.
    valid = known_kokoro_voice_names(
        custom_voices=custom_voices,
        cast_names=cast_names,
        persona_names=persona_names,
    )
    tokens = _extract_atomic_voice_tokens(spec)
    if not tokens:
        return False, spec, []

    for tok in tokens:
        low = tok.lower()
        if low in valid:
            continue
        if low.startswith(_KOKORO_NON_EN_PREFIXES) and len(low) >= 4:
            continue
        p = Path(tok)
        if p.suffix.lower() in (".npy", ".npz", ".pt") and p.exists():
            continue
        suggestions = difflib.get_close_matches(low, sorted(valid), n=3, cutoff=0.45)
        return False, tok, suggestions

    return True, "", []
