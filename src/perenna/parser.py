"""Hybrid Markdown + prosody cue parser and sentence chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from perenna.config import (
    DEFAULT_SPEECH_SPEED,
    DYNAMIC_ANSWER_MOODS,
    CadenceConfig,
    RenderConfig,
    resolve_mood,
)
from perenna.extractors import ExtractedDocument
from perenna.ir import DocumentScript, SpeechSegment
from perenna.pronounce import load_global_pronunciations, normalize_for_speech

_QUOTED_DIALOGUE_RE = re.compile(r'("[^"\n]{2,}"|\u201c[^\u201d\n]{2,}\u201d)')

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_INLINE_PAUSE_RE = re.compile(
    r"\[pause\s*:\s*(\d+(?:\.\d+)?)\s*(ms|s)?\s*\]",
    re.IGNORECASE,
)
_INLINE_CUE_RE = re.compile(
    r"\[\s*(?:pause\s*:\s*(?P<pause_val>\d+(?:\.\d+)?)\s*(?P<pause_unit>ms|s)?|mood\s*:\s*(?P<mood_body>[^\]\n]+)|speed\s*:\s*(?P<speed_body>[^\]\n]+)|pitch\s*:\s*(?P<pitch_body>[^\]\n]+)|(?P<mood_close>/mood))\s*\]",
    re.IGNORECASE,
)
_STRESS_RE = re.compile(r"==(.+?)==")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+\u2022]|\d+[.)])\s+")
_QA_HEADING_PREFIX_RE = re.compile(
    r"^(?:(?:Q(?:uestion)?\s*\d*\s*[:.)\-]\s*)|(?:\d+[.)]\s+)|(?:[A-Z][.)]\s+))",
    re.IGNORECASE,
)
_MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]+\)")
_RAW_URL_RE = re.compile(r"https?://\S+")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_BOLD_ITALIC_STAR_RE = re.compile(r"(\*{1,3})(.+?)\1")
_BOLD_ITALIC_UNDER_RE = re.compile(r"(?<!\w)(_{1,3})(.+?)\1(?!\w)")
_STRIKE_RE = re.compile(r"~~(.+?)~~")

_ABBREV_ENDINGS = (
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "sr.",
    "jr.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "st.",
    "no.",
    "fig.",
    "u.s.",
    "u.k.",
)

_KNOWN_DIRECTIVE_KEYS = frozenset(
    {
        "voice",
        "/voice",
        "tone",
        "/tone",
        "style",
        "mood",
        "/mood",
        "speed",
        "/speed",
        "rate",
        "pitch",
        "/pitch",
        "engine",
        "pause",
        "reset",
        "skip",
        "/skip",
        "endskip",
    }
)
_IPA_ATOM_RE = re.compile(r"\[[^\[\]\n]+?\]\(\s*/[^/\n]+/\s*\)")


@dataclass(slots=True)
class _CueState:
    voice: str | None = None
    tone: str = ""
    mood: str = ""
    speed: float = 1.0
    pitch: float = 0.0
    engine: str | None = None
    explicit_voice_active: bool = False
    explicit_mood_active: bool = False
    consumed: bool = False

    def reset(self, base_speed: float, base_tone: str, base_mood: str = "") -> None:
        self.voice = None
        self.tone = base_tone
        self.mood = base_mood
        self.speed = base_speed
        self.pitch = 0.0
        self.engine = None
        self.explicit_voice_active = False
        self.explicit_mood_active = False
        self.consumed = False


@dataclass(slots=True)
class _RawBlock:
    kind: str  # "heading" | "blockquote" | "paragraph" | "list" | "table" | "pause" | "directive"
    text: str
    line: int
    level: int = 0
    pause_ms: int = 0
    directive: dict[str, str] | None = None
    rows: list[list[str]] | None = None


def parse_document(doc: ExtractedDocument, config: RenderConfig) -> DocumentScript:
    """Parse an extracted document into an ordered list of SpeechSegments."""
    body, frontmatter = _extract_frontmatter(doc.text)
    effective_cfg = _merge_frontmatter(config, frontmatter)
    title = str(frontmatter.get("title") or "").strip() or doc.title

    raw_blocks, skipped_blocks = _tokenize_blocks(body)

    # Pull document H1 as title if present and not overridden by frontmatter.
    if not frontmatter.get("title"):
        for blk in raw_blocks:
            if blk.kind == "heading" and blk.level == 1:
                title = sanitize_text(blk.text) or title
                break

    detected_mode = _resolve_mode(effective_cfg.mode, raw_blocks, doc.kind)
    if effective_cfg.spoken_only:
        raw_blocks = _filter_spoken_only(raw_blocks)

    cadence = effective_cfg.cadence
    merged_pronounce = {
        **load_global_pronunciations(effective_cfg.cache_dir),
        **effective_cfg.pronounce,
    }
    cue = _CueState(
        tone=effective_cfg.tone,
        mood=effective_cfg.mood,
        speed=effective_cfg.speed,
    )

    segments: list[SpeechSegment] = []
    pending_pause_ms = 0
    pending_chapter: str | None = None
    section_index = 0
    seen_question = False

    for blk in raw_blocks:
        if blk.kind == "directive" and blk.directive is not None:
            pause_ms = _apply_directive(cue, blk.directive, effective_cfg)
            cue.consumed = False
            pending_pause_ms += pause_ms
            continue

        if blk.kind == "pause":
            pending_pause_ms += blk.pause_ms
            continue

        if blk.kind == "heading":
            clean_chapter = sanitize_text(blk.text)
            if not clean_chapter:
                continue
            if blk.level == 1:
                # Document title: announce once gently, start chapter 0.
                pending_chapter = clean_chapter
                spoken = normalize_for_speech(
                    clean_chapter,
                    overrides=merged_pronounce,
                    enable_tech_defaults=effective_cfg.normalize_tech,
                )
                seg = SpeechSegment(
                    text=spoken or clean_chapter,
                    role="narrator",
                    voice_override=cue.voice,
                    engine_override=cue.engine,
                    tone=cue.tone,
                    mood=cue.mood,
                    speed=cue.speed,
                    pitch=cue.pitch,
                    pause_before_ms=pending_pause_ms,
                    pause_after_ms=cadence.paragraph_pause_ms,
                    chapter_title=clean_chapter,
                    section_index=section_index,
                    source_line=blk.line,
                )
                segments.append(seg)
                pending_pause_ms = 0
                pending_chapter = None
                continue

            is_q_heading = detected_mode == "qa" and _looks_like_question_heading(blk.text, blk.level)
            # Reset prior section overrides when entering a new Q&A section unless set immediately above.
            if is_q_heading and cue.consumed:
                cue.reset(effective_cfg.speed, effective_cfg.tone, effective_cfg.mood)
            section_index += 1
            pending_chapter = clean_chapter

            pause_before = pending_pause_ms
            chime_before = False
            if segments:
                pause_before = max(
                    pause_before,
                    cadence.section_pause_ms if is_q_heading else cadence.paragraph_pause_ms + 300,
                )
                if is_q_heading and seen_question and cadence.chime:
                    chime_before = True
                elif is_q_heading and not seen_question and cadence.chime:
                    chime_before = True

            spoken_heading = _format_spoken_heading(clean_chapter, strip_qa_prefix=is_q_heading)
            role = "interviewer" if is_q_heading else "narrator"
            pause_after = cadence.question_pause_ms if is_q_heading else cadence.paragraph_pause_ms
            seg_mood = _resolve_segment_mood(
                cue=cue,
                role=role,
                detected_mode=detected_mode,
                section_index=section_index,
                config=effective_cfg,
                is_heading=True,
            )

            heading_segs = _emit_text_segments(
                raw_text=spoken_heading,
                role=role,
                cue=cue,
                mood=seg_mood,
                max_chars=effective_cfg.max_chunk_chars,
                sentence_pause_ms=cadence.sentence_pause_ms,
                pause_before_ms=pause_before,
                pause_after_ms=pause_after,
                chime_before=chime_before,
                chapter_title=pending_chapter,
                section_index=section_index,
                source_line=blk.line,
                pronounce_overrides=merged_pronounce,
                normalize_tech=effective_cfg.normalize_tech,
                dialogue_contrast=False,
            )
            segments.extend(heading_segs)
            if heading_segs:
                cue.consumed = True
            if is_q_heading:
                seen_question = True
            pending_pause_ms = 0
            pending_chapter = None
            continue

        # Body content: blockquote, paragraph, list, or table.
        if blk.kind == "table" and blk.rows:
            body_text = _narrate_table(blk.rows)
        else:
            body_text = blk.text

        if not body_text.strip():
            continue

        if detected_mode == "qa":
            role = "candidate" if (blk.kind == "blockquote" or seen_question) else "narrator"
        else:
            role = "narrator"

        seg_mood = _resolve_segment_mood(
            cue=cue,
            role=role,
            detected_mode=detected_mode,
            section_index=section_index,
            config=effective_cfg,
            is_heading=False,
        )

        use_dialogue = (
            effective_cfg.dialogue_contrast
            and detected_mode == "narrator"
            and not cue.explicit_mood_active
            and not cue.tone
        )
        block_segs = _emit_text_segments(
            raw_text=body_text,
            role=role,
            cue=cue,
            mood=seg_mood,
            max_chars=effective_cfg.max_chunk_chars,
            sentence_pause_ms=cadence.sentence_pause_ms,
            pause_before_ms=pending_pause_ms,
            pause_after_ms=cadence.paragraph_pause_ms,
            chime_before=False,
            chapter_title=pending_chapter,
            section_index=section_index,
            source_line=blk.line,
            pronounce_overrides=merged_pronounce,
            normalize_tech=effective_cfg.normalize_tech,
            dialogue_contrast=use_dialogue,
        )
        segments.extend(block_segs)
        if block_segs:
            cue.consumed = True
            pending_pause_ms = 0
            pending_chapter = None

    if segments:
        segments[-1].pause_after_ms = min(segments[-1].pause_after_ms, 350)

    return DocumentScript(
        title=title,
        source_path=doc.source_path,
        detected_mode=detected_mode,
        segments=segments,
        frontmatter=frontmatter,
        skipped_blocks=skipped_blocks,
    )


def parse_text(
    text: str,
    config: RenderConfig,
    *,
    title: str = "Untitled",
    kind: str = "markdown",
    source_path: Path | None = None,
) -> DocumentScript:
    """Convenience entrypoint for parsing raw text in tests and tools."""
    doc = ExtractedDocument(
        text=text.replace("\r\n", "\n").replace("\r", "\n"),
        kind=kind,
        title=title,
        source_path=source_path or Path("<memory>"),
    )
    return parse_document(doc, config)


def _extract_frontmatter(text: str) -> tuple[str, dict[str, Any]]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return text, {}
    try:
        parsed = yaml.safe_load(match.group(1))
        if isinstance(parsed, dict):
            return text[match.end() :], parsed
    except yaml.YAMLError:
        pass
    return text, {}


def _merge_frontmatter(config: RenderConfig, fm: dict[str, Any]) -> RenderConfig:
    if not fm:
        return config
    merged_cast = dict(config.cast)
    raw_cast = fm.get("cast")
    if isinstance(raw_cast, dict):
        for k, v in raw_cast.items():
            if k and v:
                merged_cast[str(k).strip()] = str(v).strip()

    merged_pronounce = dict(config.pronounce)
    raw_pronounce = fm.get("pronounce")
    if isinstance(raw_pronounce, dict):
        for k, v in raw_pronounce.items():
            if k and v:
                merged_pronounce[str(k).strip()] = str(v).strip()

    auto_contrast = config.auto_contrast
    if "auto_contrast" in fm and config.auto_contrast:
        auto_contrast = bool(fm["auto_contrast"])

    blend_moods = config.blend_moods
    if "blend_moods" in fm and config.blend_moods:
        blend_moods = bool(fm["blend_moods"])

    flow = config.flow
    if "flow" in fm and config.flow:
        flow = bool(fm["flow"])

    shift_pitch = config.shift_pitch or bool(fm.get("shift_pitch", False))

    master = config.master
    if "master" in fm and config.master:
        master = bool(fm["master"])

    normalize_tech = config.normalize_tech
    if "normalize_tech" in fm and config.normalize_tech:
        normalize_tech = bool(fm["normalize_tech"])

    dialogue_contrast = config.dialogue_contrast or bool(fm.get("dialogue_contrast", False))

    fm_engine = str(fm["engine"]).lower() if fm.get("engine") else config.engine
    fm_mode = str(fm["mode"]).lower() if fm.get("mode") else config.mode
    if fm.get("speed") is not None:
        try:
            fm_speed = max(0.5, min(2.0, float(str(fm["speed"]).strip().rstrip("xX"))))
        except ValueError:
            fm_speed = DEFAULT_SPEECH_SPEED
    else:
        fm_speed = DEFAULT_SPEECH_SPEED
    fm_tone = str(fm["tone"]) if fm.get("tone") is not None else ""
    fm_mood = str(fm["mood"]) if fm.get("mood") is not None else ""
    fm_lang = str(fm["language"]) if fm.get("language") else "English"

    return RenderConfig(
        engine=fm_engine if config.engine == "kokoro" and fm.get("engine") else config.engine,
        device=config.device,
        mode=fm_mode if config.mode == "auto" and fm.get("mode") else config.mode,
        spoken_only=bool(fm.get("spoken_only", False)) or config.spoken_only,
        voice=config.voice or (str(fm["voice"]) if fm.get("voice") else None),
        q_voice=config.q_voice or (str(fm["q_voice"]) if fm.get("q_voice") else None),
        a_voice=config.a_voice or (str(fm["a_voice"]) if fm.get("a_voice") else None),
        speed=config.speed if config.speed != DEFAULT_SPEECH_SPEED else fm_speed,
        tone=config.tone or fm_tone,
        mood=config.mood or fm_mood,
        language=config.language if config.language != "English" else fm_lang,
        recall=config.recall or bool(fm.get("recall", False)),
        chime=config.chime or bool(fm.get("chime", False)),
        dynamic=config.dynamic or bool(fm.get("dynamic", False)),
        auto_contrast=auto_contrast,
        blend_moods=blend_moods,
        flow=flow,
        shift_pitch=shift_pitch,
        master=master,
        normalize_tech=normalize_tech,
        dialogue_contrast=dialogue_contrast,
        strict_engine=config.strict_engine,
        strict_voices=config.strict_voices,
        cast=merged_cast,
        personas=dict(config.personas),
        pronounce=merged_pronounce,
        split=config.split,
        bitrate=config.bitrate,
        sample_rate=config.sample_rate,
        max_chunk_chars=config.max_chunk_chars,
        cache_dir=config.cache_dir,
        qwen_model_id=config.qwen_model_id,
        qwen_python=config.qwen_python,
        use_cache=config.use_cache,
        workers=config.workers,
    )


def _tokenize_blocks(text: str) -> tuple[list[_RawBlock], int]:
    """Turn Markdown/text into structured blocks while respecting skip regions and directives."""
    lines = text.split("\n")
    blocks: list[_RawBlock] = []
    skipped = 0
    in_fence = False
    in_skip = False
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if _FENCE_RE.match(line):
            in_fence = not in_fence
            if in_fence:
                skipped += 1
            i += 1
            continue
        if in_fence:
            i += 1
            continue

        # Standalone HTML comment line(s)
        if stripped.startswith("<!--"):
            comment_lines = [line]
            start_line = i + 1
            while "-->" not in comment_lines[-1] and i + 1 < n:
                i += 1
                comment_lines.append(lines[i])
            full_comment = "\n".join(comment_lines)
            match = _COMMENT_RE.search(full_comment)
            if match:
                directive = _parse_comment_directive(match.group(1))
                if directive is not None:
                    if "skip" in directive:
                        in_skip = True
                        skipped += 1
                        i += 1
                        continue
                    if "/skip" in directive or "endskip" in directive:
                        in_skip = False
                        i += 1
                        continue
                    if not in_skip:
                        blocks.append(
                            _RawBlock(kind="directive", text="", line=start_line, directive=directive)
                        )
            i += 1
            continue

        if in_skip:
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        if _HR_RE.match(stripped):
            blocks.append(_RawBlock(kind="pause", text="", line=i + 1, pause_ms=700))
            i += 1
            continue

        # Standalone [pause: Ns] line
        pause_only = _INLINE_PAUSE_RE.fullmatch(stripped)
        if pause_only:
            blocks.append(
                _RawBlock(kind="pause", text="", line=i + 1, pause_ms=_parse_pause_ms(pause_only))
            )
            i += 1
            continue

        # Heading
        h_match = _HEADING_RE.match(line)
        if h_match:
            blocks.append(
                _RawBlock(
                    kind="heading",
                    text=h_match.group(2).strip(),
                    line=i + 1,
                    level=len(h_match.group(1)),
                )
            )
            i += 1
            continue

        # Blockquote (group consecutive `>` lines, splitting blank `>` into separate paragraphs)
        if stripped.startswith(">"):
            start_line = i + 1
            para_lines: list[str] = []
            while i < n and lines[i].lstrip().startswith(">"):
                q_text = re.sub(r"^\s*>\s?", "", lines[i]).strip()
                if not q_text:
                    if para_lines:
                        blocks.append(
                            _RawBlock(kind="blockquote", text=" ".join(para_lines), line=start_line)
                        )
                        para_lines = []
                        start_line = i + 2
                else:
                    para_lines.append(q_text)
                i += 1
            if para_lines:
                blocks.append(
                    _RawBlock(kind="blockquote", text=" ".join(para_lines), line=start_line)
                )
            continue

        # Markdown Table
        if "|" in stripped and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
            start_line = i + 1
            rows: list[list[str]] = [_split_table_row(lines[i])]
            i += 2  # skip header + separator
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(_split_table_row(lines[i]))
                i += 1
            blocks.append(_RawBlock(kind="table", text="", line=start_line, rows=rows))
            continue

        # List items
        if _LIST_PREFIX_RE.match(line):
            start_line = i + 1
            items: list[str] = []
            while i < n and lines[i].strip():
                cur = lines[i]
                if _LIST_PREFIX_RE.match(cur):
                    item_text = _LIST_PREFIX_RE.sub("", cur).strip()
                    if item_text and item_text[-1] not in ".!?:;":
                        item_text += "."
                    items.append(item_text)
                elif cur.startswith(("  ", "\t")) and items:
                    prev = items[-1].rstrip(".")
                    cont = cur.strip()
                    merged = f"{prev} {cont}"
                    if merged[-1] not in ".!?:;":
                        merged += "."
                    items[-1] = merged
                else:
                    break
                i += 1
            blocks.append(_RawBlock(kind="list", text=" ".join(items), line=start_line))
            continue

        # Regular paragraph
        start_line = i + 1
        p_lines: list[str] = []
        while i < n:
            cur = lines[i]
            cur_s = cur.strip()
            if (
                not cur_s
                or _FENCE_RE.match(cur)
                or _HEADING_RE.match(cur)
                or _HR_RE.match(cur_s)
                or cur_s.startswith((">", "<!--"))
                or _LIST_PREFIX_RE.match(cur)
                or _INLINE_PAUSE_RE.fullmatch(cur_s)
                or ("|" in cur_s and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]))
            ):
                break
            p_lines.append(cur_s)
            i += 1
        blocks.append(_RawBlock(kind="paragraph", text=" ".join(p_lines), line=start_line))

    return blocks, skipped


def _parse_comment_directive(inner: str) -> dict[str, str] | None:
    """Parse `<!-- voice: candidate | tone: calm | speed: 0.92 -->` or `<!-- skip -->`."""
    cleaned = inner.strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    if low in ("skip", "/skip", "endskip", "reset", "/tone", "/voice", "/mood", "/pitch", "/speed"):
        return {low: "true"}

    # Split on `|` or `;` or newlines
    parts = [p.strip() for p in re.split(r"[|;\n]+", cleaned) if p.strip()]
    parsed: dict[str, str] = {}
    for part in parts:
        if ":" not in part:
            tok = part.lower()
            if tok in ("reset", "skip", "/skip", "endskip"):
                parsed[tok] = "true"
            continue
        key, val = part.split(":", 1)
        k = key.strip().lower()
        v = val.strip()
        if k in _KNOWN_DIRECTIVE_KEYS and v:
            parsed[k] = v
    return parsed or None


def _apply_directive(cue: _CueState, directive: dict[str, str], cfg: RenderConfig) -> int:
    pause_ms = 0
    if "reset" in directive or "/voice" in directive:
        cue.reset(cfg.speed, cfg.tone, cfg.mood)
    if "/tone" in directive:
        cue.tone = cfg.tone
    if "/mood" in directive:
        cue.mood = cfg.mood
        cue.explicit_mood_active = False
    if "/pitch" in directive:
        cue.pitch = 0.0
    if "/speed" in directive:
        cue.speed = cfg.speed
    if "voice" in directive:
        # Every `<!-- voice: ... -->` starts a clean speaker beat so prior pitch/mood/speed/tone never leak
        # across characters; explicit keys in this same directive apply right below.
        cue.pitch = 0.0
        cue.mood = cfg.mood
        cue.explicit_mood_active = False
        cue.speed = cfg.speed
        cue.tone = cfg.tone
        val = directive["voice"]
        if val.lower() in ("default", "reset", "auto"):
            cue.voice = None
            cue.explicit_voice_active = False
        else:
            cue.voice = val
            cue.explicit_voice_active = True
    if "mood" in directive:
        val = directive["mood"].strip().lower()
        if val in ("default", "reset", "none"):
            cue.mood = cfg.mood
            cue.explicit_mood_active = False
        else:
            prof = resolve_mood(val)
            cue.mood = prof.name if prof is not None else val
            cue.explicit_mood_active = True
    if "tone" in directive or "style" in directive:
        val = directive.get("tone") or directive.get("style") or ""
        cue.tone = "" if val.lower() in ("default", "reset", "none") else val
    if "speed" in directive or "rate" in directive:
        raw_speed = (directive.get("speed") or directive.get("rate") or "").rstrip("xX")
        try:
            cue.speed = max(0.5, min(2.0, float(raw_speed)))
        except ValueError:
            pass
    if "pitch" in directive:
        raw_pitch = directive["pitch"].strip().lower()
        if raw_pitch in ("default", "reset", "none"):
            cue.pitch = 0.0
        else:
            try:
                cue.pitch = max(-2.0, min(2.0, float(raw_pitch)))
            except ValueError:
                pass
    if "engine" in directive:
        val = directive["engine"].lower()
        cue.engine = None if val in ("default", "reset") else val
    if "pause" in directive:
        m = re.match(r"^(\d+(?:\.\d+)?)\s*(ms|s)?$", directive["pause"].strip(), re.IGNORECASE)
        if m:
            pause_ms = _parse_pause_ms(m)
    return pause_ms


def _parse_pause_ms(match: re.Match[str]) -> int:
    val = float(match.group(1))
    unit = (match.group(2) or "s").lower()
    if unit == "ms":
        return max(0, int(round(val)))
    return max(0, int(round(val * 1000.0)))


def _resolve_mode(requested_mode: str, blocks: list[_RawBlock], doc_kind: str) -> str:
    if requested_mode in ("qa", "narrator"):
        return requested_mode
    if doc_kind != "markdown":
        return "narrator"

    q_headings = 0
    has_blockquotes = False
    for blk in blocks:
        if blk.kind == "blockquote":
            has_blockquotes = True
        elif blk.kind == "heading" and _looks_like_question_heading(blk.text, blk.level):
            q_headings += 1

    if q_headings >= 2 or (q_headings >= 1 and has_blockquotes):
        return "qa"
    return "narrator"


def _looks_like_question_heading(text: str, level: int) -> bool:
    if level < 2:
        return False
    clean = sanitize_text(text)
    if clean.endswith("?"):
        return True
    if _QA_HEADING_PREFIX_RE.match(clean):
        return True
    return False


def _format_spoken_heading(clean_title: str, *, strip_qa_prefix: bool) -> str:
    if not strip_qa_prefix:
        return clean_title
    stripped = _QA_HEADING_PREFIX_RE.sub("", clean_title).strip()
    return stripped or clean_title


def _filter_spoken_only(blocks: list[_RawBlock]) -> list[_RawBlock]:
    """Keep directives, pauses, explicit voice blocks, blockquotes, and headings that own spoken content."""
    kept: list[_RawBlock] = []
    explicit_voice = False
    # First mark which body blocks are spoken.
    tagged: list[tuple[_RawBlock, bool]] = []
    for blk in blocks:
        if blk.kind == "directive" and blk.directive:
            if "reset" in blk.directive or "/voice" in blk.directive:
                explicit_voice = False
            if "voice" in blk.directive:
                explicit_voice = blk.directive["voice"].lower() not in ("default", "reset", "auto")
            tagged.append((blk, True))
        elif blk.kind in ("pause", "blockquote"):
            tagged.append((blk, True))
        elif blk.kind == "heading":
            tagged.append((blk, False))  # decided by lookahead below
        elif explicit_voice:
            tagged.append((blk, True))
        else:
            tagged.append((blk, False))

    # Include a heading only if a spoken block appears under it before the next same-or-higher heading.
    for idx, (blk, is_kept) in enumerate(tagged):
        if blk.kind != "heading":
            if is_kept:
                kept.append(blk)
            continue
        if blk.level == 1:
            kept.append(blk)
            continue
        has_spoken_child = False
        for nxt, nxt_kept in tagged[idx + 1 :]:
            if nxt.kind == "heading" and nxt.level <= blk.level:
                break
            if nxt.kind not in ("directive", "pause", "heading") and nxt_kept:
                has_spoken_child = True
                break
        if has_spoken_child:
            kept.append(blk)

    return kept


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def _narrate_table(rows: list[list[str]]) -> str:
    if len(rows) < 2:
        return ""
    headers = [sanitize_text(h) for h in rows[0]]
    spoken_rows: list[str] = []
    for row in rows[1:]:
        cells = [sanitize_text(c) for c in row]
        if not any(cells):
            continue
        if len(cells) == 2 and cells[0] and cells[1]:
            lead = cells[0].rstrip(":.")
            body = cells[1]
            if body[-1] not in ".!?":
                body += "."
            spoken_rows.append(f"{lead}: {body}")
        else:
            pairs = []
            for idx, val in enumerate(cells):
                if not val:
                    continue
                hdr = headers[idx] if idx < len(headers) and headers[idx] else ""
                pairs.append(f"{hdr}: {val}" if hdr else val)
            if pairs:
                sentence = ". ".join(p.rstrip(".") for p in pairs) + "."
                spoken_rows.append(sentence)
    return " ".join(spoken_rows)


def _resolve_segment_mood(
    *,
    cue: _CueState,
    role: str,
    detected_mode: str,
    section_index: int,
    config: RenderConfig,
    is_heading: bool,
) -> str:
    """Resolve effective mood: explicit cue > custom tone > auto Q-vs-A contrast / --dynamic."""
    if cue.mood:
        prof = resolve_mood(cue.mood)
        return prof.name if prof is not None else cue.mood
    if cue.tone:
        return ""
    if detected_mode == "qa" and config.auto_contrast:
        if role == "interviewer":
            return "curious"
        if role == "candidate":
            if config.dynamic:
                idx = max(0, section_index - 1) % len(DYNAMIC_ANSWER_MOODS)
                return DYNAMIC_ANSWER_MOODS[idx]
            return "grounded"
    if config.dynamic and not is_heading and section_index > 0:
        idx = (section_index - 1) % len(DYNAMIC_ANSWER_MOODS)
        return DYNAMIC_ANSWER_MOODS[idx]
    return ""


def _split_dialogue_spans(text: str, base_mood: str) -> list[tuple[str, str]]:
    """Split narrator text around multi-word quoted dialogue for subtle audiobook contrast."""
    narrator_mood = base_mood or "story"
    spans: list[tuple[str, str]] = []
    pos = 0
    found_dialogue = False

    for match in _QUOTED_DIALOGUE_RE.finditer(text):
        quoted = match.group(1)
        inner = quoted.strip('"\u201c\u201d').strip()
        # Require at least 2 words so scare-quoted single terms ("cache") stay inline.
        if len(inner.split()) < 2:
            continue
        found_dialogue = True
        before = text[pos : match.start()].strip()
        if before:
            spans.append((before, narrator_mood))
        dlg_mood = "punchy" if inner.endswith("!") else "curious"
        spans.append((quoted.strip(), dlg_mood))
        pos = match.end()

    if not found_dialogue:
        return [(text, base_mood)]

    tail = text[pos:].strip()
    if tail:
        spans.append((tail, narrator_mood))
    return spans


def _apply_inline_mood_cue(
    mood_body: str | None,
    *,
    speed_body: str | None = None,
    pitch_body: str | None = None,
    is_close: bool,
    cur_mood: str,
    cur_speed: float,
    cur_pitch: float,
    cur_tone: str,
    cur_explicit: bool,
    base_mood: str,
    base_speed: float,
    base_pitch: float,
    base_tone: str,
) -> tuple[str, float, float, str, bool]:
    """Parse an inline `[mood: deadpan | pitch: -1.0 | speed: 0.96]`, `[speed:]`, `[pitch:]`, or `[/mood]` cue."""
    if is_close:
        return base_mood, base_speed, base_pitch, base_tone, False

    if mood_body is not None:
        raw_body = mood_body
        preserve_cur = False
    elif speed_body is not None:
        raw_body = f"speed: {speed_body}"
        preserve_cur = True
    elif pitch_body is not None:
        raw_body = f"pitch: {pitch_body}"
        preserve_cur = True
    else:
        return base_mood, base_speed, base_pitch, base_tone, False

    if not raw_body.strip():
        return base_mood, base_speed, base_pitch, base_tone, False

    tokens = [tok.strip() for tok in raw_body.split("|") if tok.strip()]
    if not tokens:
        return base_mood, base_speed, base_pitch, base_tone, False

    new_mood = cur_mood if preserve_cur else base_mood
    new_speed = cur_speed if preserve_cur else base_speed
    new_pitch = cur_pitch if preserve_cur else base_pitch
    new_tone = cur_tone if preserve_cur else base_tone
    explicit = cur_explicit if preserve_cur else True

    for idx, tok in enumerate(tokens):
        if idx == 0 and ":" not in tok:
            low = tok.lower()
            if low in ("reset", "default"):
                new_mood = base_mood
                new_speed = base_speed
                new_pitch = base_pitch
                new_tone = base_tone
                explicit = False
                continue
            if low == "none":
                new_mood = ""
                explicit = True
                continue
            prof = resolve_mood(tok)
            new_mood = prof.name if prof is not None else low
            continue
        if ":" not in tok:
            continue
        key, val = tok.split(":", 1)
        key = key.strip().lower()
        val = val.strip()
        if key == "mood":
            if val.lower() in ("reset", "default"):
                new_mood = base_mood
                explicit = False
            elif val.lower() == "none":
                new_mood = ""
                explicit = True
            else:
                prof = resolve_mood(val)
                new_mood = prof.name if prof is not None else val.lower()
                explicit = True
        elif key in ("speed", "rate"):
            if val.lower() in ("reset", "default"):
                new_speed = base_speed
            else:
                try:
                    spd = float(val.rstrip("xX"))
                    new_speed = max(0.5, min(2.0, spd))
                except ValueError:
                    pass
        elif key == "pitch":
            if val.lower() in ("reset", "default", "none"):
                new_pitch = base_pitch
            else:
                try:
                    new_pitch = max(-2.0, min(2.0, float(val)))
                except ValueError:
                    pass
        elif key in ("tone", "style"):
            if val.lower() in ("reset", "default"):
                new_tone = base_tone
            elif val.lower() == "none":
                new_tone = ""
            else:
                new_tone = val

    return new_mood, new_speed, new_pitch, new_tone, explicit


def _emit_text_segments(
    *,
    raw_text: str,
    role: str,
    cue: _CueState,
    mood: str = "",
    max_chars: int,
    sentence_pause_ms: int,
    pause_before_ms: int,
    pause_after_ms: int,
    chime_before: bool,
    chapter_title: str | None,
    section_index: int,
    source_line: int,
    pronounce_overrides: dict[str, str] | None = None,
    normalize_tech: bool = True,
    dialogue_contrast: bool = False,
) -> list[SpeechSegment]:
    """Split on inline `[pause: Ns]` / `[mood: ...]` / `[speed: ...]` / `[pitch: ...]` cues, sanitize, normalize, and chunk."""
    # Strip any inline non-directive HTML comments inside a paragraph.
    cleaned_raw = _COMMENT_RE.sub("", raw_text)

    # Tokenize inline [pause: ...], [mood: ...], [speed: ...], [pitch: ...], and [/mood] cues scoped to this paragraph.
    # Tuple: (part_raw, run_mood, run_speed, run_pitch, run_tone, explicit_inline_mood, inline_pause_after, has_explicit_pause)
    runs: list[tuple[str, str, float, float, str, bool, int, bool]] = []
    cur_mood = mood
    cur_speed = cue.speed
    cur_pitch = cue.pitch
    cur_tone = cue.tone
    cur_explicit_mood = False
    last_end = 0

    matches = list(_INLINE_CUE_RE.finditer(cleaned_raw))
    for m_idx, match in enumerate(matches):
        before = cleaned_raw[last_end : match.start()]
        if match.group("pause_val") is not None:
            val = float(match.group("pause_val"))
            unit = (match.group("pause_unit") or "s").lower()
            pause_ms = int(round(val)) if unit == "ms" else int(round(val * 1000.0))
            pause_ms = max(0, min(pause_ms, 30_000))
            runs.append((before, cur_mood, cur_speed, cur_pitch, cur_tone, cur_explicit_mood, pause_ms, True))
        else:
            if before.strip():
                # Look ahead: if a [pause: ...] immediately follows this mood/pitch cue, let [pause:] own the gap.
                next_is_immediate_pause = (
                    m_idx + 1 < len(matches)
                    and matches[m_idx + 1].group("pause_val") is not None
                    and not cleaned_raw[match.end() : matches[m_idx + 1].start()].strip()
                )
                stripped_before = before.rstrip()
                ends_sentence = (
                    stripped_before.endswith((".", "!", "?"))
                    and not stripped_before.endswith("...")
                )
                if next_is_immediate_pause:
                    pivot_pause = 0
                elif ends_sentence:
                    pivot_pause = sentence_pause_ms
                else:
                    # Mid-sentence mood/pitch pivot stays seamless (0ms + tight crossfade join).
                    pivot_pause = 0
                runs.append((before, cur_mood, cur_speed, cur_pitch, cur_tone, cur_explicit_mood, pivot_pause, False))
            cur_mood, cur_speed, cur_pitch, cur_tone, cur_explicit_mood = _apply_inline_mood_cue(
                match.group("mood_body"),
                speed_body=match.group("speed_body"),
                pitch_body=match.group("pitch_body"),
                is_close=bool(match.group("mood_close")),
                cur_mood=cur_mood,
                cur_speed=cur_speed,
                cur_pitch=cur_pitch,
                cur_tone=cur_tone,
                cur_explicit=cur_explicit_mood,
                base_mood=mood,
                base_speed=cue.speed,
                base_pitch=cue.pitch,
                base_tone=cue.tone,
            )
        last_end = match.end()

    tail = cleaned_raw[last_end:]
    if tail.strip():
        runs.append((tail, cur_mood, cur_speed, cur_pitch, cur_tone, cur_explicit_mood, 0, False))
    elif not runs:
        runs.append((tail, cur_mood, cur_speed, cur_pitch, cur_tone, cur_explicit_mood, 0, False))

    segments: list[SpeechSegment] = []
    carry_pause_before = pause_before_ms
    first_emitted = False

    for part_idx, (
        part_raw,
        run_mood,
        run_speed,
        run_pitch,
        run_tone,
        run_explicit_mood,
        inline_pause_after,
        has_explicit_pause,
    ) in enumerate(runs):
        plain = sanitize_text(_STRESS_RE.sub(r"\1", part_raw))
        plain = normalize_for_speech(
            plain,
            overrides=pronounce_overrides,
            enable_tech_defaults=normalize_tech,
        )
        raw_stress_terms: list[str] = []
        for m in _STRESS_RE.finditer(part_raw):
            clean_inner = sanitize_text(m.group(1))
            if not clean_inner:
                continue
            norm_inner = normalize_for_speech(
                clean_inner,
                overrides=pronounce_overrides,
                enable_tech_defaults=normalize_tech,
            )
            if norm_inner and norm_inner in plain:
                raw_stress_terms.append(norm_inner)
                continue
            # Context-sensitive normalizations (e.g. `==March 2==, 2026` -> `March second`) need trailing context.
            tail_ctx_m = re.match(r"^\s*(?:[,.;:!?](?:\s+\d{4}\b)?|\s+(?:1[6-9]\d\d|20\d\d)\b)", part_raw[m.end() :])
            if tail_ctx_m and tail_ctx_m.group(0).strip():
                ctx_raw = sanitize_text(tail_ctx_m.group(0))
                ctx_norm = normalize_for_speech(
                    ctx_raw,
                    overrides=pronounce_overrides,
                    enable_tech_defaults=normalize_tech,
                )
                combo_norm = normalize_for_speech(
                    f"{clean_inner}{ctx_raw}" if ctx_raw.startswith((",", ".", ";", ":", "!", "?")) else f"{clean_inner} {ctx_raw}",
                    overrides=pronounce_overrides,
                    enable_tech_defaults=normalize_tech,
                )
                if ctx_norm and combo_norm.endswith(ctx_norm):
                    candidate = combo_norm[: -len(ctx_norm)].strip()
                    if candidate and candidate in plain:
                        raw_stress_terms.append(candidate)
                        continue
            if norm_inner:
                raw_stress_terms.append(norm_inner)
        stress_terms = tuple(raw_stress_terms)
        if not plain:
            carry_pause_before += inline_pause_after
            continue

        use_dlg = dialogue_contrast and not run_explicit_mood
        mood_spans = _split_dialogue_spans(plain, run_mood) if use_dlg else [(plain, run_mood)]
        is_last_part = part_idx == len(runs) - 1
        for s_idx, (span_text, span_mood) in enumerate(mood_spans):
            chunks = chunk_text(span_text, max_chars=max_chars)
            is_last_span = s_idx == len(mood_spans) - 1
            for c_idx, ch in enumerate(chunks):
                is_first = not first_emitted
                is_last_chunk = is_last_span and (c_idx == len(chunks) - 1)
                ch_stress = tuple(term for term in stress_terms if term and term in ch)

                explicit_pause = False
                if is_last_chunk:
                    if has_explicit_pause:
                        p_after = inline_pause_after
                        explicit_pause = True
                    elif not is_last_part:
                        p_after = inline_pause_after
                    else:
                        p_after = pause_after_ms
                else:
                    # Non-terminal dialogue lead-ins ("She whispered,") get a gentle comma beat instead of a full stop.
                    ch_clean = ch.rstrip('"\'\u201d\u2019)]} ')
                    if ch_clean.endswith((".", "!", "?")) and not ch_clean.endswith("..."):
                        p_after = sentence_pause_ms
                    else:
                        p_after = 45

                segments.append(
                    SpeechSegment(
                        text=ch,
                        role=role,
                        voice_override=cue.voice,
                        engine_override=cue.engine,
                        tone=run_tone,
                        mood=span_mood,
                        speed=run_speed,
                        pitch=run_pitch,
                        stress_terms=ch_stress,
                        pause_before_ms=carry_pause_before if carry_pause_before else 0,
                        pause_after_ms=p_after,
                        explicit_pause_after=explicit_pause,
                        chime_before=chime_before if is_first else False,
                        chapter_title=chapter_title if is_first else None,
                        section_index=section_index,
                        source_line=source_line,
                    )
                )
                first_emitted = True
                carry_pause_before = 0

    # Preserve any trailing `[pause: Ns]` (e.g. after `[/mood]` or stacked `[pause:]` at paragraph end).
    if carry_pause_before > 0 and segments:
        if segments[-1].explicit_pause_after:
            segments[-1].pause_after_ms += carry_pause_before
        else:
            segments[-1].pause_after_ms = carry_pause_before
            segments[-1].explicit_pause_after = True

    return segments


def _strip_md_link_preserving_ipa(match: re.Match[str]) -> str:
    full = match.group(0)
    if full.startswith("!"):
        return ""
    # Preserve inline Kokoro IPA syntax `[word](/IPA/)` while stripping normal `[label](https://...)` URLs.
    inner_start = full.rfind("(")
    if inner_start != -1:
        target = full[inner_start + 1 : -1].strip()
        if len(target) >= 3 and target.startswith("/") and target.endswith("/") and "://" not in target:
            return full
    return match.group(1)


def sanitize_text(text: str) -> str:
    """Strip Markdown noise, URLs, and stray formatting into clean spoken prose."""
    s = _MD_LINK_RE.sub(_strip_md_link_preserving_ipa, text)
    s = _RAW_URL_RE.sub("", s)
    s = _INLINE_CODE_RE.sub(r"\1", s)
    s = _STRIKE_RE.sub(r"\1", s)
    # Apply bold/italic unwrap twice for nested `**_foo_**` while preserving snake_case identifiers.
    for _ in range(2):
        s = _BOLD_ITALIC_STAR_RE.sub(r"\2", s)
        s = _BOLD_ITALIC_UNDER_RE.sub(r"\2", s)
    s = s.replace("\u00a0", " ")
    # Normalize unicode fancy dashes and title pipes into clean pause-friendly commas.
    s = re.sub(r"\s*[\u2013\u2014]\s*", ", ", s)
    s = re.sub(r"\s*\|\s*", ", ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Remove orphan empty parentheses left after URL stripping.
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"\s+([,.;:?!])", r"\1", s)
    return s.strip()


def chunk_text(text: str, max_chars: int = 320) -> list[str]:
    """Split prose along sentence boundaries so every chunk stays within TTS safe limits."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    # Protect multi-word inline `[word here](/IPA/)` atoms so whitespace splitting never slices them apart.
    ipa_atoms: list[str] = []

    def _mask_ipa(match: re.Match[str]) -> str:
        idx = len(ipa_atoms)
        ipa_atoms.append(match.group(0))
        return f"\uE020{idx}\uE021"

    masked = _IPA_ATOM_RE.sub(_mask_ipa, text)
    sentences = _split_sentences(masked)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        if len(sent) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_sentence(sent, max_chars))
            continue

        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= max_chars:
            current = f"{current} {sent}"
        else:
            chunks.append(current)
            current = sent

    if current:
        chunks.append(current)

    if ipa_atoms:
        chunks = [re.sub(r"\uE020(\d+)\uE021", lambda m: ipa_atoms[int(m.group(1))], ch) for ch in chunks]
    return chunks


def _split_sentences(text: str) -> list[str]:
    """Sentence splitter that avoids breaking on decimals, versions, or abbreviations."""
    tokens = text.split()
    sentences: list[str] = []
    buf: list[str] = []

    for idx, tok in enumerate(tokens):
        buf.append(tok)
        clean_tok = tok.rstrip('"\'\u201d\u2019)]}')
        if not clean_tok:
            continue
        last = clean_tok[-1]
        if last in "?!":
            sentences.append(" ".join(buf))
            buf = []
        elif last == ".":
            low = clean_tok.lower()
            is_abbrev = low in _ABBREV_ENDINGS or (len(clean_tok) == 2 and clean_tok[0].isalpha())
            is_number_dot = bool(re.match(r"^\d+\.$", clean_tok))
            next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else ""
            next_lead = next_tok.lstrip('"\'\u201c\u2018([')
            is_mid_ellipsis = clean_tok.endswith("...") and bool(next_lead) and next_lead[0].islower()
            if not is_abbrev and not is_number_dot and not is_mid_ellipsis:
                sentences.append(" ".join(buf))
                buf = []

    if buf:
        sentences.append(" ".join(buf))
    return sentences


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Break an unusually long sentence on clause punctuation, falling back to word wrap."""
    clauses = re.split(r"(?<=[,;:])\s+", sentence)
    out: list[str] = []
    buf = ""
    for clause in clauses:
        if len(clause) > max_chars:
            if buf:
                out.append(buf)
                buf = ""
            words = clause.split()
            wbuf = ""
            for w in words:
                if not wbuf:
                    wbuf = w
                elif len(wbuf) + 1 + len(w) <= max_chars:
                    wbuf = f"{wbuf} {w}"
                else:
                    out.append(wbuf)
                    wbuf = w
            if wbuf:
                out.append(wbuf)
            continue

        if not buf:
            buf = clause
        elif len(buf) + 1 + len(clause) <= max_chars:
            buf = f"{buf} {clause}"
        else:
            out.append(buf)
            buf = clause
    if buf:
        out.append(buf)
    return out
