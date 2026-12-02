"""Tests for hybrid cue parsing, Q&A detection, --spoken-only, tables, and chunking."""

from __future__ import annotations

from perenna.config import RenderConfig
from perenna.parser import chunk_text, parse_text, sanitize_text


def test_hybrid_cues_skip_stress_and_inline_pause() -> None:
    md = """# Systems Prep

### 1. Why use idempotent consumers?

<!-- voice: candidate | tone: calm, deliberate | speed: 0.92 -->
Network retries happen. [pause: 1.5s] What holds up is ==at-least-once delivery== with idempotent state.

<!-- skip -->
Coaching note: do not ramble here.
<!-- /skip -->

### 2. How do you handle backpressure?

> Bound queues early and shed load cleanly.
"""
    cfg = RenderConfig(mode="auto", recall=False, chime=True)
    script = parse_text(md, cfg, title="Prep")

    assert script.detected_mode == "qa"
    assert script.skipped_blocks == 1
    assert all("do not ramble" not in seg.text for seg in script.segments)

    # First question heading uses interviewer role and strips "1. " for spoken text.
    q1 = next(s for s in script.segments if s.chapter_title == "1. Why use idempotent consumers?")
    assert q1.role == "interviewer"
    assert q1.text == "Why use idempotent consumers?"
    assert q1.pause_after_ms == 1200

    # Inline pause splits the answer cleanly and records pause + stress terms.
    a1_parts = [s for s in script.segments if s.section_index == 1 and s.role == "candidate"]
    assert len(a1_parts) == 2
    assert a1_parts[0].text == "Network retries happen."
    assert a1_parts[0].pause_after_ms == 1500
    assert a1_parts[0].tone == "calm, deliberate"
    assert a1_parts[0].speed == 0.92
    assert a1_parts[1].stress_terms == ("at-least-once delivery",)
    assert "==" not in a1_parts[1].text

    # Second question resets prior section cue state automatically and enables chime.
    q2 = next(s for s in script.segments if s.chapter_title == "2. How do you handle backpressure?")
    assert q2.role == "interviewer"
    assert q2.voice_override is None
    assert q2.tone == ""
    assert q2.speed == cfg.speed
    assert q2.chime_before is True


def test_inline_mood_transitions_and_paragraph_scoping() -> None:
    md = (
        "<!-- mood: story | speed: 0.96 -->\n"
        "[mood: punchy | speed: 0.94] I got one thing right in this life, "
        "[mood: deadpan] and I am not leaving her behind.\n\n"
        "Next paragraph returns to the block default.\n\n"
        "They weren't bleeding until I felt her tears [mood: hushed | speed: 0.91] on my Margiela shirt.\n\n"
        "Start steady, [pause: 0.35s] [mood: urgent] then move fast, [/mood] then settle.\n"
    )
    script = parse_text(md, RenderConfig(mode="narrator"))
    segs = script.segments

    # 1. Mid-sentence pivot after comma stays seamless (0ms) so StyleTTS2 never stutters; speed resets to block 0.96.
    assert segs[0].text == "I got one thing right in this life,"
    assert segs[0].mood == "punchy"
    assert segs[0].speed == 0.94
    assert segs[0].pause_after_ms == 0
    assert segs[0].explicit_pause_after is False

    assert segs[1].text == "and I am not leaving her behind."
    assert segs[1].mood == "deadpan"
    assert segs[1].speed == 0.96

    # 2. Inline mood never leaks onto the next paragraph.
    assert segs[2].text == "Next paragraph returns to the block default."
    assert segs[2].mood == "story"
    assert segs[2].speed == 0.96

    # 3. Mid-phrase pivot (no trailing punctuation) joins tightly at 0ms extra pause.
    assert segs[3].text == "They weren't bleeding until I felt her tears"
    assert segs[3].pause_after_ms == 0
    assert segs[3].explicit_pause_after is False
    assert segs[4].text == "on my Margiela shirt."
    assert segs[4].mood == "hushed"
    assert segs[4].speed == 0.91

    # 4. Explicit [pause:] adjacent to [mood:] keeps exact 350ms without double-pausing, and [/mood] resets cleanly.
    assert segs[5].text == "Start steady,"
    assert segs[5].pause_after_ms == 350
    assert segs[5].explicit_pause_after is True
    assert segs[6].text == "then move fast,"
    assert segs[6].mood == "urgent"
    assert segs[7].text == "then settle."
    assert segs[7].mood == "story"

    # 5. [mood:] immediately followed by [pause: 2s] preserves exact 2000ms (no 90ms stack), and trailing [/mood] keeps paragraph gap.
    md_edge = "Hello world. [mood: deadpan] [pause: 2s] Next. [/mood]\n\nSecond para.\n"
    edge_segs = parse_text(md_edge, RenderConfig(mode="narrator")).segments
    assert edge_segs[0].pause_after_ms == 0
    assert edge_segs[1].text == "Next."
    assert edge_segs[1].pause_before_ms == 2000
    assert edge_segs[1].pause_after_ms == 520
    assert edge_segs[1].explicit_pause_after is False

    # 6. Full-sentence [mood:] keeps normal sentence_pause_ms (180ms); standalone [speed:] & [mood: reset | speed:] work.
    md_inline = "First sentence. [mood: punchy] Second. [mood: reset | speed: 1.08] Third. [speed: 1.12] Fourth.\n"
    in_segs = parse_text(md_inline, RenderConfig(mode="narrator")).segments
    assert in_segs[0].pause_after_ms == 180
    assert in_segs[2].speed == 1.08
    assert in_segs[3].speed == 1.12

    # 7. Curly quotes split cleanly in chunk_text, mid-sentence ellipsis stays intact, and inline [word](/IPA/) survives sanitize.
    assert len(chunk_text("\u201cRun now!\u201d \u201cAre you sure?\u201d", max_chars=16)) == 2
    assert len(chunk_text("Her hands were caressing my back... lulling me to sleep.", max_chars=200)) == 1
    assert parse_text("Softly [lulling](/lˈʌlɪŋ/) me.", RenderConfig(mode="narrator")).segments[0].text == "Softly [lulling](/lˈʌlɪŋ/) me."


def test_spoken_only_keeps_quotes_and_drops_coaching_and_orphan_headings() -> None:
    md = """# Study Deck

## Background context only

This paragraph is just study notes and has no spoken quote.

## Interview questions

### 1. Tell me about a hard outage

> We isolated a stalled worker queue and replayed the missed window safely.

**Cadence:** Pause after the first sentence. Stress isolated.

### 2. What changed afterward?

> We added dead-letter alerts and replay drills.
"""
    cfg = RenderConfig(spoken_only=True)
    script = parse_text(md, cfg)

    chapters = [s.chapter_title for s in script.segments if s.chapter_title]
    assert "Background context only" not in chapters
    assert "1. Tell me about a hard outage" in chapters
    assert "2. What changed afterward?" in chapters
    all_text = " ".join(s.text for s in script.segments)
    assert "Coaching" not in all_text
    assert "Cadence" not in all_text
    assert "stalled worker queue" in all_text


def test_table_narration_and_sanitizer() -> None:
    md = """## Summary Table

| Topic | Key point |
| --- | --- |
| Cache | SHA-256 keyed by voice and text |
| Watcher | Debounced rebuild on save |

Check [the docs](https://example.com/docs) and `perenna --watch` at https://example.com.
"""
    cfg = RenderConfig(mode="narrator")
    script = parse_text(md, cfg)
    joined = " ".join(s.text for s in script.segments)
    assert "Cache: SHA-256 keyed by voice and text." in joined
    assert "Watcher: Debounced rebuild on save." in joined
    assert "https://" not in joined
    assert "the docs" in joined
    assert "`" not in joined


def test_chunk_text_respects_abbreviations_and_limit() -> None:
    text = (
        "Dr. Sernine reviewed v1.0 metrics, e.g. latency at 3.14 ms across U.S. nodes. "
        "Every chunk stays safely below the phoneme cap so speech never truncates mid-thought. "
        "Even long explanations split cleanly at sentence boundaries without losing cadence."
    )
    chunks = chunk_text(text, max_chars=140)
    assert len(chunks) >= 2
    assert all(len(c) <= 140 for c in chunks)
    assert "Dr. Sernine reviewed v1.0 metrics" in chunks[0]


def test_sanitize_strips_markdown_noise() -> None:
    raw = "**Bold** | *italic* with _under_ and snake_case_var and ~~old~~ and `code` \u2014 clean [link](https://example.org)!"
    assert sanitize_text(raw) == "Bold, italic with under and snake_case_var and old and code, clean link!"


def test_extract_document_strips_windows_utf8_bom(tmp_path) -> None:
    from perenna.extractors import extract_document

    bom_md = tmp_path / "bom.md"
    bom_md.write_bytes(b"\xef\xbb\xbf# Title With BOM\n\nBody text.\n")
    doc = extract_document(bom_md)
    script = parse_text(doc.text, RenderConfig(), title=doc.title)
    assert script.segments[0].text == "Title With BOM"
    assert "#" not in script.segments[0].text
