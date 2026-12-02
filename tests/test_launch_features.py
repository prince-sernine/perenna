"""Tests for EPUB extraction, pronunciation normalization, dialogue contrast, mastering, telemetry, and Qwen fallback."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from mutagen.id3 import ID3

from perenna.audio import ChapterMark, write_mp3
from perenna.backends import BackendPool, SynthesisRequest, SynthesisResult
from perenna.cli import main
from perenna.config import RenderConfig
from perenna.extractors import extract_document, extract_to_voice_markdown
from perenna.parser import parse_text
from perenna.pipeline import render_file
from perenna.progress import ProgressReporter, list_recent_jobs
from perenna.pronounce import normalize_for_speech


class _TinyBackend:
    name = "kokoro"
    model_id = "tiny-v1"
    device_label = "Kokoro CPU (4c)"

    def __init__(self) -> None:
        self.calls: list[SynthesisRequest] = []

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self.calls.append(request)
        sr = 24000
        t = np.linspace(0.0, 0.20, int(sr * 0.20), endpoint=False, dtype=np.float32)
        audio = 0.22 * np.sin(2.0 * np.pi * 240.0 * t).astype(np.float32)
        return SynthesisResult(audio=audio, sample_rate=sr)

    def list_voices(self) -> list[str]:
        return ["am_michael", "af_heart"]

    def close(self) -> None:
        pass


def _make_sample_epub(path: Path) -> Path:
    container_xml = (
        '<?xml version="1.0"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles>"
        '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles>"
        "</container>"
    )
    opf_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:title>Signal In The Static</dc:title>"
        "</metadata>"
        "<manifest>"
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
        '<item id="ch1" href="Chapter%201.xhtml" media-type="application/xhtml+xml"/>'
        "</manifest>"
        "<spine><itemref idref=\"nav\"/><itemref idref=\"ch1\"/></spine>"
        "</package>"
    )
    ch1_xhtml = (
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        "<head><title>Ignored Title</title></head>"
        "<body>"
        "<h1>Chapter One</h1>"
        '<p>Opening paragraph with <span epub:type="pagebreak">14</span> clean prose.</p>'
        '<aside epub:type="footnote"><p>Drop this footnote text.</p></aside>'
        "<p>Closing paragraph stays completely intact.</p>"
        "</body></html>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        zf.writestr("OEBPS/nav.xhtml", "<html><body><nav>TOC</nav></body></html>")
        zf.writestr("OEBPS/Chapter 1.xhtml", ch1_xhtml)
    return path


def test_epub_extraction_skips_pagebreaks_footnotes_and_generates_voice_md(tmp_path: Path) -> None:
    epub_path = _make_sample_epub(tmp_path / "signal.epub")
    doc = extract_document(epub_path)

    assert doc.kind == "epub"
    assert doc.title == "Signal In The Static"
    assert "# Chapter One" in doc.text
    assert "Opening paragraph with clean prose." in doc.text
    assert "Closing paragraph stays completely intact." in doc.text
    assert "Drop this footnote text" not in doc.text
    assert "Ignored Title" not in doc.text

    voice_md = extract_to_voice_markdown(epub_path, mode="narrator")
    assert 'title: "Signal In The Static"' in voice_md
    assert "flow: true" in voice_md
    assert "dynamic: false" in voice_md
    assert "# Chapter One" in voice_md


def test_pronunciation_normalization_and_frontmatter_overrides() -> None:
    raw = "PostgreSQL v1.2.3 handled $10M traffic in 100ms using kubectl, PyPI, and ONNX in 2026."
    norm = normalize_for_speech(raw, overrides={"Sernine": "Sairneen"})
    assert "postgres Q L" in norm
    assert "version 1.2.3" in norm
    assert "10 million dollars" in norm
    assert "100 milliseconds" in norm
    assert "kube control" in norm
    assert "pie P I" in norm
    assert "onnix" in norm
    assert "twenty 26" in norm

    md = (
        "---\n"
        "mode: narrator\n"
        "pronounce:\n"
        "  Sernine: Sairneen\n"
        "  Perenna: Pehrenuh\n"
        "  Margiela: /mɑːɹdʒˈɛlə/\n"
        "---\n\n"
        "Sernine built ==Perenna== on gRPC wearing Margiela.\n"
    )
    script = parse_text(md, RenderConfig())
    seg = script.segments[0]
    assert seg.text == "Sairneen built Pehrenuh on G R P C wearing [Margiela](/mɑːɹdʒˈɛlə/)."
    assert seg.stress_terms == ("Pehrenuh",)

    raw_script = parse_text("PostgreSQL and 100ms stay untouched.", RenderConfig(normalize_tech=False))
    assert "PostgreSQL" in raw_script.segments[0].text
    assert "100ms" in raw_script.segments[0].text

    # Dates, 19xx years, year ranges, decades, ISO dates untouched, comma-decimals, override precedence:
    assert normalize_for_speech("Born November 6, 1961.") == "Born November sixth, nineteen 61."
    assert normalize_for_speech("From 1984-2026 in the 1990s on 2026-12-02.") == (
        "From nineteen 84 to twenty 26 in the nineteen nineties on 2026-12-02."
    )
    assert normalize_for_speech("Paid $10,000.50 and $2024.50 in 2025ms.") == "Paid 10,000.50 dollars and 2024.50 dollars in 2025 milliseconds."
    assert normalize_for_speech("CUDA and cuda", overrides={"cuda": "C U D A"}) == "C U D A and C U D A"


def test_novel_quoted_dialogue_contrast_and_explicit_mood_override() -> None:
    md = (
        "Rain hammered the glass. \"Where is the backup drive?\" she asked. "
        "He checked the \"cache\" label. \"Pull the plug right now!\"\n\n"
        "<!-- mood: hushed -->\n"
        "\"Stay quiet until the fans spin down,\" he whispered.\n"
    )
    cfg = RenderConfig(mode="narrator", mood="story", dialogue_contrast=True)
    script = parse_text(md, cfg)

    by_text = [(s.text, s.mood) for s in script.segments]
    assert any("Rain hammered" in t and m == "story" for t, m in by_text)
    assert any("Where is the backup drive?" in t and m == "curious" for t, m in by_text)
    # Single scare-quoted word stays inside narration instead of flipping mood.
    assert any('"cache"' in t and m == "story" for t, m in by_text)
    assert any("Pull the plug right now!" in t and m == "punchy" for t, m in by_text)
    # Explicit inline mood directive overrides automatic dialogue contrast.
    assert any("Stay quiet until" in t and m == "hushed" for t, m in by_text)


def test_mastering_chain_and_raw_audio_both_produce_valid_chaptered_mp3(tmp_path: Path) -> None:
    sr = 24000
    t = np.linspace(0.0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)
    wave_sig = (0.18 * np.sin(2.0 * np.pi * 220.0 * t) + 0.06 * np.sin(2.0 * np.pi * 2800.0 * t)).astype(np.float32)
    chapters = [ChapterMark("Intro", 0, 800)]

    mastered = tmp_path / "mastered.mp3"
    raw = tmp_path / "raw.mp3"
    write_mp3(wave_sig, mastered, sample_rate=sr, chapters=chapters, master=True)
    write_mp3(wave_sig, raw, sample_rate=sr, chapters=chapters, master=False)

    assert mastered.exists() and raw.exists()
    assert mastered.read_bytes() != raw.read_bytes()
    assert len(ID3(mastered).getall("CHAP")) == 1


def test_progress_ndjson_status_file_and_recent_jobs(tmp_path: Path) -> None:
    md_path = tmp_path / "doc.md"
    md_path.write_text("# Brief\n\nFirst sentence. Second sentence.\n", encoding="utf-8")
    cache_dir = tmp_path / "cache"
    status_file = tmp_path / "custom-status.json"
    json_buf = io.StringIO()

    cfg = RenderConfig(cache_dir=cache_dir)
    pool = BackendPool(cfg)
    pool.register("kokoro", _TinyBackend())

    reporter = ProgressReporter(
        source_path=md_path,
        output_path=tmp_path / "doc.mp3",
        total_segments=2,
        engine="kokoro",
        cache_dir=cache_dir,
        json_mode=True,
        status_file=status_file,
        json_stream=json_buf,
    )
    stats = render_file(md_path, cfg, pool=pool, progress=reporter)
    assert stats.output.output_path.exists()

    events = [json.loads(line) for line in json_buf.getvalue().splitlines() if line.strip()]
    event_names = [e["event"] for e in events]
    assert event_names[0] == "start"
    assert "progress" in event_names
    assert "encoding" in event_names
    assert event_names[-1] == "completed"

    assert status_file.exists()
    snap = json.loads(status_file.read_text(encoding="utf-8"))
    assert snap["status"] == "completed"
    assert snap["percent"] == 100.0

    jobs = list_recent_jobs(cache_dir)
    assert len(jobs) == 1
    assert jobs[0]["job_id"] == reporter.job_id


def test_inline_qwen_falls_back_to_kokoro_while_strict_engine_fails_loudly(tmp_path: Path, monkeypatch) -> None:
    md_path = tmp_path / "mixed.md"
    md_path.write_text(
        "# Scene\n\n<!-- engine: qwen | voice: Ryan -->\nHero line delivered with weight.\n",
        encoding="utf-8",
    )

    monkeypatch.setattr("perenna.backends.importlib.util.find_spec", lambda _name: None)

    notices: list[str] = []
    cfg_fallback = RenderConfig(cache_dir=tmp_path / "c1", qwen_python=None, strict_engine=False)
    tiny = _TinyBackend()
    pool = BackendPool(cfg_fallback)
    pool.register("kokoro", tiny)

    stats = render_file(md_path, cfg_fallback, pool=pool, on_status=notices.append)
    assert stats.output.output_path.exists()
    assert any("fell back to Kokoro" in n for n in notices)
    # Qwen voice `Ryan` mapped cleanly onto Kokoro `am_michael@0.4*af_heart` instead of crashing.
    assert any(req.voice == "am_michael@0.4*af_heart" for req in tiny.calls)

    cfg_strict = RenderConfig(cache_dir=tmp_path / "c2", engine="qwen", qwen_python=None, strict_engine=True)
    with pytest.raises(RuntimeError, match="perenna setup qwen"):
        render_file(md_path, cfg_strict)


def test_cli_presets_doctor_extract_and_status(tmp_path: Path) -> None:
    runner = CliRunner()

    p_res = runner.invoke(main, ["presets"])
    assert p_res.exit_code == 0, p_res.output
    for name in ("interview", "drill", "novel", "voiceover", "paper"):
        assert name in p_res.output

    d_res = runner.invoke(main, ["doctor", "--json", "--cache-dir", str(tmp_path / "cache")])
    assert d_res.exit_code == 0, d_res.output
    doc_data = json.loads(d_res.output)
    assert "physical_cores" in doc_data
    assert "ort_providers" in doc_data

    epub_path = _make_sample_epub(tmp_path / "novel.epub")
    e_res = runner.invoke(main, ["extract", str(epub_path)])
    assert e_res.exit_code == 0, e_res.output
    extracted_md = tmp_path / "novel.voice.md"
    assert extracted_md.exists()

    s_res = runner.invoke(main, ["status", "--json", "--cache-dir", str(tmp_path / "cache")])
    assert s_res.exit_code == 0, s_res.output
    assert json.loads(s_res.output) == []

    bad_w = runner.invoke(main, [str(extracted_md), "--workers", "99"])
    assert bad_w.exit_code != 0
    assert "between 1 and 8" in bad_w.output


def test_parallel_kokoro_synthesis_matches_sequential_order_and_deduplicates(tmp_path: Path) -> None:
    import threading
    import time

    class _ParallelStubBackend:
        name = "kokoro"
        model_id = "par-stub-v1"
        device_label = "Kokoro CPU (2w x 2t)"

        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.prepared: list[int] = []
            self.calls: list[str] = []

        def recommended_workers(self, uncached_count: int, requested: int = 0) -> int:
            if requested > 0:
                return min(requested, uncached_count)
            return 2 if uncached_count >= 4 else 1

        def prepare_workers(self, target_workers: int) -> int:
            self.prepared.append(target_workers)
            return target_workers

        def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
            time.sleep(0.015)
            with self._lock:
                self.calls.append(request.text)
            sr = 24000
            freq = 200.0 + (sum(ord(ch) for ch in request.text) % 200)
            t = np.linspace(0.0, 0.18, int(sr * 0.18), endpoint=False, dtype=np.float32)
            audio = 0.2 * np.sin(2.0 * np.pi * freq * t).astype(np.float32)
            return SynthesisResult(audio=audio, sample_rate=sr)

        def list_voices(self) -> list[str]:
            return ["am_michael"]

        def close(self) -> None:
            pass

    md_path = tmp_path / "batch.md"
    md_path.write_text(
        "# Batch\n\n"
        "Alpha paragraph one.\n\n"
        "Checkpoint verified.\n\n"
        "Beta paragraph two.\n\n"
        "Gamma paragraph three.\n\n"
        "Checkpoint verified.\n",
        encoding="utf-8",
    )

    seq_stub = _ParallelStubBackend()
    seq_cfg = RenderConfig(cache_dir=tmp_path / "c_seq", workers=1)
    seq_pool = BackendPool(seq_cfg)
    seq_pool.register("kokoro", seq_stub)
    seq_stats = render_file(md_path, seq_cfg, output_path=tmp_path / "seq.mp3", pool=seq_pool)

    par_stub = _ParallelStubBackend()
    par_cfg = RenderConfig(cache_dir=tmp_path / "c_par", workers=2)
    par_pool = BackendPool(par_cfg)
    par_pool.register("kokoro", par_stub)
    par_stats = render_file(md_path, par_cfg, output_path=tmp_path / "par.mp3", pool=par_pool)

    assert seq_stub.prepared == []
    assert par_stub.prepared == [2]
    assert seq_stats.total_segments == par_stats.total_segments == 6
    # Duplicate "Checkpoint verified." synthesized once in both modes.
    assert seq_stats.synthesized == par_stats.synthesized == 5
    assert seq_stats.cache_hits == par_stats.cache_hits == 1
    assert abs(seq_stats.output.duration_seconds - par_stats.output.duration_seconds) < 0.001
    assert (tmp_path / "seq.mp3").read_bytes() == (tmp_path / "par.mp3").read_bytes()


def test_kokoro_recommended_workers_scaling_and_tiny_guardrail(tmp_path: Path) -> None:
    from unittest import mock

    from perenna.backends.kokoro import KokoroBackend
    from perenna.hardware import NvidiaGpuInfo

    b_cpu = KokoroBackend(tmp_path, device="cpu")
    with mock.patch("perenna.backends.kokoro.physical_cpu_cores", return_value=4):
        assert b_cpu.recommended_workers(3, requested=0) == 1
        assert b_cpu.recommended_workers(8, requested=0) == 2
        assert b_cpu.recommended_workers(8, requested=1) == 1
    with mock.patch("perenna.backends.kokoro.physical_cpu_cores", return_value=8):
        assert b_cpu.recommended_workers(8, requested=0) == 4

    b_gpu = KokoroBackend(tmp_path, device="gpu")
    b_gpu.active_provider = "CUDAExecutionProvider"
    with mock.patch(
        "perenna.backends.kokoro.detect_nvidia_gpu",
        return_value=NvidiaGpuInfo("GTX 1060", 6, 1, "582.66", 6144),
    ):
        assert b_gpu.recommended_workers(3, requested=0) == 1
        assert b_gpu.recommended_workers(8, requested=0) == 2
    with mock.patch(
        "perenna.backends.kokoro.detect_nvidia_gpu",
        return_value=NvidiaGpuInfo("GT 1030", 6, 1, "582.66", 2048),
    ):
        assert b_gpu.recommended_workers(8, requested=0) == 1

