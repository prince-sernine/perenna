"""End-to-end pipeline, incremental cache-hit, PDF ingestion, and split output tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pymupdf

from perenna.backends import BackendPool, SynthesisRequest, SynthesisResult
from perenna.config import RenderConfig
from perenna.pipeline import render_file


class _MockBackend:
    name = "kokoro"
    model_id = "mock-tts-v1"

    def __init__(self) -> None:
        self.calls: list[SynthesisRequest] = []

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self.calls.append(request)
        sr = 24000
        dur = 0.25
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        freq = 320.0 if "george" in request.voice else 220.0
        audio = 0.2 * np.sin(2.0 * np.pi * freq * t).astype(np.float32)
        return SynthesisResult(audio=audio, sample_rate=sr)

    def list_voices(self) -> list[str]:
        return ["am_michael", "bm_george"]

    def close(self) -> None:
        pass


def test_incremental_rebuild_only_resynthesizes_edited_block(tmp_path: Path) -> None:
    md_path = tmp_path / "interview.md"
    md_path.write_text(
        "# Prep\n\n### 1. First question?\n\n> Answer one stays fixed.\n\n"
        "### 2. Second question?\n\n> Answer two initial version.\n",
        encoding="utf-8",
    )

    cfg = RenderConfig(cache_dir=tmp_path / "cache", split=True)
    mock_backend = _MockBackend()
    pool = BackendPool(cfg)
    pool.register("kokoro", mock_backend)

    first = render_file(md_path, cfg, pool=pool)
    assert first.output.output_path == tmp_path / "interview.mp3"
    assert first.output.output_path.exists()
    assert first.cache_hits == 0
    assert first.synthesized == first.total_segments
    assert first.playlist_path is not None and first.playlist_path.exists()
    assert len(first.split_tracks) >= 2

    # Edit only Answer 2 -> every other segment should come straight from cache!
    md_path.write_text(
        "# Prep\n\n### 1. First question?\n\n> Answer one stays fixed.\n\n"
        "### 2. Second question?\n\n> Answer two updated with sharper phrasing.\n",
        encoding="utf-8",
    )
    second = render_file(md_path, cfg, pool=pool)
    assert second.synthesized == 1
    assert second.cache_hits == second.total_segments - 1


def test_pdf_extraction_and_render_pipeline(tmp_path: Path) -> None:
    pdf_path = tmp_path / "brief.pdf"
    doc = pymupdf.open()
    for page_num in range(1, 4):
        page = doc.new_page()
        page.insert_text((72, 40), "CONFIDENTIAL BRIEF", fontsize=9)
        if page_num == 1:
            page.insert_text((72, 90), "Architecture Overview", fontsize=18)
        page.insert_text(
            (72, 130),
            f"Section {page_num} explains resilient pipelines and deterministic replay.",
            fontsize=11,
        )
        page.insert_text((280, 780), f"Page {page_num} of 3", fontsize=9)
    doc.save(pdf_path)
    doc.close()

    cfg = RenderConfig(cache_dir=tmp_path / "cache")
    mock_backend = _MockBackend()
    pool = BackendPool(cfg)
    pool.register("kokoro", mock_backend)

    stats = render_file(pdf_path, cfg, pool=pool)
    assert stats.output.output_path == tmp_path / "brief.mp3"
    assert stats.output.output_path.exists()
    spoken = " ".join(seg.text for seg in stats.script.segments)
    assert "CONFIDENTIAL BRIEF" not in spoken
    assert "Page 2 of 3" not in spoken
    assert "Architecture Overview" in spoken
    assert "deterministic replay" in spoken
