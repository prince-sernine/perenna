"""CLI smoke tests using Click's CliRunner."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from perenna.cli import main


def test_cli_inspect_and_cache_and_voices(tmp_path: Path) -> None:
    sample = tmp_path / "sample.md"
    sample.write_text(
        "# System Design\n\n### 1. Why partition by tenant?\n\n"
        "<!-- tone: calm, crisp -->\n"
        "> It isolates noisy neighbors and keeps ==blast radius small==.\n\n"
        "**Cadence:** Keep it tight.\n",
        encoding="utf-8",
    )

    runner = CliRunner()
    res = runner.invoke(main, ["inspect", str(sample), "--spoken-only"])
    assert res.exit_code == 0, res.output
    assert "Mode:     qa (spoken_only=True, dynamic=False, contrast=True)" in res.output
    assert "mood=curious" in res.output
    assert "blast radius small" in res.output
    assert "Cadence" not in res.output

    v_res = runner.invoke(main, ["voices"])
    assert v_res.exit_code == 0, v_res.output
    assert "am_michael" in v_res.output
    assert "Ryan" in v_res.output
    assert "female" in v_res.output
    assert "skeptical" in v_res.output
    assert "deadpan" in v_res.output

    c_res = runner.invoke(main, ["cache", "--cache-dir", str(tmp_path / "c")])
    assert c_res.exit_code == 0, c_res.output
    assert "Segments:    0 files" in c_res.output
