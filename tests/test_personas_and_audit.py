"""Tests for Persona Studio, upfront voice validation, cross-OS core detection, setup rollback, and Qwen batching."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from click.testing import CliRunner

from perenna.audio import concat_smooth
from perenna.backends import BackendPool, SynthesisRequest, SynthesisResult
from perenna.backends.qwen import QwenBackend
from perenna.cli import main
from perenna.config import RenderConfig
from perenna.hardware import NvidiaGpuInfo, physical_cpu_cores
from perenna.personas import (
    PersonaSpec,
    check_cross_gender_timbre_warning,
    delete_persona,
    load_personas,
    save_persona,
    validate_voice_spec,
)
from perenna.pipeline import render_file


class _RecordBackend:
    name = "kokoro"
    model_id = "rec-v1"
    device_label = "Kokoro CPU (4c)"

    def __init__(self) -> None:
        self.requests: list[SynthesisRequest] = []

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self.requests.append(request)
        sr = 24000
        t = np.linspace(0.0, 0.2, int(sr * 0.2), endpoint=False, dtype=np.float32)
        audio = 0.2 * np.sin(2.0 * np.pi * 240.0 * t).astype(np.float32)
        return SynthesisResult(audio=audio, sample_rate=sr)

    def list_voices(self) -> list[str]:
        return ["am_michael", "af_heart"]

    def close(self) -> None:
        pass


def test_persona_crud_cli_and_cross_gender_timbre_warning(tmp_path: Path) -> None:
    store = tmp_path / "personas.yml"
    spec = PersonaSpec(
        name="noir_detective",
        voice="0.6*am_fenrir+0.4*am_michael@0.5*af_heart",
        mood="deadpan",
        speed=0.92,
        qwen_voice="Uncle_Fu",
        notes="Low gravelly detective",
    )
    save_persona(spec, target_path=store)
    loaded = load_personas(tmp_path, include_global=False)
    assert "noir_detective" in loaded
    assert loaded["noir_detective"].mood == "deadpan"
    assert loaded["noir_detective"].speed == 0.92

    # Cross-gender @ graft is clean; same-gender + blend is clean; opposite-gender + timbre warns.
    assert check_cross_gender_timbre_warning("am_michael@0.5*af_heart") is None
    assert check_cross_gender_timbre_warning("0.6*am_fenrir+0.4*am_michael@0.5*af_heart") is None
    warn = check_cross_gender_timbre_warning("0.5*am_michael+0.5*af_heart")
    assert warn is not None and "androgynous" in warn

    assert delete_persona("noir_detective", target_path=store) is True
    assert load_personas(tmp_path, include_global=False) == {}

    runner = CliRunner()
    c_dir = tmp_path / "cli_cache"
    res_save = runner.invoke(
        main,
        [
            "persona",
            "save",
            "studio_host",
            "af_heart@0.45*bf_emma",
            "--mood",
            "punchy",
            "--speed",
            "0.98",
            "--cache-dir",
            str(c_dir),
        ],
    )
    assert res_save.exit_code == 0, res_save.output
    assert "Saved persona 'studio_host'" in res_save.output

    res_list = runner.invoke(main, ["persona", "list", "--cache-dir", str(c_dir)])
    assert res_list.exit_code == 0, res_list.output
    assert "studio_host" in res_list.output
    assert "af_heart@0.45*bf_emma" in res_list.output

    res_del = runner.invoke(main, ["persona", "delete", "studio_host", "--cache-dir", str(c_dir)])
    assert res_del.exit_code == 0, res_del.output


def test_persona_resolution_and_upfront_voice_validation(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    save_persona(
        PersonaSpec(
            name="noir",
            voice="0.6*am_fenrir+0.4*am_michael@0.5*af_heart",
            mood="deadpan",
            speed=0.91,
            qwen_voice="Uncle_Fu",
        ),
        target_path=cache_dir / "personas.yml",
    )

    md = tmp_path / "scene.md"
    md.write_text(
        "# Noir Scene\n\n"
        "<!-- voice: noir -->\n"
        "Rain hit the glass.\n\n"
        "<!-- voice: am_michale -->\n"
        "Typo voice falls back safely.\n",
        encoding="utf-8",
    )

    notices: list[str] = []
    rec = _RecordBackend()
    cfg = RenderConfig(cache_dir=cache_dir)
    pool = BackendPool(cfg)
    pool.register("kokoro", rec)

    stats = render_file(md, cfg, pool=pool, on_status=notices.append)
    assert stats.output.output_path.exists()
    # Saved persona resolved voice + inherited default mood & speed.
    noir_req = next(r for r in rec.requests if "Rain hit the glass" in r.text)
    assert noir_req.voice == "0.6*am_fenrir+0.4*am_michael@0.5*af_heart"
    assert noir_req.mood == "deadpan"
    assert noir_req.speed == 0.91
    # Inline typo warned with fuzzy suggestion and fell back cleanly instead of crashing.
    assert any("am_michale" in n and "am_michael" in n for n in notices)

    # Strict mode rejects inline typos before chunk 1.
    strict_cfg = RenderConfig(cache_dir=cache_dir, strict_voices=True)
    strict_pool = BackendPool(strict_cfg)
    strict_pool.register("kokoro", _RecordBackend())
    with pytest.raises(ValueError, match="did you mean:.*am_michael"):
        render_file(md, strict_cfg, pool=strict_pool)

    # Explicit CLI --voice typo fails immediately upfront.
    bad_cli_cfg = RenderConfig(cache_dir=cache_dir, voice="af_hearrt")
    with pytest.raises(ValueError, match="did you mean:.*af_heart"):
        render_file(md, bad_cli_cfg, pool=strict_pool)

    ok_v, bad_tok, sugg = validate_voice_spec("am_michale", engine="kokoro")
    assert not ok_v and bad_tok == "am_michale" and "am_michael" in sugg


def test_cross_os_physical_cpu_cores_macos_and_linux(monkeypatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "psutil", None)

    with (
        mock.patch("perenna.hardware.platform.system", return_value="Darwin"),
        mock.patch(
            "perenna.hardware.subprocess.run",
            return_value=subprocess.CompletedProcess(["sysctl"], 0, stdout="10\n", stderr=""),
        ),
    ):
        assert physical_cpu_cores() == 10

    fake_cpuinfo = "\n".join(
        f"processor\t: {i}\nphysical id\t: 0\ncore id\t\t: {i % 4}\n"
        for i in range(8)
    )
    with (
        mock.patch("perenna.hardware.platform.system", return_value="Linux"),
        mock.patch("perenna.hardware.Path.read_text", return_value=fake_cpuinfo),
    ):
        assert physical_cpu_cores() == 4


def test_setup_gpu_restores_cpu_onnxruntime_on_pip_failure(tmp_path: Path) -> None:
    runner = CliRunner()
    gpu = NvidiaGpuInfo("NVIDIA GeForce RTX 3060", 8, 6, "560.70", 12288)
    commands: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        commands.append(list(cmd))
        if "onnxruntime-gpu==1.26.0" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0)

    with (
        mock.patch("perenna.cli.detect_nvidia_gpu", return_value=gpu),
        mock.patch("perenna.cli.subprocess.run", side_effect=fake_run),
    ):
        res = runner.invoke(main, ["setup", "gpu", "--cache-dir", str(tmp_path)])

    assert res.exit_code != 0
    assert "restored CPU onnxruntime" in res.output
    assert any("onnxruntime" in cmd and "install" in cmd for cmd in commands)


def test_grouped_help_extract_overwrite_guard_and_qwen_helpers(tmp_path: Path) -> None:
    runner = CliRunner()

    help_res = runner.invoke(main, ["--help"])
    assert help_res.exit_code == 0, help_res.output
    assert "Narrate:" in help_res.output
    assert "Voice Studio:" in help_res.output
    assert "System & Agents:" in help_res.output

    txt = tmp_path / "draft.txt"
    txt.write_text("Paragraph one.\n\nParagraph two.\n", encoding="utf-8")
    e1 = runner.invoke(main, ["extract", str(txt)])
    assert e1.exit_code == 0, e1.output
    assert (tmp_path / "draft.voice.md").exists()

    e2 = runner.invoke(main, ["extract", str(txt)])
    assert e2.exit_code != 0 and "--force" in e2.output

    e3 = runner.invoke(main, ["extract", str(txt), "--force"])
    assert e3.exit_code == 0, e3.output

    # Qwen device_label recognizes GPU name strings cleanly and scales batch size safely.
    qb = QwenBackend(tmp_path / "cache")
    qb._active_device = "NVIDIA GeForce GTX 1060 (sm_61)"
    assert qb.device_label == "Qwen CUDA GPU"

    with mock.patch(
        "perenna.hardware.detect_nvidia_gpu",
        return_value=NvidiaGpuInfo("GTX 1060", 6, 1, "582.66", 6144),
    ):
        assert qb.recommended_batch_size() == 1
    with mock.patch(
        "perenna.hardware.detect_nvidia_gpu",
        return_value=NvidiaGpuInfo("RTX 4070", 8, 9, "560.70", 12288),
    ):
        assert qb.recommended_batch_size() == 3

    # concat_smooth crossfades abutting non-silent buffers cleanly.
    sr = 24000
    a = np.full(1000, 0.25, dtype=np.float32)
    b = np.full(1000, 0.25, dtype=np.float32)
    joined = concat_smooth([a, b], sample_rate=sr, crossfade_ms=5)
    assert joined.size == 2000 - int(round(sr * 5 / 1000.0))


def test_kokoro_model_and_voices_env_overrides(tmp_path: Path, monkeypatch) -> None:
    from perenna.backends.kokoro import KokoroBackend
    from perenna.hardware import run_doctor

    custom_m = tmp_path / "kokoro-v2.0.onnx"
    custom_v = tmp_path / "voices-v2.0.bin"
    custom_m.write_bytes(b"stub-model")
    custom_v.write_bytes(b"stub-voices")

    monkeypatch.setenv("PERENNA_KOKORO_MODEL", str(custom_m))
    monkeypatch.setenv("PERENNA_KOKORO_VOICES", str(custom_v))

    kb = KokoroBackend(tmp_path / "cache")
    assert kb.model_path == custom_m.resolve()
    assert kb.voices_path == custom_v.resolve()
    assert run_doctor(tmp_path / "cache").kokoro_weights_ready is True

