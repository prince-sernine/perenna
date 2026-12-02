"""Tests for CPU/GPU device selection, CUDA lib discovery, and --gpu/--cpu CLI flags."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest
from click.testing import CliRunner

from perenna.backends.kokoro import KokoroBackend
from perenna.cli import main
from perenna.config import RenderConfig, resolve_cuda_lib_dirs
from perenna.parser import _merge_frontmatter


class _FakeSession:
    def __init__(self, model_path: str, sess_options=None, providers=None) -> None:
        self._model_path = model_path
        self._providers = list(providers or ["CPUExecutionProvider"])

    def get_providers(self) -> list[str]:
        return list(self._providers)


class _FakeORT:
    def __init__(self, available: list[str], active_override: list[str] | None = None) -> None:
        self._available = available
        self._active_override = active_override
        self.requested_providers: list[list[str]] = []

    class SessionOptions:
        log_severity_level: int = 2

    def set_default_logger_severity(self, _level: int) -> None:
        pass

    def get_available_providers(self) -> list[str]:
        return list(self._available)

    def InferenceSession(self, model_path: str, sess_options=None, providers=None):
        self.requested_providers.append(list(providers or []))
        active = self._active_override if self._active_override is not None else list(providers or [])
        return _FakeSession(model_path, sess_options=sess_options, providers=active)


def test_kokoro_device_auto_uses_gpu_when_available_and_cpu_when_not(tmp_path: Path) -> None:
    fake_gpu = _FakeORT(["CUDAExecutionProvider", "CPUExecutionProvider"])
    with mock.patch.dict("sys.modules", {"onnxruntime": fake_gpu}):
        b_auto = KokoroBackend(tmp_path, device="auto")
        b_auto._create_ort_session(tmp_path / "m.onnx")
        assert b_auto.active_provider == "CUDAExecutionProvider"

        b_cpu = KokoroBackend(tmp_path, device="cpu")
        b_cpu._create_ort_session(tmp_path / "m.onnx")
        assert b_cpu.active_provider == "CPUExecutionProvider"
        assert fake_gpu.requested_providers[-1] == ["CPUExecutionProvider"]

    fake_cpu_only = _FakeORT(["CPUExecutionProvider"])
    with mock.patch.dict("sys.modules", {"onnxruntime": fake_cpu_only}):
        b_auto_cpu = KokoroBackend(tmp_path, device="auto")
        b_auto_cpu._create_ort_session(tmp_path / "m.onnx")
        assert b_auto_cpu.active_provider == "CPUExecutionProvider"


def test_kokoro_gpu_flag_fails_loudly_when_cuda_unavailable_or_falls_back(tmp_path: Path) -> None:
    fake_cpu_only = _FakeORT(["CPUExecutionProvider"])
    with mock.patch.dict("sys.modules", {"onnxruntime": fake_cpu_only}):
        b = KokoroBackend(tmp_path, device="gpu")
        with pytest.raises(RuntimeError, match="perenna setup gpu"):
            b._create_ort_session(tmp_path / "m.onnx")

    # Provider listed but DLL init failed and silently fell back to CPU.
    fake_fallback = _FakeORT(
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        active_override=["CPUExecutionProvider"],
    )
    with mock.patch.dict("sys.modules", {"onnxruntime": fake_fallback}):
        b2 = KokoroBackend(tmp_path, device="gpu")
        with pytest.raises(RuntimeError, match="failed to initialize"):
            b2._create_ort_session(tmp_path / "m.onnx")


def test_resolve_cuda_lib_dirs_and_frontmatter_device_preserved(tmp_path: Path, monkeypatch) -> None:
    fake_lib = tmp_path / "cuda_libs"
    fake_lib.mkdir()
    (fake_lib / "cudnn64_9.dll").write_bytes(b"stub")

    monkeypatch.setenv("PERENNA_CUDA_LIB_DIR", str(fake_lib))
    dirs = resolve_cuda_lib_dirs(None)
    assert fake_lib.resolve() in dirs

    cfg = RenderConfig(device="cpu")
    merged = _merge_frontmatter(cfg, {"mode": "qa"})
    assert merged.device == "cpu"


def test_cli_rejects_gpu_and_cpu_together(tmp_path: Path) -> None:
    sample = tmp_path / "doc.md"
    sample.write_text("# Hi\n\nBody.\n", encoding="utf-8")
    runner = CliRunner()
    res = runner.invoke(main, [str(sample), "--gpu", "--cpu"])
    assert res.exit_code != 0
    assert "Cannot combine --gpu and --cpu" in res.output
