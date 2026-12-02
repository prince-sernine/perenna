"""Tests for strict NVIDIA GPU detection, compatibility validation, and setup guardrails."""

from __future__ import annotations

import subprocess
from unittest import mock

from click.testing import CliRunner

from perenna.cli import main
from perenna.hardware import (
    NvidiaGpuInfo,
    detect_nvidia_gpu,
    validate_gpu_for_kokoro,
    validate_gpu_for_qwen,
)


def _fake_smi(stdout: str, returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["nvidia-smi"],
        returncode=returncode,
        stdout=stdout,
        stderr="",
    )


def test_detect_nvidia_gpu_zero_false_positives_without_nvidia_smi() -> None:
    with mock.patch("perenna.hardware.shutil.which", return_value=None):
        assert detect_nvidia_gpu() is None

    with (
        mock.patch("perenna.hardware.shutil.which", return_value="nvidia-smi"),
        mock.patch("perenna.hardware.subprocess.run", return_value=_fake_smi("", returncode=1)),
    ):
        assert detect_nvidia_gpu() is None

    with (
        mock.patch("perenna.hardware.shutil.which", return_value="nvidia-smi"),
        mock.patch("perenna.hardware.subprocess.run", return_value=_fake_smi("not,valid,csv\n")),
    ):
        assert detect_nvidia_gpu() is None


def test_detect_nvidia_gpu_picks_best_card_and_architecture_profiles() -> None:
    smi_out = (
        "NVIDIA GeForce GT 1030, 6.1, 582.66, 2048\n"
        "NVIDIA GeForce GTX 1060, 6.1, 582.66, 6144\n"
    )
    with (
        mock.patch("perenna.hardware.shutil.which", return_value="nvidia-smi"),
        mock.patch("perenna.hardware.subprocess.run", return_value=_fake_smi(smi_out)),
    ):
        gpu = detect_nvidia_gpu()

    assert gpu is not None
    assert gpu.name == "NVIDIA GeForce GTX 1060"
    assert gpu.arch_family == "Pascal"
    assert gpu.sm_label == "sm_61"
    assert gpu.recommended_ort_spec == "onnxruntime-gpu==1.26.0"
    assert gpu.recommended_torch_index.endswith("/cu124")
    assert gpu.qwen_dtype == "float32"
    assert gpu.qwen_min_vram_mib == 5500

    ampere = NvidiaGpuInfo("NVIDIA GeForce RTX 3060", 8, 6, "560.70", 12288)
    assert ampere.arch_family == "Ampere"
    assert ampere.recommended_ort_spec == "onnxruntime-gpu==1.26.0"
    assert ampere.qwen_dtype == "bfloat16"
    assert ampere.qwen_min_vram_mib == 3500

    blackwell = NvidiaGpuInfo("NVIDIA GeForce RTX 5090", 12, 0, "572.16", 32768)
    assert blackwell.arch_family == "Blackwell+"
    assert blackwell.recommended_ort_spec == "onnxruntime-gpu"
    assert blackwell.recommended_torch_index.endswith("/cu128")
    assert blackwell.recommended_torch_packages == ("torch", "torchaudio")


def test_gpu_validation_guardrails_for_kokoro_and_qwen() -> None:
    ok_k, msg_k = validate_gpu_for_kokoro(None)
    assert not ok_k and "CPU Kokoro" in msg_k

    ok_q, msg_q = validate_gpu_for_qwen(None, allow_cpu=False)
    assert not ok_q and "--allow-cpu" in msg_q

    ok_q_cpu, _ = validate_gpu_for_qwen(None, allow_cpu=True)
    assert ok_q_cpu

    maxwell = NvidiaGpuInfo("GeForce GTX 970", 5, 2, "560.00", 4096)
    assert not validate_gpu_for_kokoro(maxwell)[0]
    assert not validate_gpu_for_qwen(maxwell)[0]

    old_driver = NvidiaGpuInfo("GeForce RTX 3060", 8, 6, "512.15", 12288)
    assert not validate_gpu_for_kokoro(old_driver)[0]
    assert not validate_gpu_for_qwen(old_driver)[0]

    low_vram_pascal = NvidiaGpuInfo("GeForce GTX 1050 Ti", 6, 1, "560.00", 4096)
    assert validate_gpu_for_kokoro(low_vram_pascal)[0]
    assert not validate_gpu_for_qwen(low_vram_pascal)[0]

    ampere_4g = NvidiaGpuInfo("GeForce RTX 3050 Laptop", 8, 6, "560.00", 4096)
    assert validate_gpu_for_qwen(ampere_4g)[0]


def test_cli_setup_gpu_and_qwen_refuse_safely_without_nvidia_gpu(tmp_path) -> None:
    runner = CliRunner()
    with (
        mock.patch("perenna.cli.detect_nvidia_gpu", return_value=None),
        mock.patch("perenna.cli.subprocess.run") as mock_sub,
    ):
        res_gpu = runner.invoke(main, ["setup", "gpu", "--cache-dir", str(tmp_path)])
        assert res_gpu.exit_code != 0
        assert "No NVIDIA GPU" in res_gpu.output
        assert mock_sub.call_count == 0

        res_qwen = runner.invoke(main, ["setup", "qwen", "--cache-dir", str(tmp_path)])
        assert res_qwen.exit_code != 0
        assert "--allow-cpu" in res_qwen.output
        assert mock_sub.call_count == 0
