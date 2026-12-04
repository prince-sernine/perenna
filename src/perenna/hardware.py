"""Hardware, NVIDIA CUDA capability detection, and environment diagnostics (`perenna doctor`)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from perenna.audio import resolve_ffmpeg
from perenna.config import resolve_cuda_lib_dirs, resolve_qwen_python


@dataclass(frozen=True, slots=True)
class NvidiaGpuInfo:
    """Verified NVIDIA GPU details reported directly by `nvidia-smi`."""

    name: str
    compute_major: int
    compute_minor: int
    driver_version: str
    vram_mib: int
    free_vram_mib: int = 0

    @property
    def compute_cap(self) -> tuple[int, int]:
        return (self.compute_major, self.compute_minor)

    @property
    def sm_label(self) -> str:
        return f"sm_{self.compute_major}{self.compute_minor}"

    @property
    def driver_major(self) -> int:
        try:
            return int(self.driver_version.split(".", 1)[0])
        except ValueError:
            return 0

    @property
    def arch_family(self) -> str:
        if self.compute_cap < (6, 0):
            return "legacy (pre-Pascal)"
        if self.compute_cap < (7, 5):
            return "Pascal"
        if self.compute_cap < (8, 0):
            return "Turing"
        if self.compute_cap < (8, 9):
            return "Ampere"
        if self.compute_cap < (10, 0):
            return "Ada Lovelace"
        return "Blackwell+"

    @property
    def recommended_ort_spec(self) -> str:
        # ORT 1.27+ moved to CUDA 13 and dropped Pascal/Maxwell/Volta; 1.26.0 covers sm_60..sm_90 cleanly.
        if self.compute_cap >= (10, 0):
            return "onnxruntime-gpu"
        return "onnxruntime-gpu==1.26.0"

    @property
    def recommended_cuda_wheels(self) -> tuple[str, ...]:
        if self.compute_cap >= (10, 0):
            return (
                "nvidia-cuda-runtime-cu13",
                "nvidia-cublas-cu13",
                "nvidia-cudnn-cu13",
                "nvidia-cufft-cu13",
            )
        return (
            "nvidia-cuda-runtime-cu12",
            "nvidia-cublas-cu12",
            "nvidia-cudnn-cu12",
            "nvidia-cufft-cu12",
        )

    @property
    def recommended_torch_index(self) -> str:
        if self.compute_cap >= (10, 0):
            return "https://download.pytorch.org/whl/cu128"
        return "https://download.pytorch.org/whl/cu124"

    @property
    def recommended_torch_packages(self) -> tuple[str, str]:
        if self.compute_cap >= (10, 0):
            return ("torch", "torchaudio")
        return ("torch==2.6.0", "torchaudio==2.6.0")

    @property
    def qwen_dtype(self) -> str:
        return "bfloat16" if self.compute_cap >= (8, 0) else "float32"

    @property
    def qwen_min_vram_mib(self) -> int:
        # 0.6B in float32 peaks ~5.1 GB on Pascal/Turing; in bfloat16 on Ampere+ peaks ~2.5 GB.
        return 3500 if self.compute_cap >= (8, 0) else 5500


@dataclass(slots=True)
class DoctorReport:
    """Snapshot of local hardware and Perenna runtime readiness."""

    os_label: str
    python_version: str
    physical_cores: int
    logical_cores: int
    gpu: NvidiaGpuInfo | None
    ort_providers: list[str]
    cuda_lib_dirs: list[Path]
    kokoro_weights_ready: bool
    qwen_python: Path | None
    ffmpeg_path: str
    cache_dir: Path
    cache_free_gb: float
    warnings: list[str]


def physical_cpu_cores() -> int:
    """Return physical CPU core count accurately across Windows, macOS (Apple Silicon/Intel), and Linux."""
    try:
        import psutil

        cores = psutil.cpu_count(logical=False)
        if cores and cores >= 1:
            return int(cores)
    except Exception:
        pass

    sys_name = platform.system()
    if sys_name == "Darwin":
        # Apple Silicon has no hyperthreading; `sysctl -n hw.physicalcpu` gives exact physical cores.
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                val = int(proc.stdout.strip())
                if val >= 1:
                    return val
        except Exception:
            pass

    if sys_name == "Linux":
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            pairs: set[tuple[str, str]] = set()
            phys_id: str | None = None
            core_id: str | None = None
            proc_count = 0
            for raw_line in cpuinfo.splitlines():
                line = raw_line.strip()
                if not line:
                    if phys_id is not None and core_id is not None:
                        pairs.add((phys_id, core_id))
                    phys_id, core_id = None, None
                    continue
                if ":" not in line:
                    continue
                key, val = [x.strip() for x in line.split(":", 1)]
                if key == "processor":
                    proc_count += 1
                elif key == "physical id":
                    phys_id = val
                elif key == "core id":
                    core_id = val
            if phys_id is not None and core_id is not None:
                pairs.add((phys_id, core_id))
            if pairs:
                return len(pairs)
            if proc_count >= 1:
                return proc_count
        except Exception:
            pass

    logical = os.cpu_count() or 2
    return max(1, logical // 2) if logical >= 4 else max(1, logical)


def detect_nvidia_gpu() -> NvidiaGpuInfo | None:
    """Detect a real CUDA-capable NVIDIA GPU via `nvidia-smi` with zero false positives.

    Returns None cleanly on macOS, AMD/Intel-only hosts, or systems without working NVIDIA drivers.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,compute_cap,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    best: NvidiaGpuInfo | None = None
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        name, cap_str, driver_str, vram_str = parts[0], parts[1], parts[2], parts[3]
        if not name or "." not in cap_str:
            continue
        try:
            major_s, minor_s = cap_str.split(".", 1)
            major, minor = int(major_s), int(minor_s)
            vram_mib = int(float(vram_str))
        except ValueError:
            continue
        if vram_mib < 512 or major <= 0:
            continue
        free_vram_mib = 0
        if len(parts) >= 5:
            try:
                free_vram_mib = max(0, int(float(parts[4])))
            except ValueError:
                free_vram_mib = 0
        info = NvidiaGpuInfo(
            name=name,
            compute_major=major,
            compute_minor=minor,
            driver_version=driver_str,
            vram_mib=vram_mib,
            free_vram_mib=free_vram_mib,
        )
        if best is None or info.vram_mib > best.vram_mib:
            best = info
    return best


def validate_gpu_for_kokoro(gpu: NvidiaGpuInfo | None) -> tuple[bool, str]:
    """Check whether `gpu` can safely run Kokoro on CUDA via `onnxruntime-gpu`."""
    if gpu is None:
        return (
            False,
            "No NVIDIA GPU with a working driver detected via `nvidia-smi`. "
            "Perenna stays on fast CPU Kokoro by default on non-NVIDIA / macOS / laptop systems.",
        )
    if gpu.compute_cap < (6, 0):
        return (
            False,
            f"Detected {gpu.name} ({gpu.sm_label}), which is pre-Pascal and unsupported by modern CUDA 12 ONNX Runtime. "
            "Stay on CPU Kokoro.",
        )
    if gpu.driver_major > 0 and gpu.driver_major < 525:
        return (
            False,
            f"NVIDIA driver {gpu.driver_version} is too old for CUDA 12 (need >= 525). "
            "Update your NVIDIA driver before running `perenna setup gpu`.",
        )
    if gpu.vram_mib < 1500:
        return (
            False,
            f"Detected {gpu.name} with only {gpu.vram_mib} MiB VRAM (need >= 2 GB for Kokoro CUDA).",
        )
    return True, f"Verified {gpu.name} ({gpu.arch_family} {gpu.sm_label}, {gpu.vram_mib} MiB VRAM, driver {gpu.driver_version})."


def validate_gpu_for_qwen(gpu: NvidiaGpuInfo | None, *, allow_cpu: bool = False) -> tuple[bool, str]:
    """Check whether this machine can run Qwen3-TTS 0.6B CustomVoice practically."""
    if gpu is None:
        if allow_cpu:
            return True, "No NVIDIA GPU detected; proceeding with CPU-only Qwen3-TTS (--allow-cpu). Expect slow synthesis."
        return (
            False,
            "No NVIDIA GPU detected via `nvidia-smi`. Qwen3-TTS 0.6B is an autoregressive Speech-LLM that crawls on CPU. "
            "Stick with Kokoro-82M (fast on any CPU) or pass `--allow-cpu` if you still want CPU Qwen3-TTS.",
        )
    if gpu.compute_cap < (6, 0):
        return (
            False,
            f"Detected {gpu.name} ({gpu.sm_label}), which is pre-Pascal and unsupported by PyTorch CUDA 12.",
        )
    if gpu.driver_major > 0 and gpu.driver_major < 525:
        return (
            False,
            f"NVIDIA driver {gpu.driver_version} is too old for CUDA 12 PyTorch (need >= 525).",
        )
    if gpu.vram_mib < gpu.qwen_min_vram_mib:
        return (
            False,
            f"Detected {gpu.name} ({gpu.arch_family}, {gpu.vram_mib} MiB VRAM), below the ~{gpu.qwen_min_vram_mib} MiB "
            f"needed for Qwen3-TTS 0.6B in {gpu.qwen_dtype}. Pass `--allow-cpu` to force CPU or stay on Kokoro.",
        )
    return (
        True,
        f"Verified {gpu.name} ({gpu.arch_family} {gpu.sm_label}, {gpu.vram_mib} MiB VRAM) -> Qwen3-TTS {gpu.qwen_dtype}.",
    )


def has_complete_cuda_runtime(cuda_dirs: list[Path]) -> bool:
    """Return True only when discovered CUDA directories contain BOTH CUDA runtime/BLAS and cuDNN."""
    has_core = any(
        any(d.glob("*cudart*")) or any(d.glob("*cublas*"))
        for d in cuda_dirs
        if d.exists()
    )
    has_cudnn = any(any(d.glob("*cudnn*")) for d in cuda_dirs if d.exists())
    return has_core and has_cudnn


def register_cuda_dll_dirs(cuda_dirs: list[Path]) -> list:
    """Register CUDA/cuDNN library directories BEFORE importing onnxruntime to avoid CUDA init poisoning."""
    handles: list = []
    if not cuda_dirs:
        return handles
    if os.name == "nt":
        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        for directory in cuda_dirs:
            dir_str = str(directory)
            if dir_str not in path_entries:
                path_entries.insert(0, dir_str)
            if hasattr(os, "add_dll_directory"):
                try:
                    handles.append(os.add_dll_directory(dir_str))
                except OSError:
                    pass
        os.environ["PATH"] = os.pathsep.join(path_entries)
        return handles

    import ctypes

    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    load_order = ("libcudart.so*", "libcublasLt.so*", "libcublas.so*", "libcufft.so*", "libcudnn*.so*")
    for pattern in load_order:
        for directory in cuda_dirs:
            for lib_path in sorted(directory.glob(pattern)):
                if not lib_path.is_file():
                    continue
                try:
                    handles.append(ctypes.CDLL(str(lib_path), mode=rtld_global))
                except OSError:
                    pass
    return handles


def run_doctor(cache_dir: Path) -> DoctorReport:
    """Gather a complete diagnostic report for `perenna doctor`."""
    gpu = detect_nvidia_gpu()
    qwen_py = resolve_qwen_python()
    cuda_dirs = resolve_cuda_lib_dirs(qwen_py)
    # Register CUDA DLL dirs BEFORE importing onnxruntime so ORT CUDA init is never poisoned.
    _dll_handles = register_cuda_dll_dirs(cuda_dirs)
    ort_providers: list[str] = []
    try:
        import onnxruntime as ort

        ort_providers = list(ort.get_available_providers())
    except Exception:
        pass

    model_override = os.environ.get("PERENNA_KOKORO_MODEL", "").strip()
    voices_override = os.environ.get("PERENNA_KOKORO_VOICES", "").strip()
    model_path = Path(model_override).expanduser().resolve() if model_override else (cache_dir / "kokoro" / "kokoro-v1.0.onnx")
    voices_path = Path(voices_override).expanduser().resolve() if voices_override else (cache_dir / "kokoro" / "voices-v1.0.bin")
    kokoro_ready = model_path.exists() and voices_path.exists()
    ffmpeg_exe = resolve_ffmpeg()
    cache_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(cache_dir).free / (1024**3)

    warnings: list[str] = []
    if not kokoro_ready:
        warnings.append("Kokoro weights not downloaded yet (run `perenna setup kokoro` or render any file).")
    if gpu is not None and "CUDAExecutionProvider" not in ort_providers and gpu.compute_cap >= (6, 0):
        warnings.append(
            f"NVIDIA {gpu.name} detected, but Kokoro is running CPU-only. Run `perenna setup gpu` for ~4x faster renders."
        )
    if "CUDAExecutionProvider" in ort_providers and not cuda_dirs:
        warnings.append(
            "onnxruntime-gpu is installed, but no local CUDA 12 / cuDNN 9 library directory was auto-discovered "
            "(will rely on system PATH)."
        )
    elif "CUDAExecutionProvider" in ort_providers and not has_complete_cuda_runtime(cuda_dirs):
        warnings.append(
            "Found CUDA libraries, but cuDNN 9 appears missing in discovered paths. "
            "Run `perenna setup gpu` to install complete CUDA + cuDNN runtime wheels."
        )
    if free_gb < 2.0:
        warnings.append(f"Low free disk space at cache drive ({free_gb:.2f} GB free). Point PERENNA_CACHE_DIR to a larger drive.")
    _ = _dll_handles

    return DoctorReport(
        os_label=f"{platform.system()} {platform.release()} ({platform.machine()})",
        python_version=platform.python_version(),
        physical_cores=physical_cpu_cores(),
        logical_cores=os.cpu_count() or 1,
        gpu=gpu,
        ort_providers=ort_providers,
        cuda_lib_dirs=cuda_dirs,
        kokoro_weights_ready=kokoro_ready,
        qwen_python=qwen_py,
        ffmpeg_path=ffmpeg_exe,
        cache_dir=cache_dir,
        cache_free_gb=free_gb,
        warnings=warnings,
    )
