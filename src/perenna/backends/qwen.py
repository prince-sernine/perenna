"""Qwen3-TTS 0.6B CustomVoice backend (persistent isolated worker or in-process)."""

from __future__ import annotations

import atexit
import collections
import json
import os
import re
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from perenna.backends.base import SynthesisRequest, SynthesisResult
from perenna.config import (
    DEFAULT_QWEN_MODEL,
    QWEN_BUILTIN_SPEAKERS,
    configure_ml_env,
    infer_voice_gender,
    resolve_mood,
)

_INLINE_IPA_RE = re.compile(r"\[([^\[\]\n]+?)\]\(\s*/[^/\n]+/\s*\)")


def _strip_inline_ipa(text: str) -> str:
    return _INLINE_IPA_RE.sub(r"\1", text)


class QwenBackend:
    """Expressive local Qwen3-TTS CustomVoice backend with natural-language tone control."""

    name = "qwen"

    def __init__(
        self,
        cache_dir: Path,
        *,
        model_id: str = DEFAULT_QWEN_MODEL,
        device: str = "auto",
        qwen_python: Path | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self._cache_dir = cache_dir
        self.model_id = model_id
        self._device = device.lower().strip()
        self._qwen_python = qwen_python
        self._on_status = on_status

        self._proc: subprocess.Popen[str] | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=60)
        self._stderr_thread: threading.Thread | None = None
        self._inproc_model = None
        self._active_device: str = ""
        self._active_dtype: str = ""
        self._speakers: list[str] = list(QWEN_BUILTIN_SPEAKERS)
        self._req_counter = 0
        self._tmp_dir = cache_dir / "tmp"
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        atexit.register(self.close)

    @property
    def device_label(self) -> str:
        low = self._active_device.lower()
        if not low:
            return "Qwen3-TTS"
        if low == "cpu":
            return "Qwen CPU"
        if any(tok in low for tok in ("cuda", "sm_", "geforce", "rtx", "gtx", "tesla", "quadro", "a100", "h100", "l40")):
            return "Qwen CUDA GPU"
        return f"Qwen ({self._active_device})"

    def recommended_batch_size(self) -> int:
        """Use native GPU micro-batching on Ampere+ (>=8 GB bfloat16); stay 1 on Pascal/CPU."""
        from perenna.hardware import detect_nvidia_gpu

        if self._device == "cpu":
            return 1
        gpu = detect_nvidia_gpu()
        if gpu is None or gpu.compute_cap < (8, 0):
            return 1
        if gpu.vram_mib >= 10000:
            return 3
        if gpu.vram_mib >= 7500:
            return 2
        return 1

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self._inproc_model is not None:
            return

        # Prefer isolated Qwen environment if configured so main CLI venv stays lean.
        if self._qwen_python and self._qwen_python.exists():
            self._start_worker(self._qwen_python)
            return

        # Fall back to in-process if `qwen_tts` is installed in the current environment.
        try:
            configure_ml_env(self._cache_dir)
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3-TTS is not installed yet. Run `perenna setup qwen` or set PERENNA_QWEN_PYTHON."
            ) from exc

        self._emit(f"Loading {self.model_id} in-process...")
        if self._device == "gpu" and not torch.cuda.is_available():
            raise RuntimeError("Qwen3-TTS GPU requested (--gpu), but CUDA is unavailable.")
        if self._device != "cpu" and torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            dtype = torch.bfloat16 if major >= 8 else torch.float32
            device_map = "cuda:0"
        else:
            dtype = torch.float32
            device_map = "cpu"

        try:
            self._inproc_model = Qwen3TTSModel.from_pretrained(
                self.model_id,
                device_map=device_map,
                dtype=dtype,
                attn_implementation="sdpa",
            )
        except TypeError:
            self._inproc_model = Qwen3TTSModel.from_pretrained(
                self.model_id,
                device_map=device_map,
                torch_dtype=dtype,
                attn_implementation="sdpa",
            )
        try:
            self._speakers = list(self._inproc_model.get_supported_speakers())
        except Exception:
            pass
        self._active_device = (
            torch.cuda.get_device_name(0) if device_map.startswith("cuda") else "cpu"
        )
        self._active_dtype = str(dtype).replace("torch.", "")

    def _start_worker(self, python_exe: Path) -> None:
        worker_script = Path(__file__).resolve().with_name("qwen_worker.py")
        self._emit(f"Starting Qwen3-TTS worker ({self.model_id})...")
        env = os.environ.copy()
        env["HF_HOME"] = str(self._cache_dir / "hf")
        env["HUGGINGFACE_HUB_CACHE"] = str(self._cache_dir / "hf" / "hub")
        env["TORCH_HOME"] = str(self._cache_dir / "torch")
        env["PYTHONUTF8"] = "1"

        self._proc = subprocess.Popen(
            [
                str(python_exe),
                str(worker_script),
                "--model",
                self.model_id,
                "--cache-dir",
                str(self._cache_dir),
                "--device",
                self._device,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )

        self._stderr_tail.clear()
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(self._proc.stderr,),
            daemon=True,
        )
        self._stderr_thread.start()

        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1.5)
            err = "\n".join(self._stderr_tail)
            self.close()
            raise RuntimeError(f"Qwen3-TTS worker exited before becoming ready.\n{err.strip()}")

        msg = json.loads(ready_line)
        if msg.get("event") != "ready":
            detail = msg.get("error") or ready_line
            tb = msg.get("traceback") or ""
            self.close()
            raise RuntimeError(f"Qwen3-TTS worker startup failed: {detail}\n{tb}".strip())

        self._speakers = list(msg.get("speakers") or QWEN_BUILTIN_SPEAKERS)
        self._active_device = str(msg.get("device") or "")
        self._active_dtype = str(msg.get("dtype") or "")
        self._emit(f"Qwen3-TTS ready on {msg.get('device')} ({msg.get('dtype')})")

    def synthesize_batch(self, requests: list[SynthesisRequest]) -> list[SynthesisResult]:
        """Synthesize multiple Qwen requests in one GPU micro-batch (1x VRAM, OOM-safe fallback)."""
        if len(requests) <= 1 or self._inproc_model is not None:
            return [self.synthesize(r) for r in requests]
        self._ensure_started()
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            return [self.synthesize(r) for r in requests]

        self._req_counter += 1
        tmp_paths: list[Path] = []
        items: list[dict[str, str]] = []
        try:
            for req in requests:
                fd, wav_name = tempfile.mkstemp(prefix="qwen_b_", suffix=".wav", dir=self._tmp_dir)
                os.close(fd)
                out_wav = Path(wav_name)
                tmp_paths.append(out_wav)
                items.append(
                    {
                        "text": _strip_inline_ipa(req.text),
                        "speaker": self._normalize_speaker(req.voice),
                        "language": req.language or "English",
                        "instruct": build_qwen_instruct(
                            req.tone,
                            req.speed,
                            req.stress_terms,
                            mood=req.mood,
                            pitch=req.pitch,
                        ),
                        "out_wav": str(out_wav),
                    }
                )
            payload = {"id": self._req_counter, "cmd": "batch", "items": items}
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()

            resp_line = self._proc.stdout.readline()
            if not resp_line:
                if self._stderr_thread is not None:
                    self._stderr_thread.join(timeout=1.5)
                err = "\n".join(self._stderr_tail)
                raise RuntimeError(f"Qwen3-TTS worker terminated unexpectedly.\n{err.strip()}")
            resp = json.loads(resp_line)
            if not resp.get("ok"):
                raise RuntimeError(f"Qwen3-TTS batch synthesis failed: {resp.get('error')}")

            results: list[SynthesisResult] = []
            for out_wav in tmp_paths:
                with wave.open(str(out_wav), "rb") as wf:
                    sr = wf.getframerate()
                    frames = wf.readframes(wf.getnframes())
                pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32767.0
                results.append(SynthesisResult(audio=pcm, sample_rate=int(sr)))
            return results
        finally:
            for p in tmp_paths:
                p.unlink(missing_ok=True)

    def list_voices(self) -> list[str]:
        return list(self._speakers)

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self._ensure_started()
        speaker = self._normalize_speaker(request.voice)
        instruct = build_qwen_instruct(
            request.tone,
            request.speed,
            request.stress_terms,
            mood=request.mood,
            pitch=request.pitch,
        )

        clean_text = _strip_inline_ipa(request.text)
        if self._inproc_model is not None:
            import torch

            gen_kwargs = {
                "text": clean_text,
                "language": request.language or "English",
                "speaker": speaker,
            }
            if instruct:
                gen_kwargs["instruct"] = instruct
            with torch.inference_mode():
                wavs, sr = self._inproc_model.generate_custom_voice(**gen_kwargs)
            audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
            return SynthesisResult(audio=np.asarray(audio, dtype=np.float32), sample_rate=int(sr))

        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._req_counter += 1
        fd, wav_name = tempfile.mkstemp(prefix="qwen_", suffix=".wav", dir=self._tmp_dir)
        os.close(fd)
        out_wav = Path(wav_name)

        try:
            payload = {
                "id": self._req_counter,
                "text": clean_text,
                "speaker": speaker,
                "language": request.language or "English",
                "instruct": instruct,
                "out_wav": str(out_wav),
            }
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()

            resp_line = self._proc.stdout.readline()
            if not resp_line:
                if self._stderr_thread is not None:
                    self._stderr_thread.join(timeout=1.5)
                err = "\n".join(self._stderr_tail)
                raise RuntimeError(f"Qwen3-TTS worker terminated unexpectedly.\n{err.strip()}")
            resp = json.loads(resp_line)
            if not resp.get("ok"):
                raise RuntimeError(f"Qwen3-TTS synthesis failed: {resp.get('error')}")

            with wave.open(str(out_wav), "rb") as wf:
                sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32767.0
            return SynthesisResult(audio=pcm, sample_rate=int(sr))
        finally:
            out_wav.unlink(missing_ok=True)

    def _normalize_speaker(self, voice: str) -> str:
        cand = voice.strip()
        for spk in self._speakers:
            if spk.lower() == cand.lower():
                return spk
        fallback = "Serena" if infer_voice_gender(cand) == "female" else "Ryan"
        for spk in self._speakers:
            if spk.lower() == fallback.lower():
                return spk
        return self._speakers[0] if self._speakers else fallback

    def close(self) -> None:
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=4)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
        self._inproc_model = None

    def _drain_stderr(self, stream) -> None:
        if stream is None:
            return
        try:
            for line in stream:
                text = line.rstrip()
                if text:
                    self._stderr_tail.append(text)
        except Exception:
            pass

    def _emit(self, message: str) -> None:
        if self._on_status:
            self._on_status(message)


def build_qwen_instruct(
    tone: str,
    speed: float,
    stress_terms: tuple[str, ...],
    *,
    mood: str = "",
    pitch: float = 0.0,
) -> str:
    """Compose a concise natural-language style instruction for Qwen3-TTS CustomVoice."""
    parts: list[str] = []
    mood_profile = resolve_mood(mood)
    if mood_profile is not None and mood_profile.qwen_instruct:
        parts.append(mood_profile.qwen_instruct.rstrip("."))
    elif mood.strip() and mood.strip().lower() != "neutral":
        parts.append(f"Speak in a {mood.strip()} tone")
    if tone.strip():
        parts.append(tone.strip().rstrip("."))
    if pitch <= -0.5:
        parts.append("Speak in a noticeably lower, deeper vocal register")
    elif pitch >= 0.5:
        parts.append("Speak in a slightly higher, lighter vocal register")
    eff_speed = float(speed)
    if mood_profile is not None and mood_profile.name != "neutral":
        eff_speed *= mood_profile.kokoro_speed_mult
    if eff_speed <= 0.95:
        parts.append("Speak slightly slower with deliberate phrasing")
    elif eff_speed >= 1.06:
        parts.append("Speak at a slightly brisk, lively pace")
    if stress_terms:
        joined = ", ".join(f'"{t}"' for t in stress_terms)
        parts.append(f"Emphasize these key phrases clearly: {joined}")
    return ". ".join(parts) + ("." if parts else "")
