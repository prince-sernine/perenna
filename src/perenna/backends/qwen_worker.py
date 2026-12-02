"""Standalone JSON-lines worker for Qwen3-TTS 0.6B CustomVoice (runs in `.venv-qwen`).

This script intentionally has zero imports from `perenna` so an isolated Python
environment with pinned CUDA PyTorch + `qwen-tts` can execute it directly by path.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import traceback
import wave
from pathlib import Path


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _write_wav(path: Path, audio, sample_rate: int) -> None:
    import numpy as np

    arr = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm_i16 = (arr * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_i16.tobytes())
    os.replace(tmp, path)


def _load_model(model_id: str, cache_dir: Path, device: str = "auto"):
    # Direct HuggingFace and PyTorch caches before importing ML libraries.
    hf_dir = cache_dir / "hf"
    torch_dir = cache_dir / "torch"
    hf_dir.mkdir(parents=True, exist_ok=True)
    torch_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_dir / "hub")
    os.environ["TORCH_HOME"] = str(torch_dir)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    import torch
    from qwen_tts import Qwen3TTSModel

    want = device.lower().strip()
    if want == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("Qwen3-TTS GPU requested (--gpu), but CUDA is unavailable in this PyTorch environment.")

    if want != "cpu" and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        gpu_name = torch.cuda.get_device_name(0)
        # Pre-Ampere GPUs (Pascal sm_61 / Turing sm_75) lack native bfloat16, and
        # Qwen3's bfloat16-trained logits overflow float16 into NaN during sampling.
        dtype = torch.bfloat16 if major >= 8 else torch.float32
        if major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        device_map = "cuda:0"
        device_label = f"{gpu_name} (sm_{major}{minor})"
    else:
        dtype = torch.float32
        device_map = "cpu"
        device_label = "cpu"

    load_kwargs = {
        "device_map": device_map,
        "dtype": dtype,
        "attn_implementation": "sdpa",
    }
    try:
        model = Qwen3TTSModel.from_pretrained(model_id, **load_kwargs)
    except TypeError:
        # Older transformers/qwen-tts versions expect `torch_dtype` instead of `dtype`.
        load_kwargs.pop("dtype", None)
        load_kwargs["torch_dtype"] = dtype
        model = Qwen3TTSModel.from_pretrained(model_id, **load_kwargs)

    speakers = []
    try:
        speakers = list(model.get_supported_speakers())
    except Exception:
        speakers = ["Ryan", "Aiden", "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ono_Anna", "Sohee"]

    return model, device_label, str(dtype).replace("torch.", ""), speakers


def main() -> int:
    parser = argparse.ArgumentParser(description="Perenna Qwen3-TTS persistent worker")
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    # Keep stdout strictly JSON-lines; send model load chatter to stderr.
    try:
        with contextlib.redirect_stdout(sys.stderr):
            model, device_label, dtype_label, speakers = _load_model(
                args.model, Path(args.cache_dir), device=args.device
            )
    except Exception as exc:
        _emit({"event": "error", "error": f"Failed to load Qwen3-TTS: {exc}", "traceback": traceback.format_exc()})
        return 1

    _emit(
        {
            "event": "ready",
            "device": device_label,
            "dtype": dtype_label,
            "speakers": speakers,
        }
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            if req.get("cmd") == "shutdown":
                _emit({"id": req_id, "ok": True})
                return 0
            if req.get("cmd") == "voices":
                _emit({"id": req_id, "ok": True, "speakers": speakers})
                continue
            if req.get("cmd") == "batch":
                import torch

                items = list(req.get("items") or [])
                if not items:
                    _emit({"id": req_id, "ok": True, "sample_rates": []})
                    continue
                texts = [str(it["text"]) for it in items]
                spks = [str(it["speaker"]) for it in items]
                langs = [str(it.get("language") or "English") for it in items]
                insts = [str(it.get("instruct") or "").strip() for it in items]
                out_wavs = [Path(it["out_wav"]) for it in items]
                sample_rates: list[int] = []
                try:
                    with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
                        gen_kwargs = {
                            "text": texts,
                            "language": langs,
                            "speaker": spks,
                        }
                        if any(insts):
                            gen_kwargs["instruct"] = insts
                        wavs, sr = model.generate_custom_voice(**gen_kwargs)
                    for wav, out_p in zip(wavs, out_wavs):
                        _write_wav(out_p, wav, int(sr))
                        sample_rates.append(int(sr))
                except RuntimeError as oom_exc:
                    if "out of memory" not in str(oom_exc).lower():
                        raise
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    sample_rates.clear()
                    for t_i, s_i, l_i, ins_i, out_p in zip(texts, spks, langs, insts, out_wavs):
                        with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
                            kw = {"text": t_i, "language": l_i, "speaker": s_i}
                            if ins_i:
                                kw["instruct"] = ins_i
                            wavs_1, sr_1 = model.generate_custom_voice(**kw)
                        aud_1 = wavs_1[0] if isinstance(wavs_1, (list, tuple)) else wavs_1
                        _write_wav(out_p, aud_1, int(sr_1))
                        sample_rates.append(int(sr_1))
                _emit({"id": req_id, "ok": True, "sample_rates": sample_rates})
                continue

            import torch

            text = str(req["text"])
            speaker = str(req["speaker"])
            language = str(req.get("language") or "English")
            instruct = str(req.get("instruct") or "")
            out_wav = Path(req["out_wav"])

            with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
                gen_kwargs = {
                    "text": text,
                    "language": language,
                    "speaker": speaker,
                }
                if instruct.strip():
                    gen_kwargs["instruct"] = instruct.strip()
                wavs, sr = model.generate_custom_voice(**gen_kwargs)

            audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
            _write_wav(out_wav, audio, int(sr))
            _emit({"id": req_id, "ok": True, "sample_rate": int(sr)})
        except Exception as exc:
            _emit(
                {
                    "id": req_id,
                    "ok": False,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
