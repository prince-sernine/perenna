"""TTS backend registry and pool."""

from __future__ import annotations

import importlib.util

from perenna.backends.base import SynthesisRequest, SynthesisResult, TTSBackend
from perenna.backends.kokoro import KokoroBackend
from perenna.backends.qwen import QwenBackend
from perenna.config import RenderConfig, resolve_cuda_lib_dirs


class BackendPool:
    """Lazily initializes and reuses TTS backends across segments and watch rebuilds."""

    def __init__(self, config: RenderConfig, *, on_status=None) -> None:
        self._config = config
        self._on_status = on_status
        self._backends: dict[str, TTSBackend] = {}

    def is_qwen_available(self) -> bool:
        """Return True if Qwen3-TTS is registered, configured via isolated venv, or importable."""
        if "qwen" in self._backends:
            return True
        if self._config.qwen_python is not None and self._config.qwen_python.exists():
            return True
        try:
            return importlib.util.find_spec("qwen_tts") is not None
        except Exception:
            return False

    def get(self, engine_name: str) -> TTSBackend:
        key = engine_name.lower().strip()
        if key in self._backends:
            return self._backends[key]

        if key == "kokoro":
            backend: TTSBackend = KokoroBackend(
                cache_dir=self._config.cache_dir,
                device=self._config.device,
                cuda_lib_dirs=resolve_cuda_lib_dirs(self._config.qwen_python),
                on_status=self._on_status,
            )
        elif key == "qwen":
            backend = QwenBackend(
                cache_dir=self._config.cache_dir,
                model_id=self._config.qwen_model_id,
                device=self._config.device,
                qwen_python=self._config.qwen_python,
                on_status=self._on_status,
            )
        else:
            raise ValueError(f"Unsupported TTS engine '{engine_name}'. Use 'kokoro' or 'qwen'.")

        self._backends[key] = backend
        return backend

    def register(self, engine_name: str, backend: TTSBackend) -> None:
        """Inject a custom or mock backend (useful in tests)."""
        self._backends[engine_name.lower().strip()] = backend

    def close(self) -> None:
        for backend in self._backends.values():
            try:
                backend.close()
            except Exception:
                pass
        self._backends.clear()

    def __enter__(self) -> BackendPool:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


__all__ = [
    "BackendPool",
    "KokoroBackend",
    "QwenBackend",
    "SynthesisRequest",
    "SynthesisResult",
    "TTSBackend",
]
