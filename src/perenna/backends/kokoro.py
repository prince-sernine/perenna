"""Kokoro-82M ONNX local TTS backend with auto-download, voice blending, and stress pacing."""

from __future__ import annotations

from collections import OrderedDict
import os
import queue
import re
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np

from perenna.audio import apply_edge_fade, concat_smooth, make_silence, trim_silence
from perenna.backends.base import SynthesisRequest, SynthesisResult
from perenna.config import (
    infer_voice_gender,
    resolve_cuda_lib_dirs,
    resolve_mood,
    resolve_qwen_python,
)
from perenna.hardware import detect_nvidia_gpu, physical_cpu_cores, register_cuda_dll_dirs

KOKORO_STYLE_LEN = 510
KOKORO_STYLE_DIM = 256
KOKORO_TIMBRE_DIM = 128  # StyleTTS2 split: [:128] timbre/decoder, [128:] prosody/predictor

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)

_SLOW_TONE_WORDS = ("slow", "slower", "calm", "deliberate", "measured", "serious", "gravitas", "deadpan")
_FAST_TONE_WORDS = ("fast", "faster", "brisk", "urgent", "energetic", "excited", "quick")
_INLINE_IPA_RE = re.compile(r"\[([^\[\]\n]+?)\]\(\s*/([^/\n]+)/\s*\)")
_DASH_BEAT_RE = re.compile(r"(?:\s+--\s+|--|\s+-\s+)")
_IPA_VOWELS = frozenset("aɐɑɒæeɛɜəiɪoɔøœuʊʌy")

# Empirically measured baseline F0 (Hz) for Kokoro-82M v1.0 English voices.
# Used to fit the per-row 1-D log(F0) pitch-register axis in `[128:]` via Ridge regression (R^2=0.978)
# so `@` grafts and moods lock OG voice register within ~1 Hz while transferring all 127 cadence dims.
_KOKORO_V1_BASE_F0_HZ: dict[str, float] = {
    "am_michael": 116.5,
    "bm_george": 145.0,
    "af_heart": 200.0,
    "bf_emma": 181.8,
    "am_fenrir": 140.4,
    "am_puck": 112.1,
    "af_bella": 203.4,
    "af_nicole": 154.8,
    "af_aoede": 184.6,
    "bm_fable": 121.2,
    "am_adam": 120.0,
    "am_liam": 125.7,
    "am_echo": 107.9,
    "am_eric": 158.9,
    "am_onyx": 87.3,
    "am_santa": 160.0,
    "bm_daniel": 125.0,
    "bm_lewis": 90.9,
    "af_alloy": 144.6,
    "af_jessica": 208.7,
    "af_kore": 152.9,
    "af_nova": 165.5,
    "af_river": 179.1,
    "af_sarah": 192.0,
    "af_sky": 160.0,
    "bf_alice": 212.4,
    "bf_isabella": 205.1,
    "bf_lily": 195.9,
}


class KokoroBackend:
    """Fast local Kokoro-82M ONNX engine."""

    name = "kokoro"
    model_id = "kokoro-v1.0-onnx"

    def __init__(
        self,
        cache_dir: Path,
        *,
        device: str = "auto",
        cuda_lib_dirs: list[Path] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self._cache_dir = cache_dir / "kokoro"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._device = device.lower().strip()
        if cuda_lib_dirs is None:
            self._cuda_lib_dirs = resolve_cuda_lib_dirs(resolve_qwen_python())
        else:
            self._cuda_lib_dirs = list(cuda_lib_dirs)
        self._dll_handles: list = []
        self._cuda_dlls_registered: bool = False
        self._on_status = on_status
        self._kokoro = None
        self._workers: list = []
        self._worker_pool: queue.Queue = queue.Queue()
        self._load_lock = threading.Lock()
        self._phonemize_lock = threading.Lock()
        self._style_lock = threading.Lock()
        self._style_cache: dict[tuple, np.ndarray] = {}
        self._resolved_style_cache: OrderedDict[tuple, tuple[np.ndarray, str]] = OrderedDict()
        self._threads_per_worker: int = physical_cpu_cores()
        self.active_provider: str = ""
        self._register_axis: np.ndarray | None = None
        self._register_axis_computed: bool = False

    @property
    def model_path(self) -> Path:
        override = os.environ.get("PERENNA_KOKORO_MODEL", "").strip()
        if override:
            return Path(override).expanduser().resolve()
        return self._cache_dir / "kokoro-v1.0.onnx"

    @property
    def voices_path(self) -> Path:
        override = os.environ.get("PERENNA_KOKORO_VOICES", "").strip()
        if override:
            return Path(override).expanduser().resolve()
        return self._cache_dir / "voices-v1.0.bin"

    @property
    def custom_voices_dir(self) -> Path:
        path = self._cache_dir / "custom"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def list_custom_voices(self) -> list[str]:
        """List custom community voicepack names in `<cache>/kokoro/custom/`."""
        if not self.custom_voices_dir.exists():
            return []
        names: set[str] = set()
        for ext in ("*.npy", "*.npz", "*.pt"):
            for p in self.custom_voices_dir.glob(ext):
                names.add(p.stem)
        return sorted(names)

    def ensure_weights(self, *, refresh: bool = False) -> tuple[Path, Path]:
        if refresh or not self.model_path.exists():
            self._download(KOKORO_MODEL_URL, self.model_path, "Kokoro v1.0 ONNX model (~310 MB)")
        if refresh or not self.voices_path.exists():
            self._download(KOKORO_VOICES_URL, self.voices_path, "Kokoro v1.0 voice pack (~27 MB)")
        return self.model_path, self.voices_path

    def _download(self, url: str, target: Path, label: str) -> None:
        self._emit(f"Downloading {label} into {target.parent} ...")
        tmp = target.with_name(f".{target.name}.{os.getpid()}.part")
        req = urllib.request.Request(url, headers={"User-Agent": "perenna/1.0.1"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                last_pct = -10
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 20:
                            last_pct = pct
                            self._emit(f"  {target.name}: {pct}% ({downloaded // (1024*1024)} MB)")
            os.replace(tmp, target)
            self._emit(f"Saved {target.name}")
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def _register_cuda_dlls(self) -> None:
        if self._cuda_dlls_registered or not self._cuda_lib_dirs:
            return
        self._dll_handles.extend(register_cuda_dll_dirs(self._cuda_lib_dirs))
        self._cuda_dlls_registered = True

    def _has_nvidia_wheel_dirs(self) -> bool:
        active_venv = Path(sys.prefix)
        if (active_venv / "Lib" / "site-packages" / "nvidia").exists():
            return True
        return any(active_venv.glob("lib/python*/site-packages/nvidia"))

    def _build_session_options(self, ort, *, threads: int, for_cuda: bool):
        sess_options = ort.SessionOptions()
        # Suppress verbose CUDA memcpy/ScatterND info noise while surfacing real errors.
        sess_options.log_severity_level = 3
        if hasattr(ort, "GraphOptimizationLevel"):
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Disable mem-pattern planning across dynamic TTS lengths (1..510 phonemes) so ORT does not
        # cache giant per-length memory plans (slashes GPU RSS ~89% and speeds CPU ~11%).
        sess_options.enable_mem_pattern = False
        # On CUDA sessions, keep CPU intra-op threads at 1 with spinning off to stop CPU busy-wait.
        sess_options.intra_op_num_threads = 1 if for_cuda else max(1, int(threads))
        sess_options.inter_op_num_threads = 1
        if for_cuda and hasattr(sess_options, "add_session_config_entry"):
            try:
                sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                sess_options.add_session_config_entry("session.inter_op.allow_spinning", "0")
            except Exception:
                pass
        return sess_options

    @staticmethod
    def _open_ort_session(ort, model_path: Path, sess_options, providers: list[str], provider_options: list[dict[str, str]]):
        try:
            return ort.InferenceSession(
                str(model_path),
                sess_options=sess_options,
                providers=providers,
                provider_options=provider_options,
            )
        except TypeError:
            # Compatibility fallback for minimal test doubles / older wrappers without provider_options.
            return ort.InferenceSession(
                str(model_path),
                sess_options=sess_options,
                providers=providers,
            )

    def _create_ort_session(self, model_path: Path, *, intra_op_threads: int | None = None):
        if self._device in ("auto", "gpu"):
            self._register_cuda_dlls()

        import onnxruntime as ort

        # Only call ort.preload_dlls when pip nvidia-*-cu12/13 wheels exist in sys.prefix;
        # calling it when DLLs live in torch/lib spams 11 false "Failed to load" stderr errors.
        if self._device in ("auto", "gpu") and hasattr(ort, "preload_dlls") and self._has_nvidia_wheel_dirs():
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass

        if hasattr(ort, "set_default_logger_severity"):
            ort.set_default_logger_severity(3)
        threads = max(1, int(intra_op_threads)) if intra_op_threads else physical_cpu_cores()
        available = list(ort.get_available_providers())
        cpu_opts = {"arena_extend_strategy": "kSameAsRequested"}
        cuda_opts = {
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
            "cudnn_conv1d_pad_to_nc1d": "1",
            "do_copy_in_default_stream": "1",
        }

        if self._device == "cpu":
            sess_options = self._build_session_options(ort, threads=threads, for_cuda=False)
            sess = self._open_ort_session(ort, model_path, sess_options, ["CPUExecutionProvider"], [cpu_opts])
            self.active_provider = "CPUExecutionProvider"
            return sess

        if self._device == "gpu":
            if "CUDAExecutionProvider" not in available:
                raise RuntimeError(
                    "Kokoro GPU requested (--gpu), but CUDAExecutionProvider is not installed. "
                    "Run `perenna setup gpu` to install onnxruntime-gpu."
                )
            sess_options = self._build_session_options(ort, threads=threads, for_cuda=True)
            sess = self._open_ort_session(
                ort,
                model_path,
                sess_options,
                ["CUDAExecutionProvider", "CPUExecutionProvider"],
                [cuda_opts, cpu_opts],
            )
            active = list(sess.get_providers())
            if "CUDAExecutionProvider" not in active:
                raise RuntimeError(
                    "Kokoro GPU requested (--gpu), but CUDAExecutionProvider failed to initialize "
                    "(missing CUDA 12 / cuDNN 9 libraries or incompatible GPU driver). "
                    "Run `perenna setup gpu` or pass `--cpu`."
                )
            self.active_provider = "CUDAExecutionProvider"
            return sess

        # Auto mode: use CUDA GPU cleanly if present and working, else silent CPU fallback.
        if "CUDAExecutionProvider" in available:
            try:
                sess_options = self._build_session_options(ort, threads=threads, for_cuda=True)
                sess = self._open_ort_session(
                    ort,
                    model_path,
                    sess_options,
                    ["CUDAExecutionProvider", "CPUExecutionProvider"],
                    [cuda_opts, cpu_opts],
                )
                active = list(sess.get_providers())
                if "CUDAExecutionProvider" in active:
                    self.active_provider = "CUDAExecutionProvider"
                    return sess
            except Exception:
                pass

        sess_options = self._build_session_options(ort, threads=threads, for_cuda=False)
        sess = self._open_ort_session(ort, model_path, sess_options, ["CPUExecutionProvider"], [cpu_opts])
        self.active_provider = "CPUExecutionProvider"
        return sess

    @property
    def active_workers(self) -> int:
        return max(1, len(self._workers))

    @property
    def device_label(self) -> str:
        w = self.active_workers
        if self.active_provider == "CUDAExecutionProvider":
            return f"Kokoro CUDA GPU ({w}w)" if w > 1 else "Kokoro CUDA GPU"
        if self.active_provider == "CPUExecutionProvider":
            if w > 1:
                return f"Kokoro CPU ({w}w x {self._threads_per_worker}t)"
            return f"Kokoro CPU ({self._threads_per_worker}c)"
        return "Kokoro"

    def recommended_workers(self, uncached_count: int, requested: int = 0) -> int:
        """Choose safe cross-OS thread-pool worker count for batch Kokoro synthesis."""
        if uncached_count < 2:
            return 1
        if requested > 0:
            return max(1, min(8, int(requested), uncached_count))
        # Stay single-worker on tiny / 1-paragraph --watch edits so zero extra session load occurs.
        if uncached_count < 4:
            return 1

        will_use_cuda = False
        if self.active_provider == "CUDAExecutionProvider":
            will_use_cuda = True
        elif self.active_provider == "" and self._device != "cpu":
            try:
                self._register_cuda_dlls()
                import onnxruntime as ort

                will_use_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
            except Exception:
                will_use_cuda = False

        if will_use_cuda:
            gpu = detect_nvidia_gpu()
            if uncached_count < 8 or gpu is None or gpu.vram_mib < 4000:
                return 1
            # Gate 2 CUDA workers on live free VRAM when reported so heavy desktop/browser GPU usage
            # stays cleanly at 1w (~3.1 GB VRAM / ~890 MB RAM) instead of spilling into WDDM shared RAM.
            if gpu.free_vram_mib > 0 and gpu.free_vram_mib < 3800:
                return 1
            return 2

        cores = physical_cpu_cores()
        return min(4, max(1, cores // 2))

    def prepare_workers(self, target_workers: int) -> int:
        """Initialize `target_workers` independent Kokoro ONNX sessions for thread-safe parallel runs."""
        desired = max(1, min(8, int(target_workers)))
        with self._load_lock:
            if len(self._workers) >= desired:
                return len(self._workers)

            from kokoro_onnx import Kokoro

            model_path, voices_path = self.ensure_weights()
            cores = physical_cpu_cores()
            threads = max(1, cores // desired)
            self._threads_per_worker = threads

            while len(self._workers) < desired:
                sess = self._create_ort_session(model_path, intra_op_threads=threads)
                instance = Kokoro.from_session(sess, str(voices_path))
                self._workers.append(instance)
                self._worker_pool.put(instance)
                if self._kokoro is None:
                    self._kokoro = instance
                    label = (
                        f"CUDA GPU ({desired} workers)"
                        if self.active_provider == "CUDAExecutionProvider" and desired > 1
                        else (
                            "CUDA GPU"
                            if self.active_provider == "CUDAExecutionProvider"
                            else (
                                f"CPU ({desired} workers x {self._threads_per_worker}t)"
                                if desired > 1
                                else f"CPU ({self._threads_per_worker}c)"
                            )
                        )
                    )
                    self._emit(f"Loading Kokoro-82M ONNX runtime ({label})...")
            return len(self._workers)

    def _load(self):
        if self._kokoro is not None:
            return self._kokoro
        self.prepare_workers(1)
        return self._kokoro

    def _create_audio(
        self,
        kokoro,
        text: str,
        voice_arg,
        speed: float,
        lang: str,
        *,
        stress_terms: tuple[str, ...] = (),
    ):
        """Serialize espeak-ng phonemization (<1ms) with inline /IPA/ and phoneme-space ==stress==."""
        tokenizer = getattr(kokoro, "tokenizer", None)
        if tokenizer is not None and hasattr(tokenizer, "phonemize"):
            with self._phonemize_lock:
                phonemes = _phonemize_text(tokenizer, text, lang=lang, stress_terms=stress_terms)
            if phonemes and phonemes.strip():
                return _kokoro_create_no_double_trim(
                    kokoro,
                    phonemes,
                    voice=voice_arg,
                    speed=speed,
                    lang=lang,
                    is_phonemes=True,
                )
        prepared = _prepare_text_for_phonemizer(_INLINE_IPA_RE.sub(r"\1", text))
        return _kokoro_create_no_double_trim(kokoro, prepared, voice=voice_arg, speed=speed, lang=lang)

    def list_voices(self) -> list[str]:
        kokoro = self._load()
        return sorted(set(kokoro.get_voices()) | set(self.list_custom_voices()))

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if not self._workers:
            self._load()
        kokoro = self._worker_pool.get()
        try:
            mood_profile = resolve_mood(request.mood)
            voice_arg, lang = self._resolve_voice_and_lang(
                kokoro,
                request.voice,
                mood_profile=mood_profile,
                blend_moods=request.blend_moods,
                shift_pitch=request.shift_pitch,
                pitch=request.pitch,
            )
            speed = _adjust_speed_for_mood_and_tone(request.speed, mood_profile, request.tone)

            if request.stress_terms:
                return self._synthesize_with_stress(kokoro, request.text, voice_arg, lang, speed, request.stress_terms)

            samples, sr = self._create_audio(kokoro, request.text, voice_arg, speed, lang)
            return SynthesisResult(audio=np.asarray(samples, dtype=np.float32), sample_rate=int(sr))
        finally:
            self._worker_pool.put(kokoro)

    def _synthesize_with_stress(
        self,
        kokoro,
        text: str,
        voice_arg,
        lang: str,
        base_speed: float,
        stress_terms: tuple[str, ...],
    ) -> SynthesisResult:
        """Apply phoneme-space ==stress== inside ONE unbroken ONNX call (zero cold-fragment splitting)."""
        tokenizer = getattr(kokoro, "tokenizer", None)
        if tokenizer is not None and hasattr(tokenizer, "phonemize"):
            # Keep full PL-BERT / F0 contour intact in one pass; reinforce IPA stress `ˈ` + subtle `ː`.
            full_stressed = (
                len(stress_terms) == 1
                and text.strip().rstrip(".!?") == stress_terms[0].strip().rstrip(".!?")
            )
            spd = max(0.90, round(base_speed * 0.97, 3)) if full_stressed else base_speed
            samples, sr = self._create_audio(
                kokoro,
                text,
                voice_arg,
                spd,
                lang,
                stress_terms=stress_terms,
            )
            arr = np.asarray(samples, dtype=np.float32)
            return SynthesisResult(audio=arr, sample_rate=int(sr))

        # Fallback for mock/tokenizer-less backends: single continuous pass without mid-clause stalls.
        spd = max(0.90, round(base_speed * 0.96, 3))
        samples, sr = self._create_audio(kokoro, text, voice_arg, spd, lang)
        arr = np.asarray(samples, dtype=np.float32) * np.float32(1.08)
        return SynthesisResult(audio=arr, sample_rate=int(sr))

    def _load_style_vector(self, kokoro, name: str) -> np.ndarray:
        """Load a `(510, 1, 256)` float32 style tensor from stock pack or safe custom voice file (cached)."""
        clean = name.strip()
        # Check custom voicepack folder first (or direct existing file path), keyed by path+mtime for --watch safety.
        custom_path: Path | None = None
        direct = Path(clean)
        if direct.suffix.lower() in (".npy", ".npz", ".pt") and direct.exists():
            custom_path = direct
        else:
            custom_dir = self.custom_voices_dir
            for ext in (".npy", ".npz", ".pt"):
                cand = custom_dir / f"{clean}{ext}"
                if cand.exists():
                    custom_path = cand
                    break

        if custom_path is not None:
            try:
                mtime_ns = custom_path.stat().st_mtime_ns
            except OSError:
                mtime_ns = 0
            cache_key = ("custom", str(custom_path.resolve()), mtime_ns)
            with self._style_lock:
                cached = self._style_cache.get(cache_key)
            if cached is not None:
                return cached
            arr = load_custom_voice_tensor(custom_path)
            arr.setflags(write=False)
            with self._style_lock:
                self._style_cache[cache_key] = arr
            return arr

        # Include id(kokoro.voices) when available so unit tests swapping fake kokoro objects never cross-hit.
        voices_token = id(getattr(kokoro, "voices", kokoro))
        cache_key = ("stock", voices_token, clean)
        with self._style_lock:
            cached = self._style_cache.get(cache_key)
        if cached is not None:
            return cached

        arr = np.asarray(kokoro.get_voice_style(clean), dtype=np.float32).copy()
        arr.setflags(write=False)
        with self._style_lock:
            self._style_cache[cache_key] = arr
        return arr

    def _get_register_axis(self, kokoro) -> np.ndarray | None:
        """Compute the per-row unit pitch-register axis in `[128:]` prosody space from loaded voices.

        Primary path fits per-row dual-form Ridge regression against measured Kokoro v1.0 baseline
        log(F0) across all 28 English voices (`R^2 = 0.978`, locking OG pitch within ~1 Hz).
        Fallback path for custom/future voicepacks uses `normalize(mean(female) - mean(male))` (`cos=0.93`).
        """
        if self._register_axis_computed:
            return self._register_axis
        with self._load_lock:
            if self._register_axis_computed:
                return self._register_axis
            try:
                voices = list(kokoro.get_voices())
                voice_lookup = {str(n).lower(): str(n) for n in voices}
                matched = [
                    (voice_lookup[k], hz)
                    for k, hz in _KOKORO_V1_BASE_F0_HZ.items()
                    if k in voice_lookup
                ]
                if len(matched) >= 8:
                    # Shape: (R, N, 128) where R=510 rows, N=matched voices.
                    P = np.stack(
                        [
                            np.asarray(kokoro.get_voice_style(name), dtype=np.float64)[:, 0, KOKORO_TIMBRE_DIM:]
                            for name, _ in matched
                        ],
                        axis=1,
                    )
                    y = np.log(np.array([hz for _, hz in matched], dtype=np.float64))
                    yc = y - y.mean()
                    Pc = P - P.mean(axis=1, keepdims=True)
                    n_rows, n_voices, _ = Pc.shape
                    # Scale ridge lambda proportionally to each row's energy so volatile short-phrase rows
                    # (0..15, norm 5..12) and normal rows (50+, norm ~2) stay equally well-conditioned.
                    row_energy = np.einsum("rnd,rnd->r", Pc, Pc) / float(n_voices)
                    lam = np.maximum(0.08 * row_energy, 1e-4)[:, None, None]
                    gram = np.einsum("rnd,rmd->rnm", Pc, Pc) + lam * np.eye(n_voices, dtype=np.float64)[None, :, :]
                    rhs = np.broadcast_to(yc[None, :, None], (n_rows, n_voices, 1))
                    alpha = np.linalg.solve(gram, rhs)[..., 0]
                    weights = np.einsum("rnd,rn->rd", Pc, alpha)
                    norm = np.linalg.norm(weights, axis=-1, keepdims=True)
                    if float(np.max(norm)) > 1e-7:
                        self._register_axis = (weights / np.maximum(norm, 1e-9)).astype(np.float32)[:, None, :]
                else:
                    m_vecs = [
                        np.asarray(kokoro.get_voice_style(n), dtype=np.float32)[..., KOKORO_TIMBRE_DIM:]
                        for n in voices
                        if str(n).lower().startswith(("am_", "bm_"))
                    ]
                    f_vecs = [
                        np.asarray(kokoro.get_voice_style(n), dtype=np.float32)[..., KOKORO_TIMBRE_DIM:]
                        for n in voices
                        if str(n).lower().startswith(("af_", "bf_"))
                    ]
                    if m_vecs and f_vecs:
                        diff = np.mean(f_vecs, axis=0) - np.mean(m_vecs, axis=0)
                        norm = np.linalg.norm(diff, axis=-1, keepdims=True)
                        if float(np.max(norm)) > 1e-7:
                            self._register_axis = (diff / np.maximum(norm, 1e-9)).astype(np.float32)
            except Exception:
                self._register_axis = None
            self._register_axis_computed = True
            return self._register_axis

    def _resolve_voice_and_lang(
        self,
        kokoro,
        voice_spec: str,
        *,
        mood_profile=None,
        blend_moods: bool = True,
        shift_pitch: bool = False,
        pitch: float = 0.0,
    ):
        """Resolve stock/custom voices, `+` timbre blends, `@` register-locked grafts, `@~` pitch-shift grafts, and inline `pitch`."""
        spec = voice_spec.strip()
        mood_name = mood_profile.name if mood_profile is not None else ""
        has_pitch_shift_op = "@~" in spec
        has_reglock_op = "@=" in spec
        has_graft = "@" in spec
        has_blend = "+" in spec
        has_pitch_nudge = abs(float(pitch)) > 1e-4
        has_mood = (
            blend_moods
            and mood_profile is not None
            and mood_profile.name != "neutral"
            and mood_profile.kokoro_blend_weight > 0.0
        )
        # Skip cache when spec references a live custom voice file so on-disk updates during --watch take effect.
        is_simple_stock = not has_graft and not has_blend and not self._is_custom_voice(spec)
        if is_simple_stock and not has_pitch_nudge and not has_mood:
            return spec, _infer_kokoro_lang(spec)

        can_cache_resolved = not any(
            self._is_custom_voice(tok)
            for side in spec.replace("@~", "@").replace("@=", "@").split("@")
            for part in side.split("+")
            for tok in [part.split("*", 1)[-1].strip()]
            if tok
        )
        voices_token = id(getattr(kokoro, "voices", kokoro))
        resolved_key = (
            voices_token,
            spec,
            mood_name if has_mood else "",
            bool(blend_moods),
            bool(shift_pitch),
            round(float(pitch), 4) if has_pitch_nudge else 0.0,
        )
        if can_cache_resolved:
            with self._style_lock:
                hit = self._resolved_style_cache.get(resolved_key)
                if hit is not None:
                    self._resolved_style_cache.move_to_end(resolved_key)
                    return hit

        # Register-Locked is ON by default so OG pitch stays intact; `@~` or `--shift-pitch` unlocks pitch discovery.
        register_locked = (not shift_pitch and not has_pitch_shift_op) or has_reglock_op
        need_reg_axis = register_locked or has_pitch_nudge or (has_mood and not shift_pitch)
        reg_axis = self._get_register_axis(kokoro) if need_reg_axis else None

        explicit_donors: set[str] = set()
        if has_graft:
            sep = "@~" if has_pitch_shift_op else ("@=" if has_reglock_op else "@")
            timbre_expr, prosody_expr = spec.split(sep, 1)
            explicit_donors = {name.lower() for _, name in _parse_weighted_terms(prosody_expr)}
            base_vec, lead_name = self._eval_weighted_expr(kokoro, timbre_expr)
            style_vec = base_vec.copy()
            style_vec[..., KOKORO_TIMBRE_DIM:] = self._eval_prosody_graft(
                kokoro,
                base_prosody=base_vec[..., KOKORO_TIMBRE_DIM:],
                prosody_expr=prosody_expr,
                register_axis=reg_axis if register_locked else None,
            )
            lang = _infer_kokoro_lang(lead_name)
        elif has_blend:
            style_vec, lead_name = self._eval_weighted_expr(kokoro, spec)
            lang = _infer_kokoro_lang(lead_name)
        else:
            lead_name = spec
            lang = _infer_kokoro_lang(spec)
            style_vec = self._load_style_vector(kokoro, spec)

        # Apply prosody-first SLERP mood shaping: lock [:128] speaker timbre at 100%, shift only [128:] prosody.
        # Keep mood donors strictly accent-matched (never graft British en-gb onto US en-us, which corrupts
        # short-row phoneme endings), avoid double-stacking an already-grafted donor, and let expressive moods
        # lift F0 naturally while calm/deep moods stay register-locked.
        if (
            blend_moods
            and mood_profile is not None
            and mood_profile.name != "neutral"
            and mood_profile.kokoro_blend_weight > 0.0
        ):
            gender = infer_voice_gender(lead_name)
            partner = (
                mood_profile.kokoro_female_blend
                if gender == "female"
                else mood_profile.kokoro_male_blend
            )
            # British voices draw calm/dry poise from British bf_emma (when not already bf_emma);
            # US voices strictly stay on US donors so short-utterance manifolds never cross accents.
            if (
                lang == "en-gb"
                and mood_profile.name in ("grounded", "deadpan", "skeptical")
                and lead_name.lower() != "bf_emma"
                and "bf_emma" not in explicit_donors
            ):
                partner = "bf_emma"
            if not partner or partner.lower() == lead_name.lower():
                partner = getattr(mood_profile, "kokoro_fallback_blend", None)
            if partner and partner.lower() != lead_name.lower():
                try:
                    w = min(0.40, float(mood_profile.kokoro_blend_weight))
                    # Avoid double-dosing a prosody donor that the user already grafted via `@`/`@~`.
                    if partner.lower() in explicit_donors:
                        w *= 0.45
                    partner_vec = self._load_style_vector(kokoro, partner)
                    style_vec = style_vec.copy()
                    cur_p = style_vec[..., KOKORO_TIMBRE_DIM:]
                    partner_p = partner_vec[..., KOKORO_TIMBRE_DIM:]
                    # Keep calm/deep moods register-locked even on invented `@~` voices so the invented voice's
                    # pitch stays stable across grounded/hushed/story moods (unless global --shift-pitch is active
                    # without an explicit `@=` lock override).
                    mood_lock = getattr(mood_profile, "kokoro_lock_register", True) and (
                        not shift_pitch or has_reglock_op
                    )
                    mood_axis = reg_axis if mood_lock else None
                    style_vec[..., KOKORO_TIMBRE_DIM:] = _graft_prosody_slerp(
                        cur_p,
                        partner_p,
                        w,
                        register_axis=mood_axis,
                    )
                except Exception:
                    pass

        # Apply optional inline/block `[pitch: -1.0]` register steering along the 1-D log(F0) axis in `[128:]`
        # while preserving 100% of `[:128]` speaker timbre and exact `[128:]` manifold norm.
        if has_pitch_nudge and reg_axis is not None:
            style_vec = style_vec.copy()
            clamped_p = max(-2.0, min(2.0, float(pitch)))
            p64 = style_vec[..., KOKORO_TIMBRE_DIM:].astype(np.float64)
            p_norm = np.linalg.norm(p64, axis=-1, keepdims=True)
            shifted = p64 + (clamped_p * 0.22 * p_norm) * reg_axis.astype(np.float64)
            s_norm = np.linalg.norm(shifted, axis=-1, keepdims=True)
            style_vec[..., KOKORO_TIMBRE_DIM:] = (shifted / np.maximum(s_norm, 1e-9) * p_norm).astype(np.float32)

        out_vec = style_vec.astype(np.float32, copy=False)
        if can_cache_resolved:
            cached_vec = out_vec.copy()
            cached_vec.setflags(write=False)
            with self._style_lock:
                self._resolved_style_cache[resolved_key] = (cached_vec, lang)
                self._resolved_style_cache.move_to_end(resolved_key)
                while len(self._resolved_style_cache) > 64:
                    self._resolved_style_cache.popitem(last=False)
            return cached_vec, lang
        return out_vec, lang

    def _is_custom_voice(self, name: str) -> bool:
        p = Path(name)
        if p.suffix.lower() in (".npy", ".npz", ".pt") and p.exists():
            return True
        for ext in (".npy", ".npz", ".pt"):
            if (self.custom_voices_dir / f"{name}{ext}").exists():
                return True
        return False

    def _eval_weighted_expr(self, kokoro, expr: str) -> tuple[np.ndarray, str]:
        terms = _parse_weighted_terms(expr)
        weighted = [(w, self._load_style_vector(kokoro, name), name) for w, name in terms]
        total_w = sum(w for w, _, _ in weighted)
        if total_w <= 0.0:
            raise ValueError(f"Voice weights must sum to > 0: {expr!r}")
        if len(weighted) == 1:
            return weighted[0][1].astype(np.float32), weighted[0][2]
        # Spherical interpolation separately on [:128] timbre and [128:] prosody prevents norm collapse.
        timbre_terms = [(w, vec[..., :KOKORO_TIMBRE_DIM]) for w, vec, _ in weighted]
        prosody_terms = [(w, vec[..., KOKORO_TIMBRE_DIM:]) for w, vec, _ in weighted]
        out = np.empty_like(weighted[0][1], dtype=np.float32)
        out[..., :KOKORO_TIMBRE_DIM] = _slerp_weighted_mean(timbre_terms)
        out[..., KOKORO_TIMBRE_DIM:] = _slerp_weighted_mean(prosody_terms)
        dominant_name = max(weighted, key=lambda item: item[0])[2]
        return out, dominant_name

    def _eval_prosody_graft(
        self,
        kokoro,
        *,
        base_prosody: np.ndarray,
        prosody_expr: str,
        register_axis: np.ndarray | None = None,
    ) -> np.ndarray:
        """Blend donor prosody `[128:]` onto base prosody via norm-preserving SLERP.

        - Bare `A@B` (implicit weight) transfers full cadence direction of B (`@` locks OG pitch register
          and base norm on every row; `@~` blends along the full 128-D hypersphere).
        - Weighted `A@0.4*B` (explicit total weight < 1.0) moves `w` of the geodesic arc from A to B.
        - Multi-donor `A@0.35*B+0.15*C` forms the spherical donor target first, then SLERPs by `total_w`.
        """
        parsed = _parse_weighted_terms_with_explicit(prosody_expr)
        has_explicit = any(is_exp for _, _, is_exp in parsed)
        donor_vecs = [(w, self._load_style_vector(kokoro, name)[..., KOKORO_TIMBRE_DIM:]) for w, name, _ in parsed]
        total_w = sum(w for w, _ in donor_vecs)
        if total_w <= 0.0:
            raise ValueError(f"Prosody graft weights must sum to > 0: {prosody_expr!r}")

        donor_target = _slerp_weighted_mean(donor_vecs)
        eff_weight = total_w if (has_explicit and 0.0 < total_w < 1.0) else 1.0
        return _graft_prosody_slerp(
            base_prosody,
            donor_target,
            eff_weight,
            register_axis=register_axis,
        )

    def close(self) -> None:
        with self._load_lock:
            for worker in self._workers:
                voices_obj = getattr(worker, "voices", None)
                close_fn = getattr(voices_obj, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            self._kokoro = None
            self._register_axis = None
            self._register_axis_computed = False
            self._workers.clear()
            while True:
                try:
                    self._worker_pool.get_nowait()
                except queue.Empty:
                    break
        with self._style_lock:
            self._style_cache.clear()
            self._resolved_style_cache.clear()

    def _emit(self, message: str) -> None:
        if self._on_status:
            self._on_status(message)


def _slerp_vectors(
    a: np.ndarray,
    b: np.ndarray,
    weight: float,
    *,
    target_norm: np.ndarray | None = None,
) -> np.ndarray:
    """Row-wise spherical linear interpolation preserving smooth hypersphere norms (zero chord collapse)."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    w = float(max(0.0, min(1.0, weight)))
    if w <= 0.0:
        if target_norm is None:
            return a64.astype(np.float32)
        na = np.linalg.norm(a64, axis=-1, keepdims=True)
        return (a64 / np.maximum(na, 1e-9) * target_norm).astype(np.float32)

    na = np.linalg.norm(a64, axis=-1, keepdims=True)
    nb = np.linalg.norm(b64, axis=-1, keepdims=True)
    ua = a64 / np.maximum(na, 1e-9)
    ub = b64 / np.maximum(nb, 1e-9)

    dot = np.clip(np.sum(ua * ub, axis=-1, keepdims=True), -1.0, 1.0)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)

    # Smooth linear fallback when vectors are nearly collinear (sin(theta) ~ 0) or antipodal.
    use_slerp = sin_theta > 1e-4
    safe_sin = np.where(use_slerp, sin_theta, 1.0)
    slerp_dir = (np.sin((1.0 - w) * theta) * ua + np.sin(w * theta) * ub) / safe_sin
    lerp_raw = (1.0 - w) * ua + w * ub
    lerp_norm = np.linalg.norm(lerp_raw, axis=-1, keepdims=True)
    lerp_dir = np.where(lerp_norm > 1e-9, lerp_raw / np.maximum(lerp_norm, 1e-9), ua)

    direction = np.where(use_slerp, slerp_dir, lerp_dir)
    dir_norm = np.linalg.norm(direction, axis=-1, keepdims=True)
    direction = np.where(dir_norm > 1e-9, direction / np.maximum(dir_norm, 1e-9), ua)

    out_norm = target_norm if target_norm is not None else ((1.0 - w) * na + w * nb)
    return (direction * out_norm).astype(np.float32)


def _slerp_weighted_mean(weighted_vecs: list[tuple[float, np.ndarray]]) -> np.ndarray:
    """Compute a norm-preserving spherical weighted blend for 1, 2, or N style vectors."""
    if len(weighted_vecs) == 1:
        return np.asarray(weighted_vecs[0][1], dtype=np.float32).copy()
    total_w = sum(w for w, _ in weighted_vecs)
    if total_w <= 0.0:
        raise ValueError("Voice weights must sum to > 0")
    if len(weighted_vecs) == 2:
        (w0, v0), (w1, v1) = weighted_vecs
        return _slerp_vectors(v0, v1, w1 / total_w)

    acc_dir = np.zeros_like(weighted_vecs[0][1], dtype=np.float64)
    acc_norm = np.zeros((*weighted_vecs[0][1].shape[:-1], 1), dtype=np.float64)
    for w, vec in weighted_vecs:
        p = w / total_w
        v64 = np.asarray(vec, dtype=np.float64)
        n = np.linalg.norm(v64, axis=-1, keepdims=True)
        acc_dir += p * (v64 / np.maximum(n, 1e-9))
        acc_norm += p * n
    dn = np.linalg.norm(acc_dir, axis=-1, keepdims=True)
    unit = np.where(dn > 1e-9, acc_dir / np.maximum(dn, 1e-9), 0.0)
    return (unit * acc_norm).astype(np.float32)


def _graft_prosody_slerp(
    base_prosody: np.ndarray,
    donor_prosody: np.ndarray,
    weight: float,
    *,
    register_axis: np.ndarray | None = None,
) -> np.ndarray:
    """Transfer donor prosody `[128:]` along the geodesic hypersphere.

    - When `register_axis` is active (default `@`): decomposes `base` and `donor` into their 1-D
      pitch-register component + 127-D orthogonal cadence slice, SLERPs only the 127-D orthogonal
      slice while preserving `||base_orth||` -> guarantees BOTH exact OG pitch register
      (`dot(out, axis) == dot(base, axis)`) AND exact trained manifold norm (`||out|| == ||base||`)
      across all 510 rows.
    - When `register_axis` is None (`@~` / `--shift-pitch` / expressive F0-unlocked moods): runs
      full 128-D SLERP with smooth interpolated norm (zero chord collapse).
    """
    w = float(max(0.0, min(1.0, weight)))
    if w <= 0.0:
        return np.asarray(base_prosody, dtype=np.float32).copy()
    if register_axis is None:
        return _slerp_vectors(base_prosody, donor_prosody, w)

    b64 = np.asarray(base_prosody, dtype=np.float64)
    d64 = np.asarray(donor_prosody, dtype=np.float64)
    ax = np.asarray(register_axis, dtype=np.float64)
    b_reg = np.sum(b64 * ax, axis=-1, keepdims=True) * ax
    d_reg = np.sum(d64 * ax, axis=-1, keepdims=True) * ax
    b_orth = b64 - b_reg
    d_orth = d64 - d_reg

    b_orth_norm = np.linalg.norm(b_orth, axis=-1, keepdims=True)
    new_orth = _slerp_vectors(b_orth, d_orth, w, target_norm=b_orth_norm).astype(np.float64)
    return (b_reg + new_orth).astype(np.float32)


def _prepare_text_for_phonemizer(text: str, *, strip_quotes: bool = True) -> str:
    """Normalize ellipsis, rhythmic dashes, and dialogue quotes for Kokoro's phoneme vocab.

    Kokoro encodes literal `"` / `“` / `”` as active tokens (11/14/15) rather than silence, which
    injects theatrical accent shifts and 100-240ms drag on short dialogue snippets. Strip double
    quotes cleanly here (after `parser.py` has already applied `--dialogue-contrast`), while
    preserving apostrophes in contractions (`You're`, `don't`).
    """
    s = text.replace("...", "\u2026")
    if strip_quotes:
        s = s.replace('"', "").replace("\u201c", "").replace("\u201d", "")
    # espeak-ng silently eats ASCII `--` and ` - `, whereas Unicode U+2014 survives as Kokoro token 9.
    s = _DASH_BEAT_RE.sub(" \u2014 ", s)
    return s


def _apply_ipa_stress(phonemes: str) -> str:
    """Reinforce primary IPA stress (`ˈ` + gentle vowel weight `ː`) on stressed content words in-place."""
    tokens = phonemes.split()
    if not tokens:
        return phonemes
    out: list[str] = []
    for tok in tokens:
        alpha_chars = [c for c in tok if c.isalpha()]
        if len(alpha_chars) < 2:
            out.append(tok)
            continue
        cur = tok
        if "\u02c8" not in cur:
            if "\u02cc" in cur:
                cur = cur.replace("\u02cc", "\u02c8", 1)
            else:
                for idx, ch in enumerate(cur):
                    if ch in _IPA_VOWELS:
                        cur = cur[:idx] + "\u02c8" + cur[idx:]
                        break
        # Add subtle vowel length mark `ː` right after the primary-stressed vowel on content words.
        if len(alpha_chars) >= 3:
            stress_pos = cur.find("\u02c8")
            if stress_pos != -1:
                for idx in range(stress_pos + 1, len(cur)):
                    if cur[idx] in _IPA_VOWELS:
                        nxt = cur[idx + 1] if idx + 1 < len(cur) else ""
                        if nxt != "\u02d0":
                            cur = cur[: idx + 1] + "\u02d0" + cur[idx + 1 :]
                        break
        out.append(cur)
    return " ".join(out)


def _normalize_raw_ipa(ipa: str) -> str:
    """Normalize common ASCII lookalikes inside raw `/IPA/` overrides to Kokoro's exact phoneme vocab."""
    # Kokoro's vocab contains IPA U+0261 (`ɡ`) rather than ASCII `g` (which tokenizer silently drops).
    return ipa.strip().replace("g", "\u0261")


def _join_phoneme_parts(parts: list[str]) -> str:
    """Join phoneme fragments cleanly without inserting a stray space before trailing punctuation."""
    joined = ""
    for piece in parts:
        p = piece.strip()
        if not p:
            continue
        if not joined:
            joined = p
        elif p[0] in ",.;:!?)]}" or joined[-1] in "([{":
            joined += p
        else:
            joined += " " + p
    return joined


def _phonemize_segment_with_ipa(
    tokenizer,
    segment: str,
    lang: str,
    *,
    apply_stress: bool = False,
) -> str:
    """Phonemize one text segment while splicing inline `[word](/IPA/)` overrides verbatim."""
    if not _INLINE_IPA_RE.search(segment):
        prepared = _prepare_text_for_phonemizer(segment)
        ph = tokenizer.phonemize(prepared, lang=lang) if prepared.strip() else ""
        return _apply_ipa_stress(ph) if (apply_stress and ph) else ph

    parts: list[str] = []
    pos = 0
    for match in _INLINE_IPA_RE.finditer(segment):
        before = segment[pos : match.start()]
        if before.strip():
            ph = tokenizer.phonemize(_prepare_text_for_phonemizer(before), lang=lang).strip()
            if ph:
                parts.append(_apply_ipa_stress(ph) if apply_stress else ph)
        # Keep explicit user `/IPA/` overrides untouched by automatic stress mutation.
        ipa = _normalize_raw_ipa(match.group(2))
        if ipa:
            parts.append(ipa)
        pos = match.end()
    tail = segment[pos:]
    if tail.strip():
        # Preserve leading punctuation immediately following `[word](/IPA/)` (e.g. `, please.`).
        lead_punct_m = re.match(r"^([,.;:!?]+)(.*)$", tail.lstrip())
        if lead_punct_m:
            punct, rest = lead_punct_m.group(1), lead_punct_m.group(2).strip()
            parts.append(punct)
            if rest:
                ph = tokenizer.phonemize(_prepare_text_for_phonemizer(rest), lang=lang).strip()
                if ph:
                    parts.append(_apply_ipa_stress(ph) if apply_stress else ph)
        else:
            ph = tokenizer.phonemize(_prepare_text_for_phonemizer(tail), lang=lang).strip()
            if ph:
                parts.append(_apply_ipa_stress(ph) if apply_stress else ph)
    return _join_phoneme_parts(parts)


def _phonemize_text(
    tokenizer,
    text: str,
    *,
    lang: str,
    stress_terms: tuple[str, ...] = (),
) -> str:
    """Convert text to Kokoro IPA phonemes in one continuous sequence with /IPA/ and ==stress== support."""
    if not stress_terms:
        return _phonemize_segment_with_ipa(tokenizer, text, lang)

    spans = _split_by_stress_terms(text, stress_terms)
    if len(spans) <= 1 and not (spans and spans[0][1]):
        return _phonemize_segment_with_ipa(tokenizer, text, lang)

    pieces: list[str] = []
    for frag, is_stressed in spans:
        if not frag.strip():
            continue
        ph = _phonemize_segment_with_ipa(tokenizer, frag, lang, apply_stress=is_stressed).strip()
        if ph:
            pieces.append(ph)
    return _join_phoneme_parts(pieces)


def _kokoro_create_no_double_trim(kokoro, text_or_phonemes: str, **kwargs):
    """Call `kokoro.create(..., trim=False)` when supported so Perenna controls edge trimming once."""
    try:
        return kokoro.create(text_or_phonemes, trim=False, **kwargs)
    except TypeError:
        return kokoro.create(text_or_phonemes, **kwargs)


def _project_out_register(delta: np.ndarray, axis: np.ndarray | None) -> np.ndarray:
    """Remove the 1-D pitch-register component from a `[128:]` prosody delta vector."""
    if axis is None:
        return delta
    proj = np.sum(delta * axis, axis=-1, keepdims=True) * axis
    return (delta - proj).astype(np.float32)


def _infer_kokoro_lang(voice_name: str) -> str:
    low = voice_name.lower()
    if low.startswith(("bf_", "bm_")):
        return "en-gb"
    if low.startswith(("jf_", "jm_")):
        return "ja"
    if low.startswith(("zf_", "zm_")):
        return "cmn"
    if low.startswith(("ef_", "em_")):
        return "es"
    if low.startswith(("ff_", "fm_")):
        return "fr-fr"
    if low.startswith(("hf_", "hm_")):
        return "hi"
    if low.startswith(("if_", "im_")):
        return "it"
    if low.startswith(("pf_", "pm_")):
        return "pt-br"
    return "en-us"


def _adjust_speed_for_mood_and_tone(base_speed: float, mood_profile, tone: str) -> float:
    speed = base_speed
    if mood_profile is not None and mood_profile.name != "neutral":
        speed *= mood_profile.kokoro_speed_mult
    if tone:
        low = tone.lower()
        if any(word in low for word in _SLOW_TONE_WORDS):
            speed *= 0.96
        elif any(word in low for word in _FAST_TONE_WORDS):
            speed *= 1.05
    # Prevent accidental cumulative slowdowns into sluggish sub-0.85x delivery unless user asked <0.85 explicitly.
    floor = min(0.85, base_speed)
    return max(floor, min(1.35, round(speed, 3)))


def _split_by_stress_terms(text: str, stress_terms: tuple[str, ...]) -> list[tuple[str, bool]]:
    """Split a chunk cleanly around stressed phrases on word boundaries while keeping trailing punctuation."""
    ordered = sorted({t for t in stress_terms if t and t in text}, key=len, reverse=True)
    if not ordered:
        return [(text, False)]

    alts = []
    for t in ordered:
        prefix = r"(?<!\w)" if t[0].isalnum() else ""
        suffix = r"(?!\w)" if t[-1].isalnum() else ""
        alts.append(prefix + re.escape(t) + suffix)
    pattern = re.compile("(" + "|".join(alts) + r")([.,!?;:]*)")
    spans: list[tuple[str, bool]] = []
    pos = 0
    for match in pattern.finditer(text):
        before = text[pos : match.start()].strip()
        if before:
            spans.append((before, False))
        stressed = (match.group(1) + match.group(2)).strip()
        if stressed:
            spans.append((stressed, True))
        pos = match.end()
    tail = text[pos:].strip()
    if tail:
        spans.append((tail, False))
    return spans


_CLAUSE_END_PUNCT = (".", ",", "!", "?", ";", ":")
_BEFORE_CLAUSE_RE = re.compile(r"^(.*[,.;:!?])\s+(.+)$")
_AFTER_CLAUSE_RE = re.compile(r"^([^,.;:!?]+[,.;:!?])\s+(.+)$")


def _align_stress_spans(spans: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """Align stressed spans onto natural clause boundaries so StyleTTS2 never stalls mid-clause.

    Splitting `"and I am"` from `"not leaving her behind."` forces an unnatural pitch drop and dead gap
    on the severed connector. Keep unpunctuated connectors attached to their stressed clause while
    preserving clean splits at commas, periods, semicolons, and colons.
    """
    if len(spans) <= 1:
        return spans

    aligned: list[tuple[str, bool]] = []
    for frag, is_stressed in spans:
        frag = frag.strip()
        if not frag:
            continue

        if is_stressed:
            if aligned and aligned[-1][1] and not aligned[-1][0].endswith(_CLAUSE_END_PUNCT):
                aligned[-1] = (f"{aligned[-1][0]} {frag}", True)
                continue
            if aligned and not aligned[-1][1]:
                prev_text = aligned[-1][0]
                if not prev_text.endswith(_CLAUSE_END_PUNCT):
                    m_before = _BEFORE_CLAUSE_RE.match(prev_text)
                    if m_before:
                        head = m_before.group(1).strip()
                        lead = m_before.group(2).strip()
                        aligned[-1] = (head, False)
                        aligned.append((f"{lead} {frag}", True))
                        continue
                    aligned[-1] = (f"{prev_text} {frag}", True)
                    continue
            aligned.append((frag, True))
        else:
            if aligned and aligned[-1][1]:
                prev_text = aligned[-1][0]
                if not prev_text.endswith(_CLAUSE_END_PUNCT):
                    m_after = _AFTER_CLAUSE_RE.match(frag)
                    if m_after:
                        tail = m_after.group(1).strip()
                        rest = m_after.group(2).strip()
                        aligned[-1] = (f"{prev_text} {tail}", True)
                        if rest:
                            aligned.append((rest, False))
                        continue
                    aligned[-1] = (f"{prev_text} {frag}", True)
                    continue
            aligned.append((frag, False))

    return aligned


def _parse_weighted_terms_with_explicit(expr: str) -> list[tuple[float, str, bool]]:
    parts = [p.strip() for p in expr.split("+") if p.strip()]
    if not parts:
        raise ValueError(f"Empty voice expression: {expr!r}")
    out: list[tuple[float, str, bool]] = []
    for part in parts:
        if "*" in part:
            w_str, name = part.split("*", 1)
            weight = float(w_str.strip())
            if weight < 0:
                raise ValueError(f"Voice weight must be non-negative: {part!r}")
            out.append((weight, name.strip(), True))
        else:
            out.append((1.0, part, False))
    return out


def _parse_weighted_terms(expr: str) -> list[tuple[float, str]]:
    return [(w, name) for w, name, _ in _parse_weighted_terms_with_explicit(expr)]


def _normalize_voice_shape(arr: np.ndarray, source: Path) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape == (KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM):
        return arr
    if arr.shape == (KOKORO_STYLE_LEN, KOKORO_STYLE_DIM):
        return arr.reshape(KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM)
    if arr.shape == (1, KOKORO_STYLE_DIM) or arr.shape == (KOKORO_STYLE_DIM,):
        row = arr.reshape(1, 1, KOKORO_STYLE_DIM)
        return np.repeat(row, KOKORO_STYLE_LEN, axis=0)
    raise ValueError(
        f"Unsupported Kokoro voice tensor shape {arr.shape} in {source.name}; "
        f"expected ({KOKORO_STYLE_LEN}, 1, {KOKORO_STYLE_DIM}) or ({KOKORO_STYLE_LEN}, {KOKORO_STYLE_DIM})."
    )


def load_custom_voice_tensor(path: Path) -> np.ndarray:
    """Safely load a custom Kokoro voice tensor (`.npy`, `.npz`, or zip `.pt`) with ZERO pickle execution."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        return _normalize_voice_shape(arr, path)

    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                return _normalize_voice_shape(data[key], path)
        raise ValueError(f"Empty .npz voice archive: {path.name}")

    if suffix == ".pt":
        # PyTorch >= 1.6 `.pt` tensor files are standard zip archives with raw byte storage under `*/data/*`.
        # Reading raw storage directly avoids `pickle.load` completely (safe on community voicepacks).
        expected_f32 = KOKORO_STYLE_LEN * KOKORO_STYLE_DIM * 4
        expected_f16 = KOKORO_STYLE_LEN * KOKORO_STYLE_DIM * 2
        if not zipfile.is_zipfile(path):
            raise ValueError(
                f"{path.name} is not a modern PyTorch zip archive; convert it to .npy instead of loading legacy pickle."
            )
        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                if "/data/" not in info.filename and not info.filename.startswith("data/"):
                    continue
                if info.file_size == expected_f32:
                    raw = zf.read(info.filename)
                    return np.frombuffer(raw, dtype="<f4").reshape(KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM).copy()
                if info.file_size == expected_f16:
                    raw = zf.read(info.filename)
                    return (
                        np.frombuffer(raw, dtype="<f2")
                        .astype(np.float32)
                        .reshape(KOKORO_STYLE_LEN, 1, KOKORO_STYLE_DIM)
                        .copy()
                    )
        raise ValueError(
            f"No ({KOKORO_STYLE_LEN}, 1, {KOKORO_STYLE_DIM}) raw float32/float16 tensor found in {path.name}."
        )

    raise ValueError(f"Unsupported custom voice format '{suffix}' (use .npy, .npz, or zip .pt).")
