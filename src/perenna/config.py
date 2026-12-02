"""Runtime configuration, cache layout, voice catalogs, semantic triggers, and mood presets."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SAMPLE_RATE = 24000
DEFAULT_SPEECH_SPEED = 1.0
DEFAULT_QWEN_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"


@dataclass(frozen=True, slots=True)
class PresetSpec:
    """Named CLI workflow preset mapping to clean RenderConfig defaults."""

    name: str
    summary: str
    example: str
    settings: dict[str, Any]


PRESETS: dict[str, PresetSpec] = {
    "interview": PresetSpec(
        name="interview",
        summary="Two-voice Q&A interview prep with dynamic answer pacing and chime.",
        example="perenna prep.md --preset interview --watch",
        settings={
            "mode": "qa",
            "spoken_only": True,
            "dynamic": True,
            "chime": True,
            "flow": True,
            "speed": 1.0,
        },
    ),
    "drill": PresetSpec(
        name="drill",
        summary="Active-recall Q&A drill with 4s think pause after every question.",
        example="perenna prep.md --preset drill",
        settings={
            "mode": "qa",
            "spoken_only": True,
            "recall": True,
            "dynamic": True,
            "chime": True,
            "flow": True,
            "speed": 1.0,
        },
    ),
    "novel": PresetSpec(
        name="novel",
        summary="Long-form audiobook narration with subtle quoted-dialogue contrast.",
        example="perenna book.epub --preset novel",
        settings={
            "mode": "narrator",
            "voice": "af_heart",
            "mood": "story",
            "dialogue_contrast": True,
            "flow": True,
            "speed": 0.98,
        },
    ),
    "voiceover": PresetSpec(
        name="voiceover",
        summary="Crisp, punchy narration for product demos, walkthroughs, and scripts.",
        example="perenna script.md --preset voiceover",
        settings={
            "mode": "narrator",
            "voice": "am_michael@0.4*af_heart",
            "mood": "punchy",
            "flow": True,
            "speed": 1.03,
        },
    ),
    "paper": PresetSpec(
        name="paper",
        summary="Technical PDF/EPUB/docs reader with clear studio cadence and acronym expansion.",
        example="perenna paper.pdf --preset paper",
        settings={
            "mode": "narrator",
            "voice": "bf_emma",
            "mood": "grounded",
            "normalize_tech": True,
            "flow": True,
            "speed": 0.99,
        },
    ),
}

# Clean fallback map when an inline `<!-- engine: qwen | voice: Ryan -->` directive
# falls back to Kokoro on a CPU-only / non-Qwen machine.
QWEN_TO_KOKORO_FALLBACK: dict[str, str] = {
    "ryan": "am_michael",
    "aiden": "bm_george",
    "serena": "af_heart",
    "vivian": "bf_emma",
    "dylan": "am_puck",
    "eric": "am_eric",
    "uncle_fu": "am_fenrir",
    "ono_anna": "af_aoede",
    "sohee": "af_bella",
}


@dataclass(frozen=True, slots=True)
class VoiceSpec:
    """Metadata describing a built-in voice."""

    voice_id: str
    accent: str
    gender: str  # "male" | "female"
    summary: str
    curated: bool = False
    grade: str = ""  # Upstream Kokoro-82M VOICES.md grade ("A", "A-", "B-", "C+", ...)


@dataclass(frozen=True, slots=True)
class MoodProfile:
    """Cross-engine delivery profile for a named mood."""

    name: str
    aliases: tuple[str, ...]
    description: str
    qwen_instruct: str
    kokoro_speed_mult: float = 1.0
    kokoro_male_blend: str | None = None
    kokoro_female_blend: str | None = None
    kokoro_fallback_blend: str | None = None
    kokoro_blend_weight: float = 0.0
    kokoro_lock_register: bool = True
    gain_db: float = 0.0
    pause_delta_ms: int = 0


# Curated + complete English Kokoro-82M v1.0 catalog (28 English voices, upstream grades).
KOKORO_ENGLISH_VOICES: tuple[VoiceSpec, ...] = (
    VoiceSpec("am_michael", "US", "male", "calm, steady narrator (default candidate/male)", curated=True, grade="C+"),
    VoiceSpec("bm_george", "UK", "male", "crisp, deliberate cadence (default interviewer/uk-male)", curated=True, grade="C"),
    VoiceSpec("af_heart", "US", "female", "warm, expressive natural phrasing (default female)", curated=True, grade="A"),
    VoiceSpec("bf_emma", "UK", "female", "clean, composed studio delivery (default uk-female)", curated=True, grade="B-"),
    VoiceSpec("am_fenrir", "US", "male", "deeper resonant tone", curated=True, grade="C+"),
    VoiceSpec("am_puck", "US", "male", "bright, lively male delivery", curated=True, grade="C+"),
    VoiceSpec("af_bella", "US", "female", "warm conversational storytelling tone", curated=True, grade="A-"),
    VoiceSpec("af_nicole", "US", "female", "soft, intimate whispered quality", curated=True, grade="B-"),
    VoiceSpec("af_aoede", "US", "female", "melodic, calm American female", curated=True, grade="C+"),
    VoiceSpec("bm_fable", "UK", "male", "expressive storyteller British male", curated=True, grade="C"),
    VoiceSpec("am_adam", "US", "male", "direct newsroom read (low-data timbre)", grade="F+"),
    VoiceSpec("am_liam", "US", "male", "relaxed conversational American male", grade="D"),
    VoiceSpec("am_echo", "US", "male", "softer, understated male tone", grade="D"),
    VoiceSpec("am_eric", "US", "male", "energetic, forward-leaning male", grade="D"),
    VoiceSpec("am_onyx", "US", "male", "low, weighty baritone", grade="D"),
    VoiceSpec("am_santa", "US", "male", "booming theatrical character voice", grade="D-"),
    VoiceSpec("bm_daniel", "UK", "male", "even, smooth British male", grade="D"),
    VoiceSpec("bm_lewis", "UK", "male", "formal, measured British male", grade="D+"),
    VoiceSpec("af_alloy", "US", "female", "neutral, clear American female", grade="C"),
    VoiceSpec("af_jessica", "US", "female", "upbeat, bright American female", grade="D"),
    VoiceSpec("af_kore", "US", "female", "assertive, crisp American female", grade="C+"),
    VoiceSpec("af_nova", "US", "female", "modern, punchy American female", grade="C"),
    VoiceSpec("af_river", "US", "female", "smooth, reflective tone", grade="D"),
    VoiceSpec("af_sarah", "US", "female", "friendly, clear narration", grade="C+"),
    VoiceSpec("af_sky", "US", "female", "crisp, agile pace", grade="C-"),
    VoiceSpec("bf_alice", "UK", "female", "sharp, articulate British delivery", grade="D"),
    VoiceSpec("bf_isabella", "UK", "female", "warm British female", grade="C"),
    VoiceSpec("bf_lily", "UK", "female", "light, crisp British female", grade="D"),
)

QWEN_VOICE_CATALOG: tuple[VoiceSpec, ...] = (
    VoiceSpec("Ryan", "EN", "male", "native English steady male (default candidate/male)", curated=True, grade="Native"),
    VoiceSpec("Aiden", "EN", "male", "native American English crisp male (default interviewer)", curated=True, grade="Native"),
    VoiceSpec("Serena", "ZH->EN", "female", "warm, gentle cross-lingual female (default female)", curated=True, grade="Cross"),
    VoiceSpec("Vivian", "ZH->EN", "female", "bright, sharp cross-lingual female (default uk-female)", curated=True, grade="Cross"),
    VoiceSpec("Dylan", "ZH->EN", "male", "casual cross-lingual male", curated=True, grade="Cross"),
    VoiceSpec("Eric", "ZH->EN", "male", "firm cross-lingual male", curated=True, grade="Cross"),
    VoiceSpec("Uncle_Fu", "ZH->EN", "male", "deep seasoned cross-lingual baritone", curated=False, grade="Cross"),
    VoiceSpec("Ono_Anna", "JA->EN", "female", "light expressive cross-lingual female", curated=False, grade="Cross"),
    VoiceSpec("Sohee", "KO->EN", "female", "warm gentle cross-lingual female", curated=False, grade="Cross"),
)

QWEN_BUILTIN_SPEAKERS: tuple[str, ...] = tuple(v.voice_id for v in QWEN_VOICE_CATALOG)

KOKORO_RECOMMENDED_VOICES: tuple[tuple[str, str], ...] = tuple(
    (v.voice_id, f"{v.accent} {v.gender}, {v.summary}") for v in KOKORO_ENGLISH_VOICES if v.curated
)

KOKORO_ROLE_VOICES: dict[str, str] = {
    "narrator": "am_michael",
    "interviewer": "bm_george",
    "candidate": "am_michael",
    "question": "bm_george",
    "answer": "am_michael",
    "q": "bm_george",
    "a": "am_michael",
    # Semantic voice triggers
    "male": "am_michael",
    "us-male": "am_michael",
    "female": "af_heart",
    "us-female": "af_heart",
    "uk-male": "bm_george",
    "british-male": "bm_george",
    "uk-female": "bf_emma",
    "british-female": "bf_emma",
    "deep-male": "am_fenrir",
    "warm-female": "af_bella",
    "crisp-female": "af_sky",
    # Split-half timbre@prosody flow presets (register-locked SLERP by default; use @~ to shift pitch)
    "male-flow": "am_michael@0.4*af_heart",
    "deep-flow": "am_fenrir@0.4*af_heart",
    "uk-male-flow": "bm_george@0.38*bf_emma",
    "female-studio": "af_heart@0.4*bf_emma",
}

QWEN_ROLE_VOICES: dict[str, str] = {
    "narrator": "Ryan",
    "interviewer": "Aiden",
    "candidate": "Ryan",
    "question": "Aiden",
    "answer": "Ryan",
    "q": "Aiden",
    "a": "Ryan",
    # Semantic voice triggers
    "male": "Ryan",
    "us-male": "Ryan",
    "female": "Serena",
    "us-female": "Serena",
    "uk-male": "Aiden",
    "british-male": "Aiden",
    "uk-female": "Vivian",
    "british-female": "Vivian",
    "deep-male": "Uncle_Fu",
    "warm-female": "Serena",
    "crisp-female": "Vivian",
    "male-flow": "Ryan",
    "deep-flow": "Uncle_Fu",
    "uk-male-flow": "Aiden",
    "female-studio": "Vivian",
}

SEMANTIC_VOICE_ALIASES: tuple[str, ...] = (
    "male",
    "female",
    "us-male",
    "us-female",
    "uk-male",
    "uk-female",
    "deep-male",
    "warm-female",
    "crisp-female",
    "male-flow",
    "deep-flow",
    "uk-male-flow",
    "female-studio",
)

# Strictly top-tier (A / A- / B- / C+) prosody donors only (zero D/F+ quality drag).
# [:128] timbre stays 100% locked while [128:] prosody shifts via norm-preserving SLERP.
# Fallback donors prevent self-partner no-ops; expressive questioning/energetic moods unlock natural F0 lift.
MOOD_PROFILES: tuple[MoodProfile, ...] = (
    MoodProfile(
        name="neutral",
        aliases=("plain", "flat", "off"),
        description="pure unmodified base voice (disables mood shaping)",
        qwen_instruct="",
        kokoro_speed_mult=1.0,
        kokoro_blend_weight=0.0,
        kokoro_lock_register=True,
        gain_db=0.0,
        pause_delta_ms=0,
    ),
    MoodProfile(
        name="curious",
        aliases=("probing", "inquisitive", "question"),
        description="engaged questioning cadence with warm upward lift",
        qwen_instruct="Ask in an inquisitive, engaged, warm tone with crisp articulation and a natural questioning lift",
        kokoro_speed_mult=1.02,
        kokoro_male_blend="af_heart",
        kokoro_female_blend="af_bella",
        kokoro_fallback_blend="af_heart",
        kokoro_blend_weight=0.32,
        kokoro_lock_register=False,
        gain_db=0.4,
        pause_delta_ms=0,
    ),
    MoodProfile(
        name="grounded",
        aliases=("calm", "confident", "steady"),
        description="calm, assured, measured explanation",
        qwen_instruct="Speak in a calm, grounded, confident conversational tone with steady pacing",
        kokoro_speed_mult=0.99,
        kokoro_male_blend="am_michael",
        kokoro_female_blend="af_heart",
        kokoro_fallback_blend="af_aoede",
        kokoro_blend_weight=0.22,
        kokoro_lock_register=True,
        gain_db=0.0,
        pause_delta_ms=20,
    ),
    MoodProfile(
        name="punchy",
        aliases=("sharp", "direct", "crisp"),
        description="tight, direct, high-clarity delivery on key takeaways",
        qwen_instruct="Speak with sharp, punchy, direct energy and crisp emphasis on key points",
        kokoro_speed_mult=1.05,
        kokoro_male_blend="am_puck",
        kokoro_female_blend="af_kore",
        kokoro_fallback_blend="af_bella",
        kokoro_blend_weight=0.28,
        kokoro_lock_register=True,
        gain_db=0.7,
        pause_delta_ms=-45,
    ),
    MoodProfile(
        name="story",
        aliases=("warm", "conversational", "narrative"),
        description="relaxed storytelling rhythm, warmer vocal color",
        qwen_instruct="Speak warmly like sharing a real experience with a colleague, relaxed and natural",
        kokoro_speed_mult=0.97,
        kokoro_male_blend="af_bella",
        kokoro_female_blend="af_bella",
        kokoro_fallback_blend="af_heart",
        kokoro_blend_weight=0.30,
        kokoro_lock_register=True,
        gain_db=0.0,
        pause_delta_ms=40,
    ),
    MoodProfile(
        name="deadpan",
        aliases=("dry", "understated"),
        description="dry, unhurried, matter-of-fact delivery",
        qwen_instruct="Speak in a dry, deadpan, matter-of-fact tone with steady unhurried cadence",
        kokoro_speed_mult=0.96,
        kokoro_male_blend="am_fenrir",
        kokoro_female_blend="af_aoede",
        kokoro_fallback_blend="af_kore",
        kokoro_blend_weight=0.26,
        kokoro_lock_register=True,
        gain_db=-0.3,
        pause_delta_ms=60,
    ),
    MoodProfile(
        name="skeptical",
        aliases=("pushback", "tough", "grilling"),
        description="probing pushback tone for tough follow-up questions",
        qwen_instruct="Speak in a probing, slightly skeptical tone, pressing for concrete proof",
        kokoro_speed_mult=0.98,
        kokoro_male_blend="am_fenrir",
        kokoro_female_blend="af_kore",
        kokoro_fallback_blend="af_aoede",
        kokoro_blend_weight=0.28,
        kokoro_lock_register=True,
        gain_db=0.2,
        pause_delta_ms=50,
    ),
    MoodProfile(
        name="excited",
        aliases=("enthusiastic", "energetic", "bright"),
        description="bright, upbeat energy with lively forward rhythm",
        qwen_instruct="Speak with genuine enthusiasm, bright energy, and lively forward rhythm",
        kokoro_speed_mult=1.06,
        kokoro_male_blend="am_puck",
        kokoro_female_blend="af_bella",
        kokoro_fallback_blend="af_heart",
        kokoro_blend_weight=0.34,
        kokoro_lock_register=False,
        gain_db=0.9,
        pause_delta_ms=-40,
    ),
    MoodProfile(
        name="urgent",
        aliases=("intense", "high-stakes"),
        description="focused urgency and tighter cadence for critical moments",
        qwen_instruct="Speak with focused urgency and tighter pacing, conveying high stakes",
        kokoro_speed_mult=1.07,
        kokoro_male_blend="am_puck",
        kokoro_female_blend="af_kore",
        kokoro_fallback_blend="af_heart",
        kokoro_blend_weight=0.30,
        kokoro_lock_register=False,
        gain_db=0.8,
        pause_delta_ms=-60,
    ),
    MoodProfile(
        name="hushed",
        aliases=("quiet", "reflective", "aside"),
        description="softer, reflective, intimate aside",
        qwen_instruct="Speak softly and reflectively, slightly slower, as if sharing a candid aside",
        kokoro_speed_mult=0.95,
        kokoro_male_blend="af_nicole",
        kokoro_female_blend="af_nicole",
        kokoro_fallback_blend="af_aoede",
        kokoro_blend_weight=0.32,
        kokoro_lock_register=True,
        gain_db=-2.0,
        pause_delta_ms=80,
    ),
)

DYNAMIC_ANSWER_MOODS: tuple[str, ...] = ("grounded", "story", "punchy", "deadpan")

_MOOD_LOOKUP: dict[str, MoodProfile] = {}
for _profile in MOOD_PROFILES:
    _MOOD_LOOKUP[_profile.name] = _profile
    for _alias in _profile.aliases:
        _MOOD_LOOKUP[_alias] = _profile


def resolve_mood(name: str | None) -> MoodProfile | None:
    """Resolve a canonical mood or alias string into its MoodProfile."""
    if not name:
        return None
    return _MOOD_LOOKUP.get(name.strip().lower())


_KOKORO_GRADE_LOOKUP: dict[str, str] = {v.voice_id: v.grade for v in KOKORO_ENGLISH_VOICES}
_TOP_TIER_KOKORO_GRADES = frozenset({"A", "A-", "B+", "B", "B-"})


# Voices whose raw acoustic signature (e.g. am_onyx sub-bass gravel) is best preserved untouched by auto --flow;
# explicit `am_onyx@0.28*af_heart` or `am_onyx@~0.3*af_heart` grafts still work whenever requested.
_FLOW_PRESERVED_CHARACTER_VOICES = frozenset({"am_onyx"})

_CHARACTER_FLOW_OVERRIDES: dict[str, str] = {
    # Distinctive low/character voices keep >=70% of their raw acoustic predictor so vocal grit stays intact.
    "am_santa": "0.25*af_heart",
    "bm_lewis": "0.3*bf_emma",
}


def apply_flow_graft(voice_spec: str, *, shift_pitch: bool = False) -> str:
    """Auto-apply a character-safe, register-locked SLERP prosody graft to lower-tier Kokoro voices.

    Because `@` grafts use orthogonal-slice SLERP in `[128:]` (zero norm collapse and exact OG
    pitch-register preservation), conservative weights lift natural cadence cleanly without erasing
    distinctive vocal grit:
    - `am_onyx` stays 100% raw by default (preserving signature ~86 Hz gravel; explicit `@`/`@~` still works).
    - Distinctive character voices (`am_santa`, `bm_lewis`) -> `@0.25-0.30*...` (grit preserved).
    - US male `C+/C/C-` -> `@0.4*af_heart`; US male `D/F+` -> `@0.45*af_heart`.
    - UK male `C/D` -> `@0.35*bf_emma+0.12*af_heart`.
    - US female `C+/C/C-` -> `@0.42*af_heart`; US female `D/F+` -> `@0.5*af_heart`.
    - UK female `C/D` -> `@0.35*bf_emma+0.15*af_heart`.
    - When `shift_pitch=True`, emits `@~` instead so donor pitch blends freely for voice discovery.
    - Always leaves explicit `@`/`@~`/`@=` grafts, `+` blends, and top-tier (`A`/`A-`/`B-`) voices untouched.
    """
    spec = voice_spec.strip()
    if not spec or "@" in spec or "+" in spec:
        return spec
    low = spec.lower()
    if low in _FLOW_PRESERVED_CHARACTER_VOICES:
        return spec
    grade = _KOKORO_GRADE_LOOKUP.get(low, "")
    if not grade or grade in _TOP_TIER_KOKORO_GRADES:
        return spec
    op = "@~" if shift_pitch else "@"
    if low in _CHARACTER_FLOW_OVERRIDES:
        return f"{low}{op}{_CHARACTER_FLOW_OVERRIDES[low]}"
    if low.startswith("bm_"):
        return f"{low}{op}0.35*bf_emma+0.12*af_heart"
    if low.startswith("bf_"):
        return f"{low}{op}0.35*bf_emma+0.15*af_heart"
    if low.startswith("am_"):
        weight = "0.45" if grade.startswith(("D", "F")) else "0.4"
        return f"{low}{op}{weight}*af_heart"
    if low.startswith("af_"):
        weight = "0.5" if grade.startswith(("D", "F")) else "0.42"
        return f"{low}{op}{weight}*af_heart"
    return spec


def infer_voice_gender(voice_name: str) -> str:
    """Infer 'female' or 'male' from a Kokoro/Qwen voice ID, blend, graft, or alias."""
    # For `timbre@prosody` grafts or `w*a+w*b` blends, gender belongs to the lead timbre voice.
    lead = voice_name.split("@", 1)[0].split("+", 1)[0]
    if "*" in lead:
        lead = lead.split("*", 1)[1]
    low = lead.strip().lower()
    if "female" in low:
        return "female"
    if "male" in low:
        return "male"
    if len(low) >= 3 and low[1] == "f" and low[2] == "_":
        return "female"
    if len(low) >= 3 and low[1] == "m" and low[2] == "_":
        return "male"
    for spec in QWEN_VOICE_CATALOG:
        if spec.voice_id.lower() == low:
            return spec.gender
    return "male"


def resolve_cache_dir(explicit: Path | None = None) -> Path:
    """Resolve the Perenna cache root without hardcoding host-specific paths."""
    if explicit is not None:
        return explicit.expanduser().resolve()
    env_dir = os.environ.get("PERENNA_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".cache" / "perenna").resolve()


def resolve_qwen_python(explicit: Path | None = None) -> Path | None:
    """Locate an isolated Qwen3-TTS Python interpreter if configured."""
    if explicit is not None:
        p = explicit.expanduser().resolve()
        return p if p.exists() else None

    env_py = os.environ.get("PERENNA_QWEN_PYTHON", "").strip()
    if env_py:
        p = Path(env_py).expanduser().resolve()
        if p.exists():
            return p

    repo_root = Path(__file__).resolve().parents[2]
    cache_root = resolve_cache_dir()
    for base in (repo_root, cache_root):
        for candidate in (
            base / ".venv-qwen" / "Scripts" / "python.exe",
            base / ".venv-qwen" / "bin" / "python",
        ):
            if candidate.exists():
                return candidate
    return None


def resolve_cuda_lib_dirs(qwen_python: Path | None = None) -> list[Path]:
    """Discover local CUDA 12 / cuDNN 9 shared-library directories without hardcoding host paths."""
    import sys

    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        try:
            resolved = path.expanduser().resolve()
        except OSError:
            return
        if resolved.exists() and resolved.is_dir() and resolved not in seen:
            seen.add(resolved)
            candidates.append(resolved)

    env_dir = os.environ.get("PERENNA_CUDA_LIB_DIR", "").strip()
    if env_dir:
        for raw in env_dir.split(os.pathsep):
            if raw.strip():
                _add(Path(raw.strip()))

    # Reuse PyTorch's bundled CUDA/cuDNN libs inside `.venv-qwen` if available.
    if qwen_python is not None and qwen_python.exists():
        venv_root = qwen_python.parent.parent
        _add(venv_root / "Lib" / "site-packages" / "torch" / "lib")
        for lib_dir in venv_root.glob("lib/python*/site-packages/torch/lib"):
            _add(lib_dir)

    # Discover pip-installed `nvidia-*-cu12` runtime wheels in the active Python environment.
    active_venv = Path(sys.prefix)
    for site_root in (
        active_venv / "Lib" / "site-packages" / "nvidia",
        *active_venv.glob("lib/python*/site-packages/nvidia"),
    ):
        if site_root.exists():
            for sub in ("bin", "lib"):
                for pkg_dir in site_root.glob(f"*/{sub}"):
                    _add(pkg_dir)

    # Also check active venv's own torch/lib if PyTorch is installed directly.
    _add(active_venv / "Lib" / "site-packages" / "torch" / "lib")
    for lib_dir in active_venv.glob("lib/python*/site-packages/torch/lib"):
        _add(lib_dir)

    # System CUDA Toolkit fallback.
    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        cuda_root = os.environ.get(env_key, "").strip()
        if cuda_root:
            _add(Path(cuda_root) / "bin")
            _add(Path(cuda_root) / "lib64")

    # Keep only directories that actually contain CUDA/cuDNN shared libraries.
    marker_patterns = ("*cudart*", "*cublas*", "*cudnn*")
    verified: list[Path] = []
    for directory in candidates:
        if any(any(directory.glob(pat)) for pat in marker_patterns):
            verified.append(directory)
    return verified


def configure_ml_env(cache_dir: Path) -> dict[str, str]:
    """Direct HuggingFace and PyTorch caches into `cache_dir` before ML imports."""
    hf_dir = cache_dir / "hf"
    torch_dir = cache_dir / "torch"
    hf_dir.mkdir(parents=True, exist_ok=True)
    torch_dir.mkdir(parents=True, exist_ok=True)

    env_updates = {
        "HF_HOME": str(hf_dir),
        "HUGGINGFACE_HUB_CACHE": str(hf_dir / "hub"),
        "TORCH_HOME": str(torch_dir),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }
    for key, value in env_updates.items():
        os.environ.setdefault(key, value)
    return env_updates


@dataclass(slots=True)
class CadenceConfig:
    """Pause timings (milliseconds) and playback rhythm."""

    question_pause_ms: int = 1200
    section_pause_ms: int = 2200
    paragraph_pause_ms: int = 520
    sentence_pause_ms: int = 180
    chime: bool = False

    @classmethod
    def from_flags(cls, *, recall: bool = False, chime: bool = False) -> CadenceConfig:
        if recall:
            return cls(
                question_pause_ms=4000,
                section_pause_ms=2500,
                paragraph_pause_ms=520,
                sentence_pause_ms=180,
                chime=chime,
            )
        return cls(chime=chime)


@dataclass(slots=True)
class RenderConfig:
    """Complete configuration for a Perenna synthesis run."""

    engine: str = "kokoro"
    device: str = "auto"  # "auto" | "gpu" | "cpu"
    mode: str = "auto"  # "auto" | "qa" | "narrator"
    spoken_only: bool = False
    voice: str | None = None
    q_voice: str | None = None
    a_voice: str | None = None
    speed: float = DEFAULT_SPEECH_SPEED
    tone: str = ""
    mood: str = ""
    language: str = "English"
    recall: bool = False
    chime: bool = False
    dynamic: bool = False
    auto_contrast: bool = True
    blend_moods: bool = True
    flow: bool = True
    shift_pitch: bool = False
    master: bool = True
    normalize_tech: bool = True
    dialogue_contrast: bool = False
    strict_engine: bool = False
    strict_voices: bool = False
    cast: dict[str, str] = field(default_factory=dict)
    personas: dict[str, Any] = field(default_factory=dict)
    pronounce: dict[str, str] = field(default_factory=dict)
    split: bool = False
    bitrate: str = "192k"
    sample_rate: int = DEFAULT_SAMPLE_RATE
    max_chunk_chars: int = 320
    cache_dir: Path = field(default_factory=resolve_cache_dir)
    qwen_model_id: str = DEFAULT_QWEN_MODEL
    qwen_python: Path | None = field(default_factory=resolve_qwen_python)
    use_cache: bool = True
    workers: int = 0  # 0 = auto (1 for tiny/cached renders, 2..4 CPU / 2 CUDA for batch Kokoro)

    @property
    def cadence(self) -> CadenceConfig:
        return CadenceConfig.from_flags(recall=self.recall, chime=self.chime)

    def resolve_persona(self, role: str, voice_override: str | None = None) -> Any | None:
        """Return matching saved PersonaSpec if `voice_override`, `cast`, or role points to one."""
        if not self.personas:
            return None
        p_map = {k.strip().lower(): v for k, v in self.personas.items() if k.strip()}
        cast_lower = {k.strip().lower(): v.strip() for k, v in self.cast.items() if k.strip() and v.strip()}

        candidates: list[str] = []
        if voice_override and voice_override.strip():
            raw = voice_override.strip().lower()
            candidates.append(raw)
            if raw in cast_lower:
                candidates.append(cast_lower[raw].lower())
        else:
            r = role.strip().lower()
            if r in ("interviewer", "question", "q") and self.q_voice:
                candidates.append(self.q_voice.strip().lower())
            elif r in ("candidate", "answer", "a") and self.a_voice:
                candidates.append(self.a_voice.strip().lower())
            elif r in cast_lower:
                candidates.append(cast_lower[r].lower())
            elif self.voice:
                candidates.append(self.voice.strip().lower())
                if self.voice.strip().lower() in cast_lower:
                    candidates.append(cast_lower[self.voice.strip().lower()].lower())

        for key in candidates:
            if key in p_map:
                return p_map[key]
        return None

    def _persona_to_voice(self, spec: Any, eng: str) -> str:
        voice_expr = str(getattr(spec, "voice", spec)).strip()
        if eng == "qwen":
            qwen_v = str(getattr(spec, "qwen_voice", "") or "").strip()
            if qwen_v:
                return qwen_v
            return "Serena" if infer_voice_gender(voice_expr) == "female" else "Ryan"
        return voice_expr

    def resolve_voice(self, engine: str, role: str, voice_override: str | None = None) -> str:
        """Resolve saved personas, frontmatter cast, logical role, semantic trigger, or raw voice ID."""
        eng = engine.lower()
        table = QWEN_ROLE_VOICES if eng == "qwen" else KOKORO_ROLE_VOICES
        cast_lower = {k.strip().lower(): v.strip() for k, v in self.cast.items() if k.strip() and v.strip()}
        p_map = {k.strip().lower(): v for k, v in self.personas.items() if k.strip()}

        def _expand(spec: str) -> str:
            key = spec.strip().lower()
            if key in p_map:
                return self._persona_to_voice(p_map[key], eng)
            return table.get(key, spec.strip())

        if voice_override:
            cand = voice_override.strip()
            key = cand.lower()
            if key in cast_lower:
                resolved = _expand(cast_lower[key])
            elif key in p_map:
                resolved = self._persona_to_voice(p_map[key], eng)
            elif key in ("interviewer", "question", "q", "candidate", "answer", "a", "narrator"):
                resolved = self._resolve_role_with_overrides(eng, key, table, cast_lower, _expand)
            elif key in table:
                resolved = table[key]
            elif eng == "kokoro" and key in QWEN_TO_KOKORO_FALLBACK:
                resolved = QWEN_TO_KOKORO_FALLBACK[key]
            else:
                resolved = cand
        else:
            resolved = self._resolve_role_with_overrides(eng, role.lower(), table, cast_lower, _expand)

        if eng == "kokoro":
            if resolved.lower() in QWEN_TO_KOKORO_FALLBACK:
                resolved = QWEN_TO_KOKORO_FALLBACK[resolved.lower()]
            if self.flow:
                return apply_flow_graft(resolved, shift_pitch=self.shift_pitch)
        return resolved

    def _resolve_role_with_overrides(
        self,
        engine: str,
        role: str,
        table: dict[str, str],
        cast_lower: dict[str, str],
        expand_fn,
    ) -> str:
        if role in ("interviewer", "question", "q"):
            if self.q_voice:
                return expand_fn(self.q_voice)
            if "interviewer" in cast_lower:
                return expand_fn(cast_lower["interviewer"])
            return table["interviewer"]
        if role in ("candidate", "answer", "a"):
            if self.a_voice:
                return expand_fn(self.a_voice)
            if "candidate" in cast_lower:
                return expand_fn(cast_lower["candidate"])
            if self.voice:
                return expand_fn(self.voice)
            return table["candidate"]
        if role in cast_lower:
            return expand_fn(cast_lower[role])
        if self.voice:
            return expand_fn(self.voice)
        return table.get(role, table["narrator"])
