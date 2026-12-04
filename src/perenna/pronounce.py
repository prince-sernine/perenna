"""Tech-aware speech normalizer and custom pronunciation override dictionary."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

# High-confidence tech terms that espeak-ng commonly mangles.
DEFAULT_TECH_PRONUNCIATIONS: dict[str, str] = {
    "kubectl": "kube control",
    "k8s": "kubernetes",
    "nginx": "engine x",
    "SQLite": "sequel lite",
    "MySQL": "my sequel",
    "PostgreSQL": "postgres Q L",
    "GraphQL": "graph Q L",
    "gRPC": "G R P C",
    "JSONL": "json lines",
    "PyTorch": "pie torch",
    "PyMuPDF": "pie mew P D F",
    "ffmpeg": "F F mpeg",
    "FastAPI": "fast A P I",
    "OAuth": "oh auth",
    "NVMe": "N V M E",
    "Pub/Sub": "pub sub",
    "CI/CD": "C I C D",
    "A/B": "[A B](/ˌeɪ bˈiː/)",
    "I/O": "[I O](/ˌaɪ ˈoʊ/)",
    "TCP/IP": "T C P I P",
    "and/or": "and or",
    "24/7": "twenty-four seven",
    "BigQuery": "big query",
    "CloudSQL": "cloud sequel",
    "Dataflow": "data flow",
    "ONNX": "onnix",
    "PyPI": "pie P I",
    "uvx": "U V X",
    "Node.js": "node J S",
    "Next.js": "next J S",
    "Win32": "win thirty-two",
    "UTF-8": "U T F 8",
    "ID3": "I D 3",
    "MP3": "M P 3",
    "CLI": "C L I",
    "LLM": "L L M",
    "VRAM": "V ram",
    "CUDA": "kooda",
}

_CURRENCY_SCALE_RE = re.compile(
    r"(?<!\w)\$([0-9]+(?:\.[0-9]+)?)\s*([kKmMbB])\b"
)
_CURRENCY_PLAIN_RE = re.compile(
    r"(?<!\w)\$([0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)\b"
)
_VERSION_RE = re.compile(r"(?<!\w)v(\d+\.\d+(?:\.\d+)?)\b")
_YEAR_RANGE_RE = re.compile(r"(?<![.\d$#-])\b(19[0-9]\d|20[0-2]\d)\s*[-\u2013\u2014]\s*(19[0-9]\d|20[0-2]\d)\b(?![.\d-])")
_DECADE_RE = re.compile(r"(?<![.\d$#-])\b(19|20)([0-9])0s\b")
_YEAR_RE = re.compile(
    r"(?<![.\d$#-])\b(19[0-9]\d|20[0-2]\d)\b(?!\.\d)(?!-)(?!\s*(?:dollars?|milliseconds?|ms|mb|gb|tb|kb|hz|khz|mhz|ghz|px|em|rem|%|bytes?|items?|users?|lines?)\b)",
    re.IGNORECASE,
)
_MS_UNIT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*ms\b", re.IGNORECASE)
_DEC_SEC_UNIT_RE = re.compile(r"\b(\d+\.\d+)\s*s\b")
_EXISTING_IPA_RE = re.compile(r"\[[^\[\]\n]+?\]\(\s*/[^/\n]+/\s*\)")
_PARTIAL_IPA_RE = re.compile(r"(?<!\w)(?<!:)/([^/\n]+)/")
_DECADE_WORDS: dict[str, str] = {
    "0": "hundreds",
    "1": "tens",
    "2": "twenties",
    "3": "thirties",
    "4": "forties",
    "5": "fifties",
    "6": "sixties",
    "7": "seventies",
    "8": "eighties",
    "9": "nineties",
}

# Unambiguous months expand `<Month> <1..31>` anywhere; `March`/`May` require punctuation or a 4-digit year
# so verbs like "May 2 people enter?" stay untouched.
_MONTH_DAY_UNAMBIG_RE = re.compile(
    r"\b(January|February|April|June|July|August|September|October|November|December)\s+([1-9]|[12]\d|3[01])(?=\s*[,.;:!?]|\s+(?:1[6-9]\d\d|20\d\d)\b|\s|$)(?!\s*(?:st|nd|rd|th)\b)"
)
_MONTH_DAY_STRICT_RE = re.compile(
    r"\b(March|May)\s+([1-9]|[12]\d|3[01])(?=\s*[,.;:!?]|\s+(?:1[6-9]\d\d|20\d\d)\b)(?!\s*(?:st|nd|rd|th)\b)"
)

_ORDINALS: dict[int, str] = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth",
    16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth", 20: "twentieth",
    21: "twenty-first", 22: "twenty-second", 23: "twenty-third", 24: "twenty-fourth",
    25: "twenty-fifth", 26: "twenty-sixth", 27: "twenty-seventh", 28: "twenty-eighth",
    29: "twenty-ninth", 30: "thirtieth", 31: "thirty-first",
}

_SCALE_WORDS = {
    "k": "thousand",
    "m": "million",
    "b": "billion",
}


def load_global_pronunciations(cache_dir: Path | None = None) -> dict[str, str]:
    """Load optional user-global pronunciation overrides from `~/.config/perenna/pronounce.yml` or `<cache>/pronounce.yml`."""
    merged: dict[str, str] = {}
    candidates = [Path.home() / ".config" / "perenna" / "pronounce.yml"]
    if cache_dir is not None:
        candidates.append(cache_dir / "pronounce.yml")

    for path in candidates:
        if not path.exists() or not path.is_file():
            continue
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                for k, v in data.items():
                    if k and v:
                        merged[str(k).strip()] = str(v).strip()
        except Exception:
            pass
    return merged


def _expand_pronounce_value(term: str, value: str) -> str:
    """Convert whole-value `/IPA/` or inline partial `/IPA/` fragments into `[term](/IPA/)` syntax."""
    vs = value.strip()
    if len(vs) >= 3 and vs.startswith("/") and vs.endswith("/") and vs.count("/") == 2:
        return f"[{term}]({vs})"
    if "/" in vs and "://" not in vs:
        return _PARTIAL_IPA_RE.sub(lambda m: f"[{term}](/{m.group(1).strip()}/)", vs)
    return vs


def normalize_for_speech(
    text: str,
    *,
    overrides: dict[str, str] | None = None,
    enable_tech_defaults: bool = True,
) -> str:
    """Expand awkward currency/version/unit notation and apply pronunciation overrides in a single pass."""
    # Protect any already-written inline `[word](/IPA/)` spans so overrides never double-wrap them.
    protected_ipa: list[str] = []

    def _stash_ipa(match: re.Match[str]) -> str:
        idx = len(protected_ipa)
        protected_ipa.append(match.group(0))
        return f"\uE010{idx}\uE011"

    s = _EXISTING_IPA_RE.sub(_stash_ipa, text)

    if enable_tech_defaults:
        s = _CURRENCY_SCALE_RE.sub(_expand_currency_scale, s)
        s = _CURRENCY_PLAIN_RE.sub(lambda m: f"{m.group(1)} dollars", s)
        s = _VERSION_RE.sub(lambda m: f"version {m.group(1)}", s)
        s = _MS_UNIT_RE.sub(lambda m: f"{m.group(1)} milliseconds", s)
        s = _DEC_SEC_UNIT_RE.sub(lambda m: f"{m.group(1)} seconds", s)
        s = _MONTH_DAY_UNAMBIG_RE.sub(_expand_month_day, s)
        s = _MONTH_DAY_STRICT_RE.sub(_expand_month_day, s)
        s = _DECADE_RE.sub(_expand_decade, s)
        s = _YEAR_RANGE_RE.sub(_expand_year_range, s)
        s = _YEAR_RE.sub(_expand_year, s)

    # Deduplicate case-insensitively so user overrides (e.g. `cuda: C U D A`) always beat defaults (`CUDA`).
    lexicon_by_lower: dict[str, tuple[str, str]] = {}
    if enable_tech_defaults:
        for k, v in DEFAULT_TECH_PRONUNCIATIONS.items():
            lexicon_by_lower[k.lower()] = (k, v)
    if overrides:
        for k, v in overrides.items():
            if k and v:
                ks = str(k).strip()
                vs = _expand_pronounce_value(ks, str(v))
                lexicon_by_lower[ks.lower()] = (ks, vs)

    if lexicon_by_lower:
        # Single-pass longest-key-first alternation prevents cascading re-matches on earlier replacements.
        ordered = sorted(lexicon_by_lower.values(), key=lambda kv: len(kv[0]), reverse=True)
        lookup = {term.lower(): repl for term, repl in ordered}
        combined = re.compile(
            "|".join(rf"(?<!\w){re.escape(term)}(?!\w)" for term, _ in ordered),
            re.IGNORECASE,
        )
        s = combined.sub(lambda m: lookup[m.group(0).lower()], s)

    if protected_ipa:
        s = re.sub(r"\uE010(\d+)\uE011", lambda m: protected_ipa[int(m.group(1))], s)

    return re.sub(r"\s+", " ", s).strip()


def _expand_currency_scale(match: re.Match[str]) -> str:
    num = match.group(1)
    scale = _SCALE_WORDS[match.group(2).lower()]
    return f"{num} {scale} dollars"


def _expand_month_day(match: re.Match[str]) -> str:
    month = match.group(1)
    day = int(match.group(2))
    return f"{month} {_ORDINALS.get(day, str(day))}"


def _format_year_int(year: int) -> str:
    if 1900 <= year <= 1999:
        rem = year - 1900
        if rem == 0:
            return "nineteen hundred"
        if rem < 10:
            return f"nineteen oh {rem}"
        return f"nineteen {rem}"
    rem = year - 2000
    if rem == 0:
        return "two thousand"
    return f"twenty {rem}" if rem >= 10 else f"two thousand {rem}"


def _expand_year(match: re.Match[str]) -> str:
    return _format_year_int(int(match.group(1)))


def _expand_year_range(match: re.Match[str]) -> str:
    return f"{_format_year_int(int(match.group(1)))} to {_format_year_int(int(match.group(2)))}"


def _expand_decade(match: re.Match[str]) -> str:
    century = match.group(1)
    tens = match.group(2)
    word = _DECADE_WORDS.get(tens, f"{tens}0s")
    if century == "19":
        return f"nineteen {word}"
    if tens == "0":
        return "two thousands"
    return f"twenty {word}"
