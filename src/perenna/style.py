"""Zero-dependency studio CLI styling helpers (NO_COLOR and non-TTY safe)."""

from __future__ import annotations

import os
import sys
from typing import TextIO

_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_MINT = "\x1b[32m"
_CYAN = "\x1b[36m"
_AMBER = "\x1b[33m"
_RED = "\x1b[31m"
_BLUE = "\x1b[34m"

_PALETTE = {
    "mint": _MINT,
    "green": _MINT,
    "cyan": _CYAN,
    "blue": _BLUE,
    "amber": _AMBER,
    "yellow": _AMBER,
    "red": _RED,
    "dim": _DIM,
    "bold": _BOLD,
}

_VT_ENABLED = False


def supports_color(stream: TextIO | None = None) -> bool:
    """Return True when ANSI styling is safe on the target terminal stream."""
    global _VT_ENABLED
    if os.environ.get("NO_COLOR"):
        return False
    target = stream or sys.stdout
    if not bool(getattr(target, "isatty", lambda: False)()):
        return False
    if os.name == "nt" and not _VT_ENABLED:
        _VT_ENABLED = _enable_windows_vt()
        return _VT_ENABLED
    return True


def _enable_windows_vt() -> bool:
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        ok = False
        for handle_id in (-11, -12):
            handle = kernel32.GetStdHandle(handle_id)
            if handle in (0, -1):
                continue
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                if not (mode.value & 0x0004):
                    kernel32.SetConsoleMode(handle, mode.value | 0x0004)
                ok = True
        return ok
    except Exception:
        return False


def paint(text: str, *styles: str, stream: TextIO | None = None) -> str:
    """Wrap text with ANSI style codes when supported, else return plain text."""
    if not styles or not supports_color(stream):
        return text
    codes = "".join(_PALETTE.get(s, "") for s in styles)
    return f"{codes}{text}{_RESET}" if codes else text


def header(title: str, subtitle: str = "") -> str:
    """Format a crisp studio command header block."""
    rule = paint("-" * 64, "dim")
    lines = [paint(title, "bold", "cyan")]
    if subtitle:
        lines.append(paint(subtitle, "dim"))
    lines.append(rule)
    return "\n".join(lines)


def section(title: str) -> str:
    """Format a clean section heading."""
    return f"\n{paint(title, 'bold', 'mint')}"


def kv(label: str, value: str, *, width: int = 16, tone: str = "") -> str:
    """Format a key-value row with aligned label."""
    key_txt = paint(f"{label:<{width}}", "dim")
    val_txt = paint(value, tone) if tone else value
    return f"  {key_txt} {val_txt}"


def ok_line(text: str) -> str:
    return f"{paint('[ok]', 'bold', 'mint')} {text}"


def warn_line(text: str) -> str:
    return f"{paint('[note]', 'bold', 'amber')} {text}"


def err_line(text: str) -> str:
    return f"{paint('[error]', 'bold', 'red')} {text}"
