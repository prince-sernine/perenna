"""Zero-dependency sleek terminal progress bar and machine-readable JSON telemetry."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TextIO


@dataclass(slots=True)
class JobStatus:
    """Structured telemetry snapshot written for `perenna status` and background LLM agents."""

    job_id: str
    pid: int
    status: str  # "starting" | "rendering" | "encoding" | "completed" | "failed"
    source_path: str
    output_path: str
    engine: str
    device: str
    completed: int
    total: int
    percent: float
    cache_hits: int
    synthesized: int
    elapsed_seconds: float
    eta_seconds: float | None
    realtime_speed: float | None
    audio_seconds: float
    current_chapter: str
    current_voice: str
    updated_at: float
    error: str = ""


class ProgressReporter:
    """Renders either a sleek ANSI TTY bar, clean non-TTY log lines, or NDJSON, plus live JSON status."""

    def __init__(
        self,
        *,
        source_path: Path,
        output_path: Path,
        total_segments: int,
        engine: str,
        cache_dir: Path,
        json_mode: bool = False,
        quiet: bool = False,
        status_file: Path | None = None,
        stream: TextIO | None = None,
        json_stream: TextIO | None = None,
    ) -> None:
        self._source_path = source_path.resolve()
        self._output_path = output_path.resolve()
        self._total = max(1, int(total_segments))
        self._engine = engine
        self._json_mode = json_mode
        self._quiet = quiet
        self._stream = stream or sys.stderr
        self._json_stream = json_stream or sys.stdout
        self._is_tty = bool(getattr(self._stream, "isatty", lambda: False)()) and not json_mode and not quiet
        self._use_ansi = self._is_tty and not os.environ.get("NO_COLOR") and _enable_ansi_vt(self._stream)

        digest = hashlib.sha1(f"{self._source_path}:{os.getpid()}".encode("utf-8")).hexdigest()[:10]
        self.job_id = digest
        self._status_dir = cache_dir / "status"
        self._status_dir.mkdir(parents=True, exist_ok=True)
        self._cache_status_path = self._status_dir / f"{self.job_id}.json"
        self._explicit_status_path = status_file.expanduser().resolve() if status_file else None

        self._started = time.perf_counter()
        self._synth_started: float | None = None
        self._synth_audio_s = 0.0
        self._synth_compute_s = 0.0
        self._device = "pending"
        self._completed = 0
        self._cache_hits = 0
        self._synthesized = 0
        self._audio_seconds = 0.0
        self._chapter = ""
        self._voice = ""
        self._last_tty_len = 0
        self._last_nontty_pct = -20

        self._write_snapshot("starting")
        if self._json_mode:
            self._emit_json_event("start")

    def set_device(self, device_label: str) -> None:
        self._device = device_label

    def log_notice(self, message: str) -> None:
        if self._json_mode:
            self._emit_json_event("notice", message=message)
            return
        if self._quiet:
            return
        if self._is_tty:
            self._clear_tty_line()
        self._stream.write(message + "\n")
        self._stream.flush()

    def on_segment_done(
        self,
        *,
        completed: int,
        cached: bool,
        voice: str,
        mood: str,
        chapter: str,
        clip_seconds: float,
        compute_seconds: float,
        device_label: str = "",
    ) -> None:
        self._completed = completed
        if cached:
            self._cache_hits += 1
        else:
            self._synthesized += 1
            self._synth_audio_s += max(0.0, clip_seconds)
            self._synth_compute_s += max(0.0, compute_seconds)
        self._audio_seconds += max(0.0, clip_seconds)
        self._voice = f"{voice}[{mood}]" if mood else voice
        if chapter:
            self._chapter = chapter
        if device_label:
            self._device = device_label

        self._write_snapshot("rendering")
        if self._json_mode:
            self._emit_json_event("progress")
        elif self._quiet:
            return
        elif self._is_tty:
            self._render_tty_bar()
        else:
            pct = int(round((self._completed / self._total) * 100.0))
            if pct >= self._last_nontty_pct + 20 or self._completed == self._total:
                self._last_nontty_pct = pct
                eta = self._estimate_eta()
                eta_txt = f" | ETA {eta:.0f}s" if eta is not None and self._completed < self._total else ""
                self._stream.write(
                    f"  [{self._completed}/{self._total} {pct:3d}%] {self._device} | "
                    f"{self._cache_hits} cached{eta_txt}\n"
                )
                self._stream.flush()

    def on_encoding(self) -> None:
        self._write_snapshot("encoding")
        if self._json_mode:
            self._emit_json_event("encoding")
        elif self._is_tty:
            self._render_tty_bar(phase="encoding MP3")

    def on_complete(self, final_output: Path, duration_seconds: float, chapters: int) -> None:
        self._output_path = final_output.resolve()
        self._audio_seconds = duration_seconds
        self._completed = self._total
        self._write_snapshot("completed")
        self._prune_old_status_files()
        if self._json_mode:
            self._emit_json_event("completed", chapters=chapters)
        elif self._is_tty:
            self._clear_tty_line()

    def on_error(self, error_message: str) -> None:
        self._write_snapshot("failed", error=error_message)
        if self._json_mode:
            self._emit_json_event("error", error=error_message)
        elif self._is_tty:
            self._clear_tty_line()

    def _estimate_eta(self) -> float | None:
        remaining = max(0, self._total - self._completed)
        if remaining == 0:
            return 0.0
        if self._synthesized > 0 and self._synth_compute_s > 0.05:
            sec_per_synth = self._synth_compute_s / self._synthesized
            # Scale conservatively assuming remaining uncached segments match recent pace.
            return round(remaining * sec_per_synth, 1)
        elapsed = time.perf_counter() - self._started
        if self._completed > 0:
            return round((elapsed / self._completed) * remaining, 1)
        return None

    def _realtime_speed(self) -> float | None:
        if self._synth_compute_s > 0.05 and self._synth_audio_s > 0.05:
            return round(self._synth_audio_s / self._synth_compute_s, 2)
        return None

    def _snapshot(self, status: str, error: str = "") -> JobStatus:
        elapsed = round(time.perf_counter() - self._started, 2)
        pct = round(min(100.0, (self._completed / self._total) * 100.0), 1)
        return JobStatus(
            job_id=self.job_id,
            pid=os.getpid(),
            status=status,
            source_path=str(self._source_path),
            output_path=str(self._output_path),
            engine=self._engine,
            device=self._device,
            completed=self._completed,
            total=self._total,
            percent=pct,
            cache_hits=self._cache_hits,
            synthesized=self._synthesized,
            elapsed_seconds=elapsed,
            eta_seconds=None if status in ("completed", "failed") else self._estimate_eta(),
            realtime_speed=self._realtime_speed(),
            audio_seconds=round(self._audio_seconds, 2),
            current_chapter=self._chapter,
            current_voice=self._voice,
            updated_at=round(time.time(), 3),
            error=error,
        )

    def _write_snapshot(self, status: str, error: str = "") -> None:
        payload = json.dumps(asdict(self._snapshot(status, error=error)), indent=2)
        for target in (self._cache_status_path, self._explicit_status_path):
            if target is None:
                continue
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
                tmp.write_text(payload, encoding="utf-8")
                os.replace(tmp, target)
            except OSError:
                pass

    def _emit_json_event(self, event: str, **extra: Any) -> None:
        status_map = {
            "start": "starting",
            "encoding": "encoding",
            "completed": "completed",
            "error": "failed",
        }
        snap_status = status_map.get(event, "rendering")
        data = asdict(self._snapshot(snap_status, error=str(extra.get("error", ""))))
        data["event"] = event
        data.update(extra)
        self._json_stream.write(json.dumps(data, ensure_ascii=False) + "\n")
        self._json_stream.flush()

    def _render_tty_bar(self, *, phase: str = "") -> None:
        width = 22
        frac = min(1.0, self._completed / float(self._total))
        filled = int(round(frac * width))
        enc = (getattr(self._stream, "encoding", None) or "utf-8").lower()
        if "utf" in enc:
            done_seg = "\u2501" * filled
            rem_seg = "\u2591" * (width - filled)
        else:
            done_seg = "#" * filled
            rem_seg = "-" * (width - filled)

        pct = int(round(frac * 100.0))
        spd = self._realtime_speed()
        spd_txt = f"{spd:.1f}x" if spd else "--"
        eta = self._estimate_eta()
        eta_txt = f"ETA {int(round(eta))}s" if eta is not None else "ETA --"
        dev = "CUDA" if "CUDA" in self._device or "GPU" in self._device else ("CPU" if "CPU" in self._device else self._engine)
        tail = phase or (self._chapter[:24] + "..." if len(self._chapter) > 27 else self._chapter)

        plain_line = (
            f"Perenna {done_seg}{rem_seg} {self._completed}/{self._total} [{pct:3d}%] "
            f"| {spd_txt} {dev} | {self._cache_hits} cached | {eta_txt}"
        )
        if tail:
            plain_line += f" | {tail}"

        if self._use_ansi:
            bar_styled = f"\x1b[32m{done_seg}\x1b[90m{rem_seg}\x1b[0m"
            dev_styled = f"\x1b[36m{spd_txt} {dev}\x1b[0m"
            tail_styled = f" \x1b[2m| {tail}\x1b[0m" if tail else ""
            styled = (
                f"\x1b[2K\r\x1b[1mPerenna\x1b[0m {bar_styled} "
                f"\x1b[1m{self._completed}/{self._total}\x1b[0m [{pct:3d}%] "
                f"| {dev_styled} | \x1b[2m{self._cache_hits} cached | {eta_txt}\x1b[0m{tail_styled}"
            )
            self._stream.write(styled)
            self._stream.flush()
            self._last_tty_len = len(plain_line)
            return

        pad = max(0, self._last_tty_len - len(plain_line))
        self._stream.write("\r" + plain_line + (" " * pad))
        self._stream.flush()
        self._last_tty_len = len(plain_line)

    def _clear_tty_line(self) -> None:
        if self._last_tty_len > 0:
            if self._use_ansi:
                self._stream.write("\x1b[2K\r")
            else:
                self._stream.write("\r" + (" " * self._last_tty_len) + "\r")
            self._stream.flush()
            self._last_tty_len = 0

    def _prune_old_status_files(self, keep: int = 20) -> None:
        files = sorted(
            self._status_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            reverse=True,
        )
        for stale in files[keep:]:
            stale.unlink(missing_ok=True)


def _enable_ansi_vt(stream: TextIO) -> bool:
    """Enable Windows Virtual Terminal ANSI escape sequences when attached to a console."""
    if os.name != "nt":
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle_id = -12 if stream is sys.stderr else -11
        handle = kernel32.GetStdHandle(handle_id)
        if handle in (0, -1):
            return False
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        enable_vt = 0x0004
        if not (mode.value & enable_vt):
            if not kernel32.SetConsoleMode(handle, mode.value | enable_vt):
                return False
        return True
    except Exception:
        return False


def list_recent_jobs(cache_dir: Path, *, limit: int = 10) -> list[dict[str, Any]]:
    """Read live and recent background job telemetry files from `<cache>/status/`."""
    status_dir = cache_dir / "status"
    if not status_dir.exists():
        return []
    files = sorted(
        status_dir.glob("*.json"),
        key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    for path in files[:limit]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                out.append(data)
        except Exception:
            continue
    return out
