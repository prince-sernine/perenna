"""Debounced filesystem watcher for automatic incremental MP3 regeneration."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from perenna.backends import BackendPool
from perenna.config import RenderConfig
from perenna.extractors import SUPPORTED_EXTENSIONS
from perenna.pipeline import RenderStats, discover_inputs, render_file


class _DebouncedDocHandler(FileSystemEventHandler):
    """Collects save/rename events and triggers rebuilds after a quiet window."""

    def __init__(
        self,
        *,
        target: Path,
        recursive: bool,
        debounce_seconds: float,
        on_ready: Callable[[Path], None],
    ) -> None:
        super().__init__()
        self._target = target.resolve()
        self._is_file = self._target.is_file()
        self._recursive = recursive
        self._debounce = debounce_seconds
        self._on_ready = on_ready
        self._lock = threading.Lock()
        self._timers: dict[Path, threading.Timer] = {}

    def _matches(self, raw_path: str) -> Path | None:
        if not raw_path:
            return None
        p = Path(raw_path).resolve()
        if self._is_file:
            return p if p == self._target else None
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return None
        if any(part.startswith(".") for part in p.parts):
            return None
        if not self._recursive and p.parent != self._target:
            return None
        try:
            p.relative_to(self._target)
        except ValueError:
            return None
        return p

    def _schedule(self, path: Path) -> None:
        with self._lock:
            existing = self._timers.pop(path, None)
            if existing is not None:
                existing.cancel()
            timer = threading.Timer(self._debounce, self._fire, args=(path,))
            timer.daemon = True
            self._timers[path] = timer
            timer.start()

    def _fire(self, path: Path) -> None:
        with self._lock:
            self._timers.pop(path, None)
        if path.exists() and path.is_file():
            self._on_ready(path)

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        matched = self._matches(event.src_path)
        if matched is not None:
            self._schedule(matched)

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        matched = self._matches(event.src_path)
        if matched is not None:
            self._schedule(matched)

    def on_moved(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        dest = getattr(event, "dest_path", "")
        matched = self._matches(dest)
        if matched is not None:
            self._schedule(matched)

    def cancel_all(self) -> None:
        with self._lock:
            for timer in self._timers.values():
                timer.cancel()
            self._timers.clear()


def watch_and_render(
    target: Path,
    config: RenderConfig,
    *,
    output_path: Path | None = None,
    recursive: bool = False,
    debounce_seconds: float = 1.2,
    show_progress: bool = False,
    json_mode: bool = False,
    status_file: Path | None = None,
    quiet: bool = False,
    on_status: Callable[[str], None] | None = None,
    on_rendered: Callable[[RenderStats], None] | None = None,
    on_error: Callable[[Path, Exception], None] | None = None,
) -> None:
    """Perform an initial render then watch for edits, keeping TTS backends hot."""
    resolved = target.expanduser().resolve()
    initial_files = discover_inputs(resolved, recursive=recursive)
    if not initial_files:
        raise ValueError(f"No supported documents found under {resolved}")

    render_lock = threading.Lock()
    pool = BackendPool(config, on_status=on_status)

    def _run_one(doc_path: Path) -> None:
        with render_lock:
            try:
                per_file_out = (
                    output_path
                    if (
                        resolved.is_file()
                        or output_path is None
                        or output_path.is_dir()
                        or output_path.suffix == ""
                    )
                    else output_path.parent
                )
                stats = render_file(
                    doc_path,
                    config,
                    output_path=per_file_out,
                    pool=pool,
                    on_status=on_status,
                    show_progress=show_progress,
                    json_mode=json_mode,
                    status_file=status_file,
                    quiet=quiet,
                )
                if on_rendered:
                    on_rendered(stats)
            except Exception as exc:
                if on_error:
                    on_error(doc_path, exc)

    try:
        for file_path in initial_files:
            _run_one(file_path)

        watch_dir = resolved.parent if resolved.is_file() else resolved
        handler = _DebouncedDocHandler(
            target=resolved,
            recursive=recursive,
            debounce_seconds=debounce_seconds,
            on_ready=_run_one,
        )
        observer = Observer()
        observer.schedule(handler, str(watch_dir), recursive=recursive and resolved.is_dir())
        observer.start()

        if on_status:
            on_status(f"Watching {resolved} for changes (Ctrl+C to stop)...")

        try:
            while observer.is_alive():
                time.sleep(0.4)
        except KeyboardInterrupt:
            if on_status:
                on_status("Stopping watcher...")
        finally:
            handler.cancel_all()
            observer.stop()
            observer.join(timeout=3.0)
    finally:
        pool.close()
