"""Runtime infrastructure helpers for the FastAPI application.

Provides isolated runtime vector store management, thread-safe store locking,
bounded LRU caching for A/B variant pipelines, bounded background evaluation
job tracking, and filename / trace sanitization utilities.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Callable, Hashable
from pathlib import Path
import shutil
import threading
from typing import Any, Generic, TypeVar
from uuid import uuid4

DEFAULT_RUNTIME_STORE_DIR: Path = Path("data/runtime/vector_store")
DEFAULT_RUNTIME_UPLOAD_DIR: Path = Path("data/runtime/uploads")

_STORE_LOCK_INIT_LOCK: threading.Lock = threading.Lock()

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_ILLEGAL_FILENAME_CHARS: frozenset[str] = frozenset('<>:"/\\|?*')

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


def clear_directory(target_dir: str | Path) -> None:
    """Safely remove a runtime directory's contents and recreate it."""
    target = Path(target_dir)
    resolved = target.resolve()
    if resolved == resolved.parent:
        raise ValueError(f"Refusing to clear root directory: {target}")
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)


def prepare_runtime_store(
    baseline_path: str | Path,
    runtime_path: str | Path,
) -> Path:
    """Clone the baseline vector store into an isolated runtime directory.

    Rejects identical or overlapping paths so the frozen baseline store is
    never overwritten or cleared in place.
    """
    baseline = Path(baseline_path)
    runtime = Path(runtime_path)
    baseline_resolved = baseline.resolve()
    runtime_resolved = runtime.resolve()

    if baseline_resolved == runtime_resolved:
        raise ValueError(
            "Runtime vector store path must not equal the baseline store path"
        )
    if runtime_resolved.is_relative_to(
        baseline_resolved
    ) or baseline_resolved.is_relative_to(runtime_resolved):
        raise ValueError(
            "Runtime vector store path must not overlap with the baseline store path"
        )
    if not baseline.exists():
        raise FileNotFoundError(f"Baseline vector store not found: {baseline}")
    if not baseline.is_dir():
        raise NotADirectoryError(
            f"Baseline vector store path is not a directory: {baseline}"
        )

    clear_directory(runtime)
    shutil.copytree(baseline, runtime, dirs_exist_ok=True)
    return runtime


def get_store_lock(app_state: Any) -> threading.RLock:
    """Return ``app_state.store_lock``, atomically initializing it if absent."""
    lock = getattr(app_state, "store_lock", None)
    if lock is not None:
        return lock
    with _STORE_LOCK_INIT_LOCK:
        lock = getattr(app_state, "store_lock", None)
        if lock is None:
            lock = threading.RLock()
            app_state.store_lock = lock
        return lock


class LRUPipelineCache(Generic[K, V]):
    """Thread-safe bounded LRU cache for dynamically built variant pipelines."""

    def __init__(self, maxsize: int = 16) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be a positive integer")
        self._maxsize: int = maxsize
        self._cache: OrderedDict[K, V] = OrderedDict()
        self._lock: threading.Lock = threading.Lock()

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def get(self, key: K, default: V | None = None) -> V | None:
        with self._lock:
            if key not in self._cache:
                return default
            self._cache.move_to_end(key)
            return self._cache[key]

    def get_or_create(self, key: K, factory: Callable[[], V]) -> V:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            value = factory()
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._maxsize:
                self._cache.popitem(last=False)
            return value

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._cache


class EvalJobStore:
    """Bounded tracker for background evaluation jobs with concurrency control."""

    def __init__(self, max_entries: int = 100, max_concurrent: int = 1) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be a positive integer")
        self._max_entries: int = max_entries
        self._max_concurrent: int = max_concurrent
        self._jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock: threading.Lock = threading.Lock()
        self._semaphore: asyncio.Semaphore = asyncio.Semaphore(max_concurrent)

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def semaphore(self) -> asyncio.Semaphore:
        return self._semaphore

    def try_start(self, name: str) -> bool:
        """Mark ``name`` as running; return ``False`` if it is already running."""
        with self._lock:
            existing = self._jobs.get(name)
            if existing is not None and existing.get("status") == "running":
                return False
            self._jobs[name] = {"status": "running"}
            self._jobs.move_to_end(name)
            self._evict_if_needed()
            return True

    def mark_completed(self, name: str, result_path: str | Path) -> None:
        """Record a completed job and its output path."""
        with self._lock:
            self._jobs[name] = {
                "status": "completed",
                "result_path": str(result_path),
            }
            self._jobs.move_to_end(name)
            self._evict_if_needed()

    def mark_failed(self, name: str, reason: str = "internal_error") -> None:
        """Record a failed job with a sanitized failure reason."""
        status = f"failed: {reason}" if reason else "failed"
        with self._lock:
            self._jobs[name] = {"status": status}
            self._jobs.move_to_end(name)
            self._evict_if_needed()

    def get(self, name: str) -> dict[str, Any] | None:
        """Return a shallow copy of the job record, or ``None`` if absent."""
        with self._lock:
            entry = self._jobs.get(name)
            return dict(entry) if entry is not None else None

    def clear(self) -> None:
        with self._lock:
            self._jobs.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def _evict_if_needed(self) -> None:
        if len(self._jobs) <= self._max_entries:
            return
        excess = len(self._jobs) - self._max_entries
        to_evict: list[str] = []
        for job_name, entry in self._jobs.items():
            if entry.get("status") != "running":
                to_evict.append(job_name)
                if len(to_evict) >= excess:
                    break
        for job_name in to_evict:
            del self._jobs[job_name]


def sanitize_trace_detail(detail: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of trace detail with any raw error masked."""
    sanitized = dict(detail)
    if "error" in sanitized:
        sanitized["error"] = "internal_error"
    return sanitized


def _validate_single_filename(raw_name: str) -> str:
    """Validate that ``raw_name`` is a safe single-segment filename."""
    if not raw_name or not raw_name.strip():
        raise ValueError("Filename must not be empty")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_name):
        raise ValueError("Filename must not contain control characters")
    if raw_name != raw_name.strip():
        raise ValueError("Filename must not have leading or trailing whitespace")
    if "/" in raw_name or "\\" in raw_name:
        raise ValueError("Filename must not contain path separators")
    if ":" in raw_name:
        raise ValueError("Filename must not contain colon (ADS/drive specifier)")
    if any(ch in _ILLEGAL_FILENAME_CHARS for ch in raw_name):
        raise ValueError("Filename contains illegal filesystem characters")
    if raw_name in {".", ".."} or raw_name.startswith(".") or raw_name.endswith("."):
        raise ValueError("Filename must not be a dotfile or end with a dot")
    if Path(raw_name).name != raw_name:
        raise ValueError("Filename must be a single path segment")

    base_stem = raw_name.split(".", 1)[0].rstrip(" ").upper()
    if not base_stem or base_stem in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Filename uses a reserved Windows device name: {raw_name!r}")
    return raw_name


def sanitize_filename(
    raw_name: str,
    allowed_extensions: tuple[str, ...],
) -> tuple[str, str]:
    """Validate an uploaded filename and return ``(safe_display_name, ext)``.

    Rejects path separators (``/`` and ``\\``), control characters, colons
    (Windows ADS), Windows reserved device names, and disallowed extensions.
    """
    safe_name = _validate_single_filename(raw_name)
    ext = Path(safe_name).suffix.lower()
    normalized_allowed = {
        e.lower() if e.startswith(".") else f".{e.lower()}" for e in allowed_extensions
    }
    if not ext or ext not in normalized_allowed:
        raise ValueError(
            f"Unsupported file extension {ext!r}; allowed: {sorted(normalized_allowed)}"
        )
    return safe_name, ext


def build_unique_storage_path(base_dir: Path, safe_name: str) -> Path:
    """Build a collision-free storage path strictly contained in ``base_dir``."""
    validated_name = _validate_single_filename(safe_name)
    base = Path(base_dir)
    candidate = base / f"{uuid4().hex}_{validated_name}"
    resolved_base = base.resolve()
    resolved_candidate = candidate.resolve()
    if (
        not resolved_candidate.is_relative_to(resolved_base)
        or resolved_candidate == resolved_base
    ):
        raise ValueError("Resolved storage path escapes the target base directory")
    return candidate
