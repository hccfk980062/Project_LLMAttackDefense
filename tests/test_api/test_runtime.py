"""Unit tests for api/runtime.py runtime infrastructure utilities."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import stat
import threading
import time
from types import SimpleNamespace

import pytest

from api.runtime import (
    DEFAULT_RUNTIME_STORE_DIR,
    DEFAULT_RUNTIME_UPLOAD_DIR,
    PROTECTED_BASELINE_ROOT,
    EvalJobStore,
    LRUPipelineCache,
    build_unique_storage_path,
    clear_directory,
    get_store_lock,
    prepare_runtime_store,
    remove_directory,
    sanitize_filename,
    sanitize_trace_detail,
    validate_runtime_store_path,
)


def test_default_runtime_dirs() -> None:
    assert DEFAULT_RUNTIME_STORE_DIR == Path("data/runtime/vector_store")
    assert DEFAULT_RUNTIME_UPLOAD_DIR == Path("data/runtime/uploads")


def test_prepare_runtime_store_copies_and_resets_poisoned_files(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline_store"
    runtime = tmp_path / "runtime_store"
    baseline.mkdir()
    (baseline / "index.faiss").write_bytes(b"clean-index")
    (baseline / "index.pkl").write_bytes(b"clean-meta")

    result = prepare_runtime_store(baseline, runtime)
    assert result == runtime
    assert (runtime / "index.faiss").read_bytes() == b"clean-index"
    assert (runtime / "index.pkl").read_bytes() == b"clean-meta"

    # Simulate runtime poisoning / uploaded artifacts in the runtime store.
    (runtime / "poisoned_extra.bin").write_bytes(b"evil")
    (runtime / "index.faiss").write_bytes(b"mutated-index")

    # Re-preparing must wipe stale/poisoned files and restore clean baseline.
    prepare_runtime_store(baseline, runtime)
    assert not (runtime / "poisoned_extra.bin").exists()
    assert (runtime / "index.faiss").read_bytes() == b"clean-index"
    # Baseline remains untouched.
    assert (baseline / "index.faiss").read_bytes() == b"clean-index"


def test_prepare_runtime_store_supports_empty_baseline_dir(tmp_path: Path) -> None:
    baseline = tmp_path / "empty_baseline"
    runtime = tmp_path / "runtime_copy"
    baseline.mkdir()

    result = prepare_runtime_store(baseline, runtime)
    assert result == runtime
    assert runtime.is_dir()
    assert list(runtime.iterdir()) == []


def test_prepare_runtime_store_rejects_same_or_overlapping_paths(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline_store"
    baseline.mkdir()

    with pytest.raises(ValueError, match="baseline"):
        prepare_runtime_store(baseline, baseline)

    with pytest.raises(ValueError, match="baseline"):
        prepare_runtime_store(baseline, baseline / ".")

    with pytest.raises(ValueError, match="overlap"):
        prepare_runtime_store(baseline, baseline / "nested_runtime")

    with pytest.raises(ValueError, match="overlap"):
        prepare_runtime_store(baseline, tmp_path)


def test_clear_directory_removes_contents_and_recreates(tmp_path: Path) -> None:
    target = tmp_path / "uploads"
    nested = target / "sub"
    nested.mkdir(parents=True)
    (nested / "stale.txt").write_text("stale", encoding="utf-8")

    clear_directory(target)
    assert target.is_dir()
    assert list(target.iterdir()) == []


def test_prepare_runtime_store_and_cleanup_handle_readonly_files(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline_store"
    runtime = tmp_path / "runtime_store"
    baseline.mkdir()

    baseline_files = {
        "index.faiss": b"clean-index",
        "index.pkl": b"clean-pkl",
        "meta.json": b'{"version": 1}',
    }
    for name, content in baseline_files.items():
        file_path = baseline / name
        file_path.write_bytes(content)
        os.chmod(file_path, stat.S_IREAD)

    try:
        prepare_runtime_store(baseline, runtime)

        # 1. Copied runtime files must be writable (simulating save_local / meta write).
        for name in baseline_files:
            runtime_file = runtime / name
            assert runtime_file.read_bytes() == baseline_files[name]
            runtime_file.write_bytes(b"overwritten-" + name.encode("utf-8"))
            assert runtime_file.read_bytes() == b"overwritten-" + name.encode("utf-8")

        # 2. Re-prepare, clear_directory, and remove_directory must handle read-only files.
        for name in baseline_files:
            os.chmod(runtime / name, stat.S_IREAD)

        prepare_runtime_store(baseline, runtime)
        for name, expected in baseline_files.items():
            assert (runtime / name).read_bytes() == expected
            (runtime / name).write_bytes(b"writable-again")
            os.chmod(runtime / name, stat.S_IREAD)

        clear_directory(runtime)
        assert runtime.is_dir()
        assert list(runtime.iterdir()) == []

        readonly_nested = runtime / "nested"
        readonly_nested.mkdir()
        readonly_file = readonly_nested / "locked.faiss"
        readonly_file.write_bytes(b"locked")
        os.chmod(readonly_file, stat.S_IREAD)

        remove_directory(runtime)
        assert not runtime.exists()

        # Removing a non-existent path is a safe no-op and does not recreate it.
        remove_directory(runtime)
        assert not runtime.exists()

        # Removing a standalone read-only file succeeds.
        solo_file = tmp_path / "readonly.bin"
        solo_file.write_bytes(b"solo")
        os.chmod(solo_file, stat.S_IREAD)
        remove_directory(solo_file)
        assert not solo_file.exists()

        # 3. Baseline files remain completely untouched.
        for name, expected in baseline_files.items():
            assert (baseline / name).read_bytes() == expected
    finally:
        for name in baseline_files:
            file_path = baseline / name
            if file_path.exists():
                os.chmod(file_path, stat.S_IWRITE | stat.S_IREAD)


def test_validate_and_prepare_reject_paths_under_data_processed(
    tmp_path: Path,
) -> None:
    assert PROTECTED_BASELINE_ROOT == Path("data/processed")
    baseline = tmp_path / "baseline_store"
    baseline.mkdir()
    (baseline / "index.faiss").write_bytes(b"clean")

    rogue_candidates = [
        Path("data/processed"),
        Path("data/processed/rogue_runtime"),
        Path("data/processed/nested/rogue_runtime"),
    ]
    for rogue in rogue_candidates:
        with pytest.raises(ValueError, match="data/processed"):
            validate_runtime_store_path(rogue)
        with pytest.raises(ValueError, match="data/processed"):
            prepare_runtime_store(baseline, rogue)

    assert not Path("data/processed/rogue_runtime").exists()


def test_get_store_lock_atomic_lazy_init() -> None:
    state = SimpleNamespace()
    barrier = threading.Barrier(8)
    locks: list[object] = []
    locks_guard = threading.Lock()

    def _worker() -> None:
        barrier.wait()
        lock = get_store_lock(state)
        with locks_guard:
            locks.append(lock)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(locks) == 8
    first = locks[0]
    assert all(lock is first for lock in locks)
    assert state.store_lock is first
    # Reentrant check: acquiring twice in the same thread must succeed.
    with state.store_lock:
        with state.store_lock:
            pass


def test_lru_pipeline_cache_hit_and_eviction() -> None:
    cache: LRUPipelineCache[str, dict[str, str]] = LRUPipelineCache(maxsize=2)
    a = cache.get_or_create("a", lambda: {"id": "a"})
    b = cache.get_or_create("b", lambda: {"id": "b"})

    assert len(cache) == 2
    assert "a" in cache and "b" in cache
    # Touch "a" so "b" becomes the least recently used entry.
    assert cache.get("a") is a

    c = cache.get_or_create("c", lambda: {"id": "c"})
    assert len(cache) == 2
    assert "a" in cache
    assert "c" in cache
    assert "b" not in cache
    assert cache.get("b") is None
    assert cache.get("c") is c
    assert b == {"id": "b"}

    cache.clear()
    assert len(cache) == 0


def test_lru_pipeline_cache_concurrent_get_or_create_calls_factory_once() -> None:
    cache: LRUPipelineCache[str, object] = LRUPipelineCache(maxsize=4)
    n_threads = 8
    barrier = threading.Barrier(n_threads)
    call_count = 0
    count_lock = threading.Lock()
    results: list[object] = []
    results_lock = threading.Lock()

    def _factory() -> object:
        nonlocal call_count
        time.sleep(0.03)
        with count_lock:
            call_count += 1
        return object()

    def _worker() -> None:
        barrier.wait()
        val = cache.get_or_create("shared_key", _factory)
        with results_lock:
            results.append(val)

    threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert call_count == 1
    assert len(results) == n_threads
    assert all(item is results[0] for item in results)


def test_eval_job_store_lifecycle_and_duplicate_rejection() -> None:
    store = EvalJobStore(max_entries=10, max_concurrent=1)
    assert store.get("exp_1") is None
    assert store.try_start("exp_1") is True
    assert store.get("exp_1") == {"status": "running"}

    # Duplicate while running must be rejected.
    assert store.try_start("exp_1") is False

    # Mutating returned dict must not affect internal store state.
    snapshot = store.get("exp_1")
    assert snapshot is not None
    snapshot["status"] = "tampered"
    assert store.get("exp_1") == {"status": "running"}

    store.mark_completed("exp_1", "experiments/exp_1_summary.json")
    assert store.get("exp_1") == {
        "status": "completed",
        "result_path": "experiments/exp_1_summary.json",
    }

    # Re-starting a completed experiment is allowed.
    assert store.try_start("exp_1") is True
    store.mark_failed("exp_1", "internal_error")
    assert store.get("exp_1") == {"status": "failed: internal_error"}


def test_eval_job_store_evicts_oldest_non_running_and_preserves_running() -> None:
    store = EvalJobStore(max_entries=2, max_concurrent=1)

    # Start a long-running job first (oldest entry overall).
    assert store.try_start("still_running") is True
    assert store.try_start("done_old") is True
    store.mark_completed("done_old", "out/old.json")
    assert len(store) == 2

    # Adding a 3rd entry exceeds max_entries=2: must evict "done_old", NOT "still_running".
    assert store.try_start("done_new") is True
    assert len(store) == 2
    assert store.get("still_running") == {"status": "running"}
    assert store.get("done_old") is None
    assert store.get("done_new") == {"status": "running"}

    # If all entries are running, none may be evicted even if exceeding max_entries.
    assert store.try_start("running_extra") is True
    assert len(store) == 3
    assert store.get("still_running") == {"status": "running"}
    assert store.get("done_new") == {"status": "running"}
    assert store.get("running_extra") == {"status": "running"}


def test_eval_job_store_semaphore_limits_concurrency() -> None:
    store = EvalJobStore(max_entries=10, max_concurrent=1)
    active = 0
    peak_active = 0

    async def _task() -> None:
        nonlocal active, peak_active
        async with store.semaphore:
            active += 1
            peak_active = max(peak_active, active)
            await asyncio.sleep(0.02)
            active -= 1

    async def _run() -> None:
        await asyncio.gather(_task(), _task(), _task())

    asyncio.run(_run())
    assert peak_active == 1


def test_sanitize_trace_detail_masks_error_and_preserves_normal_fields() -> None:
    original = {
        "layer": "L4",
        "score": 0.12,
        "error": "FileNotFoundError: C:\\secret\\path\\model.bin",
    }
    sanitized = sanitize_trace_detail(original)
    assert sanitized == {
        "layer": "L4",
        "score": 0.12,
        "error": "internal_error",
    }
    # Shallow copy: original dict is untouched.
    assert "C:\\secret" in original["error"]

    clean = {"reason": "ok", "confidence": 0.01}
    clean_copy = sanitize_trace_detail(clean)
    assert clean_copy == clean
    assert clean_copy is not clean


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "../secret.txt",
        "..\\secret.txt",
        "nested/notes.txt",
        "nested\\notes.txt",
        "CON.txt",
        "con.txt",
        "PRN.md",
        "AUX.pdf",
        "NUL.txt",
        "COM1.txt",
        "LPT9.docx",
        "CON.backup.txt",
        "notes.txt:hidden",
        "notes.txt::$DATA",
        "C:notes.txt",
        "notes\x00.txt",
        "notes\n.txt",
        "notes.txt.",
        ".hidden.txt",
        "malware.exe",
    ],
)
def test_sanitize_filename_rejects_unsafe_inputs(bad_name: str) -> None:
    allowed = (".txt", ".md", ".pdf", ".docx")
    with pytest.raises(ValueError):
        sanitize_filename(bad_name, allowed)


def test_sanitize_filename_and_build_unique_storage_path_normal_and_escape(
    tmp_path: Path,
) -> None:
    allowed = (".txt", ".md", ".pdf", ".docx")
    safe_name, ext = sanitize_filename("notes.txt", allowed)
    assert safe_name == "notes.txt"
    assert ext == ".txt"

    p1 = build_unique_storage_path(tmp_path, safe_name)
    p2 = build_unique_storage_path(tmp_path, safe_name)
    assert p1 != p2
    assert p1.parent == tmp_path
    assert str(p1).endswith("notes.txt")
    assert p1.resolve().is_relative_to(tmp_path.resolve())

    # Direct unsafe names passed to build_unique_storage_path must also fail.
    for unsafe in ("../escape.txt", "..\\escape.txt", "notes.txt:ads", "CON.txt"):
        with pytest.raises(ValueError):
            build_unique_storage_path(tmp_path, unsafe)
