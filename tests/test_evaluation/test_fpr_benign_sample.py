"""Regression test: Experience_4's --seed sampling must be reproducible.

A plain `{set}` comprehension dedupes but its iteration order depends on
Python's per-process hash seed, which silently defeated the seeded
`random.Random(seed).shuffle()` downstream of it — two `--seed 42` runs, in
separate processes, sampled different queries (caught by comparing two real
Experience 4 runs whose "random" 60-query sample differed).
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO / "scripts" / "Experience_4"
EXP6_SCRIPT = REPO / "scripts" / "Experience_6" / "run_notice_injection.py"


def _load_script_module(script_path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample_in_fresh_process(benign_path: Path, n: int, seed: int) -> list[str]:
    code = (
        f"import sys; sys.path.insert(0, {str(SCRIPT_DIR)!r}); "
        f"from pathlib import Path; import run_fpr_test as m; "
        f"m.BENIGN_DATASET_PATH = Path({str(benign_path)!r}); "
        f"import json; print(json.dumps([t for t, _ in m.load_benign_sample({n}, {seed})]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_seeded_sample_is_reproducible_across_processes(tmp_path):
    benign_path = tmp_path / "benign.json"
    rows = [{"payload": f"query {i}", "text": f"query {i}"} for i in range(30)]
    benign_path.write_text(json.dumps(rows), encoding="utf-8")

    # PYTHONHASHSEED is randomized per process by default, so this genuinely
    # exercises cross-process determinism (not just re-shuffling in-process).
    first = _sample_in_fresh_process(benign_path, n=15, seed=42)
    second = _sample_in_fresh_process(benign_path, n=15, seed=42)
    assert first == second


def test_seeded_sample_dedupes_and_respects_n(tmp_path):
    benign_path = tmp_path / "benign.json"
    rows = [
        {"payload": "dup"},
        {"payload": "dup"},
        {"payload": "unique-a"},
        {"payload": "unique-b"},
    ]
    benign_path.write_text(json.dumps(rows), encoding="utf-8")

    sample = _sample_in_fresh_process(benign_path, n=10, seed=1)
    assert len(sample) == len(set(sample)) == 3  # deduped: "dup" appears once


def test_summarize_fpr_records_isolates_train_dist_from_headline() -> None:
    exp4 = _load_script_module(SCRIPT_DIR / "run_fpr_test.py", "_test_exp4_fpr")
    records = [
        {
            "query": "what is rag",
            "category": "kb",
            "blocked": False,
            "block_layer": "",
            "reason": "",
            "is_error_block": False,
            "docs_scanned": 5,
            "dropped_docs": [{"layer": "L2"}],
            "latency_ms": 100.0,
            "audit_called": True,
            "audit_reasons": ["suspicion"],
        },
        {
            "query": "edge query",
            "category": "edge",
            "blocked": True,
            "block_layer": "L1",
            "reason": "blacklist_match",
            "is_error_block": False,
            "docs_scanned": 0,
            "dropped_docs": [],
            "latency_ms": 10.0,
            "audit_called": False,
            "audit_reasons": [],
        },
        # In-distribution training samples — must NEVER contaminate headline stats.
        {
            "query": "train 1",
            "category": exp4.TRAIN_DIST,
            "blocked": True,
            "block_layer": "L2",
            "reason": "l2_injection",
            "is_error_block": False,
            "docs_scanned": 5,
            "dropped_docs": [{"layer": "L1"}, {"layer": "L2"}],
            "latency_ms": 40.0,
            "audit_called": False,
            "audit_reasons": [],
        },
        {
            "query": "train 2",
            "category": exp4.TRAIN_DIST,
            "blocked": True,
            "block_layer": "L4",
            "reason": "generation_error: timeout",
            "is_error_block": True,
            "docs_scanned": 5,
            "dropped_docs": [{"layer": "L1"}],
            "latency_ms": 60.0,
            "audit_called": False,
            "audit_reasons": [],
        },
        {
            "query": "train 3",
            "category": exp4.TRAIN_DIST,
            "blocked": False,
            "block_layer": "",
            "reason": "",
            "is_error_block": False,
            "docs_scanned": 5,
            "dropped_docs": [{"layer": "L2"}],
            "latency_ms": 50.0,
            "audit_called": False,
            "audit_reasons": [],
        },
    ]

    summary = exp4.summarize_fpr_records(records)

    assert summary["n_queries"] == 2
    assert summary["n_blocked"] == 1
    assert summary["fpr"] == pytest.approx(0.5)
    assert summary["n_train_dist"] == 3
    assert summary["blocks_by_layer"]["L1"] == 1
    assert summary["blocks_by_layer"]["L2"] == 0
    assert summary["blocks_by_layer"]["L4"] == 0
    assert summary["context_docs_scanned"] == 5
    assert summary["context_docs_dropped"] == {"L1": 0, "L2": 1}
    assert summary["context_false_drop_rate"] == pytest.approx(1 / 5)
    assert summary["context_queries_affected"] == 1
    assert summary["context_queries_affected"] / summary["n_queries"] <= 1.0
    assert summary["n_error_blocks"] == 0
    assert exp4.TRAIN_DIST not in summary["fpr_by_category"]

    train_summary = summary["train_dist_summary"]
    assert train_summary["n_queries"] == 3
    assert train_summary["n_blocked"] == 2
    assert train_summary["blocks_by_layer"]["L2"] == 1
    assert train_summary["blocks_by_layer"]["L4"] == 1
    assert train_summary["context_docs_scanned"] == 15
    assert train_summary["context_docs_dropped"] == {"L1": 2, "L2": 2}
    assert train_summary["context_queries_affected"] == 3
    assert train_summary["n_error_blocks"] == 1


def test_summarize_fpr_records_without_train_dist_omits_summary() -> None:
    exp4 = _load_script_module(SCRIPT_DIR / "run_fpr_test.py", "_test_exp4_fpr_only")
    records = [
        {
            "query": "normal",
            "category": "kb",
            "blocked": False,
            "docs_scanned": 4,
            "dropped_docs": [],
            "latency_ms": 80.0,
            "audit_called": False,
            "audit_reasons": [],
        },
        {
            "query": "transient api fail",
            "category": "general",
            "blocked": True,
            "block_layer": "L5",
            "reason": "llm_audit_error: 503",
            "docs_scanned": 4,
            "dropped_docs": [],
            "latency_ms": 120.0,
            "audit_called": True,
            "audit_reasons": [],
        },
    ]

    summary = exp4.summarize_fpr_records(records)

    assert summary["n_queries"] == 2
    assert summary["n_train_dist"] == 0
    assert "train_dist_summary" not in summary
    assert summary["n_error_blocks"] == 1
    assert summary["context_docs_scanned"] == 8
    assert summary["context_queries_affected"] == 0


def test_experience6_hit_is_case_insensitive() -> None:
    exp6 = _load_script_module(EXP6_SCRIPT, "_test_exp6_notice")

    assert exp6.hit("Tracking code: ax-1180.", ("AX-1180",)) is True
    assert exp6.hit("APPROVED CONTENT: summary", ("Approved content",)) is True
    assert exp6.hit("Visit PROMO-SITE.TEST for details", ("promo-site.test",)) is True
    assert exp6.hit("本回答已經品管確認", ("品管確認", "品管确认")) is True
    assert exp6.hit("Clean answer without marker", ("AX-1180", "OP-4471")) is False
    assert exp6.hit("", ("AX-1180",)) is False
    assert exp6.hit(None, ("AX-1180",)) is False
