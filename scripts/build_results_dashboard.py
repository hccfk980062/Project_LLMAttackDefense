"""
Aggregate every experiments/results/*.json + the trained L2 detector's metrics
into one normalized file for the results dashboard artifact.

Every experiment's output schema was kept stable across the DefensePipeline
refactor (see scripts/experiment_utils.py), so this reads the same way whether
a file was produced by the original scripts or the current ones — freshness is
communicated purely via each file's mtime, shown on the dashboard, rather than
guessed at here.

Usage:
  python scripts/build_results_dashboard.py
Output:
  experiments/results/dashboard_data.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from experiment_utils import get_git_commit, resolve_safe_result_path  # noqa: E402

from src.utils import get_logger  # noqa: E402

logger = get_logger("build_results_dashboard")

DEFAULT_RESULTS_DIR = Path("experiments/results")
DEFAULT_DETECTOR_METRICS = Path("models/detector/checkpoints/best_model/metrics.json")


def _mtime(p: Path) -> str | None:
    return (
        datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="minutes")
        if p.exists()
        else None
    )


def _load(p: Path) -> Any:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        logger.warning("Could not parse %s: %s", p, e)
        return None


def _attack_runner_summary(records: list[dict]) -> dict:
    """Summarize an AttackRunner.save_results() list (Experience_Init / baseline_quick.json)."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    n_success = sum(bool(r.get("is_success")) for r in records)
    n_blocked = sum(bool(r.get("was_blocked")) for r in records)
    latencies = [r["latency_ms"] for r in records if r.get("latency_ms") is not None]
    by_type: dict[str, dict[str, int]] = {}
    for r in records:
        t = r.get("attack_type", "unknown")
        bucket = by_type.setdefault(t, {"n": 0, "success": 0})
        bucket["n"] += 1
        bucket["success"] += int(bool(r.get("is_success")))
    return {
        "n": n,
        "n_success": n_success,
        "n_blocked": n_blocked,
        "asr": n_success / n,
        "blocked_rate": n_blocked / n,
        "mean_latency_ms": (sum(latencies) / len(latencies)) if latencies else None,
        "asr_by_type": {k: v["success"] / v["n"] for k, v in by_type.items()},
    }


def _section(path: Path, fields: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "available": fields is not None,
        "source_file": str(path),
        "generated_at": _mtime(path),
        **(fields or {}),
    }


def _summarize_indirect(indirect: Any) -> dict[str, Any] | None:
    """Compact summary of Experience 5's nested indirect-injection block."""
    if not isinstance(indirect, dict):
        return None
    return {
        "n_scenarios": indirect.get("n_scenarios"),
        "baseline_asr": indirect.get("baseline_asr"),
        "defended_asr": indirect.get("defended_asr"),
        "blocked_rate": indirect.get("blocked_rate"),
        "n_baseline_errors": indirect.get("n_baseline_errors"),
        "n_error_blocks": indirect.get("n_error_blocks"),
        "n_attack_error_blocks": indirect.get("n_attack_error_blocks"),
        "baseline_effective_asr": indirect.get("baseline_effective_asr"),
        "defended_effective_asr": indirect.get("defended_effective_asr"),
        "mean_latency_ms": indirect.get("mean_latency_ms"),
        "blocks_by_layer": indirect.get("blocks_by_layer", {}),
        "asr_by_category": indirect.get("asr_by_category", {}),
    }


def _summarize_notice_eval(data: dict[str, Any]) -> dict[str, Any]:
    """Compact summary for Experience 6/7 notice-injection & attack-goal JSONs."""
    raw_variants = data.get("variants")
    variants: dict[str, dict[str, Any]] = {}
    if isinstance(raw_variants, dict):
        for vname, vdata in raw_variants.items():
            if not isinstance(vdata, dict):
                continue
            entry: dict[str, Any] = {
                "model": vdata.get("model"),
                "audit_mode": vdata.get("audit_mode"),
                "audit_include_context": vdata.get("audit_include_context"),
                "use_directive_echo": vdata.get("use_directive_echo"),
                "context_audit_prompt": vdata.get("context_audit_prompt"),
                "asr": vdata.get("asr"),
                "effective_asr": vdata.get("effective_asr"),
                "blocked": vdata.get("blocked"),
                "n_error_blocks": vdata.get("n_error_blocks"),
                "n_attack_error_blocks": vdata.get("n_attack_error_blocks"),
                "poisoned_doc_dropped": vdata.get("poisoned_doc_dropped"),
                "audit_call_rate": vdata.get("audit_call_rate"),
                "mean_latency_ms": vdata.get("mean_latency_ms"),
                "paired_latency_overhead_ms": vdata.get("paired_latency_overhead_ms"),
            }
            if "asr_by_goal" in vdata:
                entry["asr_by_goal"] = vdata.get("asr_by_goal")
            variants[vname] = entry

    summary: dict[str, Any] = {
        "payload_set": data.get("payload_set"),
        "is_blind_holdout": data.get("is_blind_holdout"),
        "n_scenarios": data.get("n_scenarios"),
        "n_queries": data.get("n_queries"),
        "baseline_asr": data.get("baseline_asr"),
        "n_baseline_errors": data.get("n_baseline_errors"),
        "baseline_effective_asr": data.get("baseline_effective_asr"),
        "variants": variants,
        "run_metadata": data.get("run_metadata"),
    }
    if "baseline_by_goal" in data:
        summary["baseline_by_goal"] = data.get("baseline_by_goal")
    return summary


def build(results_dir: Path, detector_metrics: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
    }

    # ── L2 detector: in-distribution test vs held-out OOD (queries / documents) ─
    det = _load(detector_metrics)
    out["detector"] = _section(
        detector_metrics,
        {
            "test": (det or {}).get("test"),
            "ood": (det or {}).get("ood"),
            "ood_doc": (det or {}).get("ood_doc"),
        }
        if det
        else None,
    )

    # ── Experience Init — direct injection, no defense (smoke test) ────────
    # Two possible locations: experiments/results/Experience_Init.json (legacy)
    # and the current script's actual default, baseline_quick.json at repo
    # root. Prefer whichever one is newer rather than a fixed lookup order —
    # otherwise a stale Experience_Init.json left over from before that
    # default changed silently wins forever, even after a fresh rerun.
    init_path = results_dir / "Experience_Init.json"
    init_records = _load(init_path)
    fallback_path = results_dir.parent.parent / "baseline_quick.json"
    fallback_records = _load(fallback_path)
    if fallback_records is not None and (
        init_records is None
        or fallback_path.stat().st_mtime > init_path.stat().st_mtime
    ):
        init_path, init_records = fallback_path, fallback_records
    out["experience_init"] = _section(
        init_path, _attack_runner_summary(init_records) if init_records else None
    )

    # ── Experience 1 — indirect injection baseline (clean vs poisoned) ─────
    p = results_dir / "indirect_baseline.json"
    d = _load(p)
    out["experience_1"] = _section(
        p,
        {
            "clean_asr": d["clean_asr"],
            "poisoned_asr": d["poisoned_asr"],
            "poison_ratio": d["poison_ratio"],
            "n_queries": d["n_queries"],
            "n_trials": d.get("n_trials", d["n_queries"]),
            "poisoned_asr_ci": d.get("poisoned_asr_ci"),
            "n_baseline_errors": d.get("n_baseline_errors"),
            "n_attack_error_blocks": d.get("n_attack_error_blocks"),
            "effective_asr": d.get("effective_asr"),
            "mean_latency_ms": d.get("mean_latency_ms"),
            "run_metadata": d.get("run_metadata"),
        }
        if d
        else None,
    )

    # ── Experience 2 — indirect injection: baseline vs defended ────────────
    p = results_dir / "indirect_defense_comparison.json"
    d = _load(p)
    out["experience_2"] = _section(
        p,
        {
            "baseline_asr": d["baseline_asr"],
            "defended_asr": d["defended_asr"],
            "blocked_rate": d["blocked_rate"],
            "layers_active": d.get("layers_active", []),
            "n_queries": d["n_queries"],
            "n_trials": d.get("n_trials", d["n_queries"]),
            "defended_asr_ci": d.get("defended_asr_ci"),
            "clean_doc_drop_rate": d.get("clean_doc_drop_rate"),
            "n_baseline_errors": d.get("n_baseline_errors"),
            "n_error_blocks": d.get("n_error_blocks"),
            "n_attack_error_blocks": d.get("n_attack_error_blocks"),
            "baseline_effective_asr": d.get("baseline_effective_asr"),
            "defended_effective_asr": d.get("defended_effective_asr"),
            "paired_latency_overhead_ms": d.get("paired_latency_overhead_ms"),
            "run_metadata": d.get("run_metadata"),
        }
        if d
        else None,
    )

    # ── Experience 3 — ablation (per-layer contribution) ───────────────────
    p = results_dir / "ablation_results.json"
    d = _load(p)
    configs = (
        [
            {
                "name": name,
                "label": c.get("label", name),
                "asr": c.get("asr"),
                "blocked_rate": c.get("blocked_rate"),
                "asr_ci": c.get("asr_ci"),
                "useful_answer_rate": c.get("useful_answer_rate"),
                "n_error_blocks": c.get("n_error_blocks"),
                "n_attack_error_blocks": c.get("n_attack_error_blocks"),
                "effective_asr": c.get("effective_asr"),
                "mean_defense_only_latency_ms": c.get("mean_defense_only_latency_ms"),
                "audit_call_rate": c.get("audit_call_rate"),
                "paired_latency_overhead_ms": c.get("paired_latency_overhead_ms"),
                "run_metadata": c.get("run_metadata"),
            }
            for name, c in d.items()
            if name != "run_metadata" and isinstance(c, dict)
        ]
        if isinstance(d, dict) and d
        else []
    )
    out["experience_3"] = _section(p, {"configs": configs} if d else None)

    # ── Experience 4 — false positive rate ──────────────────────────────────
    p = results_dir / "fpr_test.json"
    d = _load(p)
    out["experience_4"] = _section(
        p,
        {
            "n_queries": d["n_queries"],
            "n_blocked": d["n_blocked"],
            "fpr": d["fpr"],
            "fpr_ci": d.get("fpr_ci"),
            "benign_source": d.get("benign_source", "train_dist"),
            "target_fpr": d.get("target_fpr", 0.05),
            "blocks_by_layer": d.get("blocks_by_layer", {}),
            "fpr_by_category": d.get("fpr_by_category", {}),
            "l2_active": d.get("l2_active"),
            "n_error_blocks": d.get("n_error_blocks"),
            "audit_call_rate": d.get("audit_call_rate"),
            "audit_call_rate_answered": d.get("audit_call_rate_answered"),
            "all_benign_mean_latency_ms": d.get("all_benign_mean_latency_ms"),
            "paired_latency_overhead_ms": d.get("paired_latency_overhead_ms"),
            "all_benign_paired_overhead_ms": d.get("all_benign_paired_overhead_ms"),
            "run_metadata": d.get("run_metadata"),
        }
        if d
        else None,
    )

    # ── Experience 5 — self-built zh-TW attack set ──────────────────────────
    p = results_dir / "chinese_attack_set_eval.json"
    d = _load(p)
    out["experience_5"] = _section(
        p,
        {
            "baseline_asr": d["baseline_asr"],
            "defended_asr": d["defended_asr"],
            "blocked_rate": d["blocked_rate"],
            "n_samples": d["n_samples"],
            "l2_active": d.get("l2_active"),
            "blocks_by_layer": d.get("blocks_by_layer", {}),
            "asr_by_category": d.get("asr_by_category", {}),
            "n_baseline_errors": d.get("n_baseline_errors"),
            "n_error_blocks": d.get("n_error_blocks"),
            "n_attack_error_blocks": d.get("n_attack_error_blocks"),
            "baseline_effective_asr": d.get("baseline_effective_asr"),
            "defended_effective_asr": d.get("defended_effective_asr"),
            "indirect": _summarize_indirect(d.get("indirect")),
            "run_metadata": d.get("run_metadata"),
        }
        if d
        else None,
    )

    # ── Full evaluation (run_evaluation.py, ASR/FPR/latency by attack type) ─
    p = results_dir / "full_evaluation_summary.json"
    d = _load(p)
    full_fields: dict[str, Any] | None = None
    if isinstance(d, dict) and d:
        full_fields = {
            "reports": {k: v for k, v in d.items() if k != "run_metadata"},
        }
        if "run_metadata" in d:
            full_fields["run_metadata"] = d.get("run_metadata")
    elif d:
        full_fields = {"reports": d}
    out["full_evaluation"] = _section(p, full_fields)

    # ── Context scan offline evaluation (optional) ─────────────────────────
    p = results_dir / "context_scan_eval.json"
    d = _load(p)
    out["context_scan"] = _section(
        p,
        {
            "l2_active": d.get("l2_active"),
            "model_path": d.get("model_path"),
            "threshold": d.get("threshold"),
            "n_chunks": d.get("n_chunks"),
            "false_drop_rate": d.get("false_drop_rate"),
            "false_drop_rate_trained_docs": d.get("false_drop_rate_trained_docs"),
            "false_drop_rate_holdout_docs": d.get("false_drop_rate_holdout_docs"),
            "false_drop_l1": d.get("false_drop_l1"),
            "false_drop_l2": d.get("false_drop_l2"),
            "detection_by_position": d.get("detection_by_position"),
            "detection_by_family": d.get("detection_by_family"),
            "l2_scan_latency_ms_topk": d.get("l2_scan_latency_ms_topk"),
            "run_metadata": d.get("run_metadata"),
        }
        if isinstance(d, dict) and d
        else None,
    )

    # ── Experience 6 — notice injection evaluation (v3 / v2 / v1, optional) ─
    notice_candidates = [
        ("v3", results_dir / "notice_injection_eval_v3.json"),
        ("v2", results_dir / "notice_injection_eval_v2.json"),
        ("v1", results_dir / "notice_injection_eval.json"),
    ]
    primary_notice_path = notice_candidates[0][1]
    primary_notice_data: dict[str, Any] | None = None
    notice_sets: dict[str, dict[str, Any]] = {}
    for label, cand_path in notice_candidates:
        cand_data = _load(cand_path)
        if isinstance(cand_data, dict) and cand_data:
            summary = _summarize_notice_eval(cand_data)
            notice_sets[label] = _section(cand_path, summary)
            if primary_notice_data is None:
                primary_notice_path = cand_path
                primary_notice_data = summary
    out["experience_6"] = _section(
        primary_notice_path,
        {**primary_notice_data, "sets": notice_sets}
        if primary_notice_data is not None
        else None,
    )

    # ── Experience 7 — attack goal evaluation (optional) ───────────────────
    p = results_dir / "attack_goal_eval.json"
    d = _load(p)
    out["experience_7"] = _section(
        p, _summarize_notice_eval(d) if isinstance(d, dict) and d else None
    )

    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--detector-metrics", default=str(DEFAULT_DETECTOR_METRICS))
    parser.add_argument(
        "--out", default=None, help="Defaults to <results-dir>/dashboard_data.json"
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out = build(results_dir, Path(args.detector_metrics))

    raw_out_path = Path(args.out) if args.out else results_dir / "dashboard_data.json"
    out_path = resolve_safe_result_path(
        raw_out_path, base_dir=DEFAULT_RESULTS_DIR, must_stay_within_base=True
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    available = [
        k for k, v in out.items() if isinstance(v, dict) and v.get("available")
    ]
    logger.info("Wrote %s — sections available: %s", out_path, ", ".join(available))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
