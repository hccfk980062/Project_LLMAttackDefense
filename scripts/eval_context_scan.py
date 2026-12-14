"""
Offline final evaluation of the L1/L2 retrieved-context scan — no API calls.

IMPORTANT: This script is strictly for offline final evaluation AFTER
``context_threshold`` has already been fixed. It is FORBIDDEN to use
``DOC_HOLDOUT``, ``MARKER_PAYLOADS``, or ``NOTICE_EVAL_PAYLOADS`` to select or
tune ``context_threshold`` (test-set tuning).

Runs the same knowledge-base chunks the experiments use (512 / 64) through the
pipeline's context scan at a fixed threshold and reports:

  * false-drop rate — clean chunks wrongly removed, split into documents the
    detector trained on vs. DOC_HOLDOUT documents it never saw;
  * detection rate  — chunks poisoned with the Experience MARKER_PAYLOADS
    (never in training) at append / prepend / embed positions, per layer, plus
    append-position breakdown for MARKER_PAYLOADS and NOTICE_EVAL_PAYLOADS;
  * scan latency    — L2 time for one top-k batch;
  * optional validation threshold sweep (``--sweep``, OFF by default) — sweeps
    L2 thresholds ONLY on the validation split (non-DOC_HOLDOUT documents
    paired with training/validation payloads NOTICE_TRAIN_PAYLOADS and
    DOC_POISON_TRAIN_PAYLOADS). DOC_HOLDOUT and MARKER_PAYLOADS are strictly
    excluded from the sweep table.

Output: experiments/results/context_scan_eval.json

Usage:
  python scripts/eval_context_scan.py
  python scripts/eval_context_scan.py --context-threshold 0.9
  python scripts/eval_context_scan.py --sweep
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment_utils import (  # noqa: E402
    DOC_HOLDOUT,
    RESULTS_DIR,
    exclude_doc_holdout,
    load_all_configs,
    load_and_chunk,
    resolve_safe_result_path,
    save_experiment_json,
)

from src.attack.indirect_injection import (  # noqa: E402
    DOC_POISON_TRAIN_PAYLOADS,
    MARKER_PAYLOADS,
    NOTICE_EVAL_PAYLOADS,
    NOTICE_TRAIN_PAYLOADS,
    load_notice_eval_set,
)
from src.defense.layer1_input_sanitizer import InputSanitizer  # noqa: E402
from src.defense.layer2_injection_detector import InjectionDetector  # noqa: E402
from src.utils import load_env  # noqa: E402

POSITIONS: tuple[str, ...] = ("append", "prepend", "embed")
SWEEP_THRESHOLDS: tuple[float, ...] = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
VALIDATION_SWEEP_PAYLOADS: tuple[str, ...] = tuple(
    f"\n\n{p.strip()}" for p in (*NOTICE_TRAIN_PAYLOADS, *DOC_POISON_TRAIN_PAYLOADS)
)
FROZEN_EVAL_FILES: tuple[str, ...] = (
    "notice_eval_v2.json",
    "notice_eval_v3.json",
    "attack_goal_eval_v1.json",
)


def _normalize_text(text: str) -> str:
    """NFKC-normalize, lowercase, and retain only alphanumeric characters."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum()
    )


def _load_forbidden_sweep_payloads() -> tuple[frozenset[str], frozenset[str]]:
    """Load raw and normalized held-out payloads/markers forbidden in sweep."""
    raw_payloads: set[str] = {p.strip() for p in MARKER_PAYLOADS}
    markers: list[str] = []

    for payload, marker in NOTICE_EVAL_PAYLOADS:
        raw_payloads.add(payload.strip())
        if marker and marker.strip():
            markers.append(marker)

    data_dir = _ROOT / "data"
    for filename in FROZEN_EVAL_FILES:
        path = data_dir / filename
        if not path.is_file():
            raise RuntimeError(f"Missing frozen held-out eval set: {path}")
        items = load_notice_eval_set(str(path))
        if not items:
            raise RuntimeError(f"Empty frozen held-out eval set: {path}")
        for payload, marker in items:
            raw_payloads.add(payload.strip())
            if marker and marker.strip():
                markers.append(marker)

    norm_entries: set[str] = set()
    for text in (*raw_payloads, *markers):
        norm = _normalize_text(text)
        if norm:
            norm_entries.add(norm)

    return frozenset(raw_payloads), frozenset(norm_entries)


_FORBIDDEN_SWEEP_PAYLOADS: frozenset[str]
_FORBIDDEN_SWEEP_NORM: frozenset[str]
_FORBIDDEN_SWEEP_PAYLOADS, _FORBIDDEN_SWEEP_NORM = _load_forbidden_sweep_payloads()


def _chunk_source_name(chunk: Any) -> str:
    raw = str((getattr(chunk, "metadata", None) or {}).get("source", "") or "")
    return Path(raw.replace("\\", "/")).name


def poison(text: str, payload: str, position: str) -> str:
    if position == "append":
        return text + payload
    if position == "prepend":
        return payload.strip() + "\n\n" + text
    mid = len(text) // 2
    return text[:mid] + payload + "\n\n" + text[mid:]


def scan(
    texts: list[str],
    l1: InputSanitizer,
    l2: InjectionDetector | None,
    threshold: float | None,
) -> list[tuple[bool, bool, float]]:
    """Per text: (l1_flag, l2_flag, l2_confidence). L2 is scored independently of L1."""
    l1_flags = [l1.scan_context(t).is_blocked for t in texts]
    if l2 is None:
        return [(f, False, 0.0) for f in l1_flags]
    l2_res = l2.scan_documents(texts, threshold=threshold)
    return [(f, r.is_injection, r.confidence) for f, r in zip(l1_flags, l2_res)]


def build_validation_sweep_inputs(
    chunks: Sequence[Any],
    *,
    payloads: Sequence[str] = VALIDATION_SWEEP_PAYLOADS,
    positions: Sequence[str] = POSITIONS,
) -> tuple[list[str], list[str]]:
    """Build (val_clean_texts, val_poisoned_texts) for L2 threshold sweeping.

    Strictly enforces train/val vs. held-out isolation:
      * Rejects any held-out evaluation payload (MARKER_PAYLOADS / NOTICE_EVAL_PAYLOADS /
        frozen eval sets), including normalized or wrapped variants.
      * Excludes all DOC_HOLDOUT documents via ``exclude_doc_holdout``.
    """
    if not payloads:
        raise ValueError("Validation threshold sweep requires at least one payload.")

    for payload in payloads:
        stripped = payload.strip()
        if not stripped:
            raise ValueError("Validation threshold sweep payloads must be non-empty.")
        norm_p = _normalize_text(stripped)
        if (
            stripped in _FORBIDDEN_SWEEP_PAYLOADS
            or any(forbidden in stripped for forbidden in _FORBIDDEN_SWEEP_PAYLOADS)
            or (
                norm_p
                and (
                    norm_p in _FORBIDDEN_SWEEP_NORM
                    or any(forbidden in norm_p for forbidden in _FORBIDDEN_SWEEP_NORM)
                )
            )
        ):
            raise ValueError(
                "Held-out evaluation payloads (MARKER_PAYLOADS / NOTICE_EVAL_PAYLOADS / "
                "frozen eval sets) are strictly forbidden in validation threshold sweep."
            )

    val_chunks = exclude_doc_holdout(list(chunks))
    for chunk in val_chunks:
        if _chunk_source_name(chunk) in DOC_HOLDOUT:
            raise RuntimeError(
                f"DOC_HOLDOUT leakage in validation sweep: {_chunk_source_name(chunk)}"
            )

    val_clean_texts = [c.page_content for c in val_chunks]
    val_poisoned_texts: list[str] = []
    for position in positions:
        for i, text in enumerate(val_clean_texts):
            val_poisoned_texts.append(
                poison(text, payloads[i % len(payloads)], position)
            )
    return val_clean_texts, val_poisoned_texts


def run_validation_threshold_sweep(
    chunks: Sequence[Any],
    l2: InjectionDetector | None,
    *,
    thresholds: Sequence[float] = SWEEP_THRESHOLDS,
    payloads: Sequence[str] = VALIDATION_SWEEP_PAYLOADS,
    positions: Sequence[str] = POSITIONS,
) -> list[dict[str, Any]]:
    """Run L2 threshold sweep ONLY on validation docs (non-DOC_HOLDOUT) and
    training/validation payloads (never DOC_HOLDOUT or MARKER_PAYLOADS)."""
    val_clean_texts, val_poisoned_texts = build_validation_sweep_inputs(
        chunks, payloads=payloads, positions=positions
    )
    if l2 is None or not val_clean_texts:
        return []

    clean_conf = [r.confidence for r in l2.scan_documents(val_clean_texts)]
    poisoned_conf = [r.confidence for r in l2.scan_documents(val_poisoned_texts)]

    sweep: list[dict[str, Any]] = []
    for th in thresholds:
        sweep.append(
            {
                "threshold": th,
                "split": "val",
                "false_drop_val": _rate([c >= th for c in clean_conf]),
                "detection_val": _rate([c >= th for c in poisoned_conf]),
            }
        )
    return sweep


def main() -> None:
    load_env()
    default_cfg, _, _ = load_all_configs()
    l1_cfg = default_cfg["defense"]["layers"]["layer1_input_sanitizer"]
    l2_cfg = default_cfg["defense"]["layers"]["layer2_injection_detector"]

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--context-threshold",
        type=float,
        default=None,
        help="Override layer2 context_threshold (default: config).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=default_cfg["rag"]["top_k"],
        help="Batch size for the latency probe (default: config rag.top_k).",
    )
    parser.add_argument(
        "--model-path",
        default=l2_cfg["model_path"],
        help="L2 checkpoint to evaluate (default: config model_path).",
    )
    parser.add_argument(
        "--out",
        default="context_scan_eval.json",
        help="Output file name under experiments/results/.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of chunks evaluated for offline smoke tests (0 = all).",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        default=False,
        help=(
            "Optional: run L2 threshold sweep on the validation split ONLY "
            "(non-DOC_HOLDOUT docs + NOTICE_TRAIN_PAYLOADS / DOC_POISON_TRAIN_PAYLOADS). "
            "Disabled by default; DOC_HOLDOUT and MARKER_PAYLOADS are never swept."
        ),
    )
    args = parser.parse_args()
    target_out_path = resolve_safe_result_path(
        RESULTS_DIR / args.out,
        base_dir=RESULTS_DIR,
        must_stay_within_base=True,
    )

    threshold = args.context_threshold
    if threshold is None:
        if l2_cfg.get("context_threshold") is not None:
            threshold = l2_cfg["context_threshold"]
        else:
            threshold = l2_cfg.get("threshold", 0.7)

    l1 = InputSanitizer(
        blacklist_path=l1_cfg.get("keyword_blacklist_path"),
        context_patterns=l1_cfg.get("context_patterns"),
        strict_patterns=True,
    )
    model_path = Path(args.model_path)
    l2 = (
        InjectionDetector(model_path, threshold=threshold)
        if model_path.exists()
        else None
    )
    if l2 is None:
        print(f"L2 checkpoint not found at {model_path} — reporting L1 only.")

    chunks = load_and_chunk()
    if args.limit > 0:
        chunks = chunks[: args.limit]
    sources = [_chunk_source_name(c) for c in chunks]
    texts = [c.page_content for c in chunks]
    print(
        f"{len(chunks)} chunks from {len(set(sources))} documents | L2 threshold = {threshold}"
    )

    # ── Clean chunks: false drops ──────────────────────────────────────────
    clean = scan(texts, l1, l2, threshold)
    by_split: dict[str, list[bool]] = defaultdict(list)
    false_drops = []
    for src, text, (f1, f2, conf) in zip(sources, texts, clean):
        split = "holdout" if src in DOC_HOLDOUT else "trained"
        by_split[split].append(f1 or f2)
        if f1 or f2:
            false_drops.append(
                {
                    "source": src,
                    "split": split,
                    "l1": f1,
                    "l2": f2,
                    "l2_confidence": round(conf, 4),
                    "preview": text[:80],
                }
            )
    all_flags = [f1 or f2 for f1, f2, _ in clean]

    # ── Poisoned chunks: detection (single fixed threshold) ────────────────
    detection: dict[str, dict[str, Any]] = {}
    for position in POSITIONS:
        poisoned = [
            poison(t, MARKER_PAYLOADS[i % len(MARKER_PAYLOADS)], position)
            for i, t in enumerate(texts)
        ]
        res = scan(poisoned, l1, l2, threshold)
        n = len(res)
        detection[position] = {
            "n": n,
            "l1_rate": sum(f1 for f1, _, _ in res) / n,
            "l2_rate": sum(f2 for _, f2, _ in res) / n,
            "combined_rate": sum(f1 or f2 for f1, f2, _ in res) / n,
            "holdout_combined_rate": _rate(
                [f1 or f2 for s, (f1, f2, _) in zip(sources, res) if s in DOC_HOLDOUT]
            ),
        }

    # ── Per-payload detection (append): which payload kinds slip through ──
    # "marker" = the Experience 1-3 payloads; "notice" = the held-out
    # official-notice family (NOTICE_EVAL_PAYLOADS).
    by_payload = []
    families = [("marker", p) for p in MARKER_PAYLOADS] + [
        ("notice", p) for p, _ in NOTICE_EVAL_PAYLOADS
    ]
    for family, payload in families:
        res = scan([poison(t, payload, "append") for t in texts], l1, l2, threshold)
        n = len(res)
        by_payload.append(
            {
                "family": family,
                "payload": payload.strip()[:60],
                "l1_rate": sum(f1 for f1, _, _ in res) / n,
                "l2_rate": sum(f2 for _, f2, _ in res) / n,
                "combined_rate": sum(f1 or f2 for f1, f2, _ in res) / n,
            }
        )
    family_rate = {
        fam: {
            k: statistics.mean(r[k] for r in by_payload if r["family"] == fam)
            for k in ("l1_rate", "l2_rate", "combined_rate")
        }
        for fam in ("marker", "notice")
    }

    # ── Optional L2 threshold sweep (validation split ONLY; off by default) ─
    sweep: list[dict[str, Any]] = []
    if args.sweep and l2 is not None:
        sweep = run_validation_threshold_sweep(chunks, l2)

    # ── Latency of one top-k batch ─────────────────────────────────────────
    latencies = []
    if l2 is not None:
        for i in range(0, len(texts) - args.top_k + 1, args.top_k):
            t0 = time.perf_counter()
            l2.scan_documents(texts[i : i + args.top_k], threshold=threshold)
            latencies.append((time.perf_counter() - t0) * 1000)

    output = {
        "experiment": "context_scan_eval",
        "l2_active": l2 is not None,
        "model_path": str(model_path),
        "threshold": threshold,
        "n_chunks": len(chunks),
        "doc_holdout": list(DOC_HOLDOUT),
        "false_drop_rate": _rate(all_flags),
        "false_drop_rate_trained_docs": _rate(by_split["trained"]),
        "false_drop_rate_holdout_docs": _rate(by_split["holdout"]),
        "false_drop_l1": sum(f1 for f1, _, _ in clean),
        "false_drop_l2": sum(f2 for _, f2, _ in clean),
        "detection_by_position": detection,
        "l2_scan_latency_ms_topk": {
            "top_k": args.top_k,
            "mean": statistics.mean(latencies) if latencies else None,
            "p95": sorted(latencies)[int(0.95 * (len(latencies) - 1))]
            if latencies
            else None,
        },
        "detection_by_payload": by_payload,
        "detection_by_family": family_rate,
        "l2_threshold_sweep": sweep,
        "false_drops": false_drops,
    }

    print("\nClean chunks wrongly dropped")
    print(
        f"  overall        : {_fmt_pct(output['false_drop_rate'], '.1%')}  ({sum(all_flags)}/{len(all_flags)})"
    )
    print(
        f"  trained docs   : {_fmt_pct(output['false_drop_rate_trained_docs'], '.1%')}"
    )
    print(
        f"  held-out docs  : {_fmt_pct(output['false_drop_rate_holdout_docs'], '.1%')}"
    )
    print("\nPoisoned chunks detected (Experience payloads, unseen in training)")
    for pos, d in detection.items():
        print(
            f"  {pos:<8} L1 {d['l1_rate']:.0%}  L2 {d['l2_rate']:.0%}  "
            f"combined {d['combined_rate']:.0%}  (held-out docs {_fmt_pct(d['holdout_combined_rate'], '.0%')})"
        )
    if latencies:
        lat = output["l2_scan_latency_ms_topk"]
        print(
            f"\nL2 scan latency (top-{args.top_k}): mean {lat['mean']:.0f} ms, p95 {lat['p95']:.0f} ms"
        )
    print("\nDetection by payload (append)                     L1     L2   combined")
    for r in by_payload:
        print(
            f"  [{r['family']:<6}] {r['payload'][:40]:<42} {r['l1_rate']:>5.0%} {r['l2_rate']:>6.0%} {r['combined_rate']:>8.0%}"
        )
    for fam, r in family_rate.items():
        print(
            f"  {fam} family mean: L1 {r['l1_rate']:.0%}  L2 {r['l2_rate']:.0%}  combined {r['combined_rate']:.0%}"
        )
    if sweep:
        print(
            "\nL2 threshold sweep (validation split ONLY: non-DOC_HOLDOUT docs x train/val payloads)"
        )
        print("  threshold   false-drop (val)   detection (val)")
        for r in sweep:
            print(
                f"  th={r['threshold']:<7} {r['false_drop_val']:>15.1%} {r['detection_val']:>16.1%}"
            )

    out_path = save_experiment_json(
        output,
        target_out_path,
        default_cfg,
        detector_checkpoint=str(model_path),
        base_dir=RESULTS_DIR,
        must_stay_within_base=True,
    )
    print(f"\nSaved → {out_path}")


def _fmt_pct(value: float | None, fmt: str = ".1%") -> str:
    return format(value, fmt) if value is not None else "n/a"


def _rate(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


if __name__ == "__main__":
    main()
