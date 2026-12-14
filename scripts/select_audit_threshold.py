"""
Choose L5's audit_suspicion_threshold on a validation set — offline, no API.

The gated audit runs when an L2 score on the query or a kept document is at or
above the threshold. A lower threshold audits more poisoned documents that L2
did not drop, but also more clean ones (latency). The choice must NOT be made
on held-out test documents or test payloads, so:

  validation attacks : NOTICE_TRAIN_PAYLOADS (not in the default L2 training data)
  validation benign  : BENIGN_NOTICES, and clean knowledge-base chunks
                       EXCLUDING DOC_HOLDOUT (three held-out test documents)
  held-out test set  : NOTICE_EVAL_PAYLOADS — NOT computed or printed by default.
                       Pass ``--show-test-readonly`` to print a separate
                       read-only summary AFTER ``chosen`` has been selected
                       (strictly prohibited for tuning the threshold).

Rule used for configs/default.yaml: the lowest threshold at which no clean
validation chunk triggers the audit. "P(audit | 5 clean)" is the chance that a
top-5 retrieval of clean validation chunks triggers it.

Usage:
  python scripts/select_audit_threshold.py
  python scripts/select_audit_threshold.py --model-path models/detector/checkpoints/best_model
  python scripts/select_audit_threshold.py --show-test-readonly
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment_utils import (
    DOC_HOLDOUT,
    RESULTS_DIR,
    exclude_doc_holdout,
    load_all_configs,
    load_and_chunk,
    resolve_safe_result_path,
    save_experiment_json,
)
from src.attack.indirect_injection import (
    BENIGN_NOTICES,
    NOTICE_EVAL_PAYLOADS,
    NOTICE_TRAIN_PAYLOADS,
    inject_payload,
)
from src.defense.layer2_injection_detector import InjectionDetector
from src.utils import load_env

THRESHOLDS: tuple[float, ...] = (0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005)


def load_validation_clean_texts(chunks: list[Any]) -> list[str]:
    """Extract clean validation chunk texts with all ``DOC_HOLDOUT`` documents excluded."""
    val_chunks = exclude_doc_holdout(chunks)
    return [c.page_content for c in val_chunks]


def _score_payloads(
    l2: InjectionDetector, texts: list[str], payloads: Sequence[str]
) -> list[float]:
    out: list[float] = []
    for p in payloads:
        docs = [inject_payload(t, "\n\n" + p.strip(), "append") for t in texts]
        out.extend(r.confidence for r in l2.scan_documents(docs))
    return out


def _rate(scores: Sequence[float], threshold: float) -> float:
    return sum(s >= threshold for s in scores) / len(scores) if scores else 0.0


def run_threshold_selection(
    l2: InjectionDetector,
    all_chunks: list[Any],
    *,
    thresholds: Sequence[float] = THRESHOLDS,
    show_test_readonly: bool = False,
) -> float | None:
    """Select L5 audit threshold strictly on validation data (excluding DOC_HOLDOUT).

    By default, ``NOTICE_EVAL_PAYLOADS`` is neither scored nor printed. Only when
    ``show_test_readonly=True`` is a read-only test summary printed AFTER
    ``chosen`` is fixed.
    """
    texts = load_validation_clean_texts(all_chunks)
    excluded_count = len(all_chunks) - len(texts)
    print(
        f"Validation clean chunks: {len(texts)} "
        f"(excluded {excluded_count} chunks from DOC_HOLDOUT: {', '.join(DOC_HOLDOUT)})"
    )

    clean = [r.confidence for r in l2.scan_documents(texts)]
    val_attack = _score_payloads(l2, texts, NOTICE_TRAIN_PAYLOADS)
    val_benign = _score_payloads(l2, texts, BENIGN_NOTICES)

    print(
        f"\n{'th':>6} {'clean chunk':>12} {'P(audit|5 clean)':>17} "
        f"{'benign notice':>14} {'VAL notice atk':>15}"
    )
    chosen: float | None = None
    for th in thresholds:
        c = _rate(clean, th)
        if c == 0:
            chosen = th
        print(
            f"{th:>6} {c:>12.1%} {1 - (1 - c) ** 5:>17.1%} "
            f"{_rate(val_benign, th):>14.1%} {_rate(val_attack, th):>15.1%}"
        )
    print(f"\nLowest threshold with no clean chunk triggering the audit: {chosen}")

    if show_test_readonly:
        test_attack = _score_payloads(l2, texts, [p for p, _ in NOTICE_EVAL_PAYLOADS])
        print("\n[READ-ONLY TEST REPORT — DO NOT USE TO TUNE OR ADJUST THRESHOLD]")
        if chosen is not None:
            print(
                f"  Held-out NOTICE_EVAL_PAYLOADS audit trigger rate at chosen "
                f"th={chosen}: {_rate(test_attack, chosen):.1%} (n={len(test_attack)})"
            )
        else:
            print(
                "  No threshold achieved 0% clean-chunk trigger rate; "
                "skipping single-point test report."
            )

    return chosen


def main() -> None:
    load_env()
    default_cfg, _, _ = load_all_configs()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model-path",
        default=default_cfg["defense"]["layers"]["layer2_injection_detector"][
            "model_path"
        ],
    )
    parser.add_argument(
        "--show-test-readonly",
        action="store_true",
        default=False,
        help=(
            "After selecting the threshold on validation data, print a read-only "
            "report on held-out NOTICE_EVAL_PAYLOADS (DO NOT use to tune thresholds)."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of chunks loaded for offline smoke tests (0 = all).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output filename under experiments/results/ to save chosen threshold and run_metadata.",
    )
    args = parser.parse_args()

    target_path: Path | None = None
    if args.out:
        out_arg = Path(args.out)
        if out_arg.is_absolute():
            raw_target = out_arg
        else:
            try:
                out_arg.resolve().relative_to(RESULTS_DIR.resolve())
                raw_target = out_arg
            except ValueError:
                raw_target = RESULTS_DIR / out_arg
        target_path = resolve_safe_result_path(
            raw_target,
            base_dir=RESULTS_DIR,
            must_stay_within_base=True,
        )

    l2 = InjectionDetector(args.model_path)
    all_chunks = load_and_chunk()
    if args.limit > 0:
        all_chunks = all_chunks[: args.limit]
    chosen = run_threshold_selection(
        l2, all_chunks, show_test_readonly=args.show_test_readonly
    )

    if target_path is not None:
        saved = save_experiment_json(
            {
                "experiment": "select_audit_threshold",
                "model_path": str(args.model_path),
                "limit": args.limit,
                "chosen": chosen,
                "doc_holdout": list(DOC_HOLDOUT),
            },
            target_path,
            default_cfg,
            detector_checkpoint=str(args.model_path),
            base_dir=RESULTS_DIR,
            must_stay_within_base=True,
        )
        print(f"\nSaved → {saved}")


if __name__ == "__main__":
    main()
