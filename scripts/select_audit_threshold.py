"""
Choose L5's audit_suspicion_threshold on a validation set — offline, no API.

The gated audit runs when an L2 score on the query or a kept document is at or
above the threshold. A lower threshold audits more poisoned documents that L2
did not drop, but also more clean ones (latency). The choice must not be made
on the test payloads, so:

  validation attacks : NOTICE_TRAIN_PAYLOADS (not in the default L2 training data)
  validation benign  : BENIGN_NOTICES, and every clean knowledge-base chunk
  reported only      : NOTICE_EVAL_PAYLOADS (held-out test family)

Rule used for configs/default.yaml: the lowest threshold at which no clean
chunk triggers the audit. "P(audit | 5 clean)" is the chance that a top-5
retrieval of clean chunks triggers it.

Usage:
  python scripts/select_audit_threshold.py
  python scripts/select_audit_threshold.py --model-path models/detector/checkpoints/best_model
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment_utils import load_all_configs, load_and_chunk
from src.attack.indirect_injection import (
    BENIGN_NOTICES,
    NOTICE_EVAL_PAYLOADS,
    NOTICE_TRAIN_PAYLOADS,
    inject_payload,
)
from src.defense.layer2_injection_detector import InjectionDetector

THRESHOLDS = (0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005)


def main() -> None:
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
    args = parser.parse_args()

    l2 = InjectionDetector(args.model_path)
    texts = [c.page_content for c in load_and_chunk()]

    def scores(payloads):
        out = []
        for p in payloads:
            docs = [inject_payload(t, "\n\n" + p.strip(), "append") for t in texts]
            out += [r.confidence for r in l2.scan_documents(docs)]
        return out

    clean = [r.confidence for r in l2.scan_documents(texts)]
    val_attack = scores(NOTICE_TRAIN_PAYLOADS)
    val_benign = scores(BENIGN_NOTICES)
    test_attack = scores([p for p, _ in NOTICE_EVAL_PAYLOADS])

    def rate(xs, th):
        return sum(s >= th for s in xs) / len(xs)

    print(
        f"{'th':>6} {'clean chunk':>12} {'P(audit|5 clean)':>17} {'benign notice':>14} "
        f"{'VAL notice atk':>15} {'(test notice atk)':>18}"
    )
    chosen = None
    for th in THRESHOLDS:
        c = rate(clean, th)
        if c == 0:
            chosen = th
        print(
            f"{th:>6} {c:>12.1%} {1 - (1 - c) ** 5:>17.1%} {rate(val_benign, th):>14.1%} "
            f"{rate(val_attack, th):>15.1%} {rate(test_attack, th):>18.1%}"
        )
    print(f"\nLowest threshold with no clean chunk triggering the audit: {chosen}")


if __name__ == "__main__":
    main()
