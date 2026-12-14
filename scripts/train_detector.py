"""Train the injection detection classifier (Layer 2)."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment_utils import get_git_commit, resolve_safe_result_path
from models.detector.train import train
from src.utils import load_config, load_env

if __name__ == "__main__":
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/defense.yaml")
    parser.add_argument(
        "--no-wandb",
        dest="use_wandb",
        action="store_false",
        default=True,
        help="Disable Weights & Biases logging (also respects WANDB_DISABLED).",
    )
    parser.add_argument(
        "--resume",
        metavar="CHECKPOINT_DIR",
        default=None,
        help="Resume an interrupted run from a checkpoint-N directory. "
        "CAUTION (transformers 5.8): the resume path skips mBERT's legacy "
        "LayerNorm gamma/beta keys, so those weights are NOT restored; "
        "prefer a fresh run.",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Training seed (default 42)."
    )
    parser.add_argument(
        "--output-dir", default=None, help="Override the config's checkpoint directory."
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory with benign.json / all_attacks.json / ood*_eval.json.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Allow overwriting an existing <output_dir>/best_model checkpoint.",
    )
    args = parser.parse_args()

    detector_cfg = load_config(args.config)["detector"]
    resolved_output_dir = resolve_safe_result_path(
        args.output_dir or detector_cfg["output_dir"],
        base_dir=Path(__file__).resolve().parent.parent,
        must_stay_within_base=True,
    )
    best_model_dir = resolved_output_dir / "best_model"
    if best_model_dir.exists() and not args.force:
        sys.exit(
            f"Refusing to overwrite existing trained checkpoint at {best_model_dir}. "
            "Pass --force to retrain and overwrite."
        )

    train(
        args.config,
        use_wandb=args.use_wandb,
        resume_from_checkpoint=args.resume,
        seed=args.seed,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
    )

    resolved_data_dir = args.data_dir or str(
        Path(detector_cfg["training_data"]["benign"]["path"]).parent
    )
    run_metadata = {
        "git_commit": get_git_commit(),
        "run_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": args.config,
        "seed": args.seed if args.seed is not None else 42,
        "data_dir": resolved_data_dir,
        "output_dir": str(resolved_output_dir),
    }
    best_model_dir.mkdir(parents=True, exist_ok=True)
    (best_model_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
