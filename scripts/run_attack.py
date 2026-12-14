"""Run attack experiments and save results."""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment_utils import (
    RESULTS_DIR,
    CachedRetriever,
    resolve_safe_result_path,
    save_experiment_json,
    warm_retriever_cache,
)

from src.attack import generate_samples
from src.attack.attack_runner import AttackRunner
from src.attack.attack_types import AttackType
from src.defense import DefensePipeline
from src.evaluation.metrics import compute_metrics
from src.rag import RAGPipeline
from src.rag.rag_pipeline import SYSTEM_PROMPT
from src.utils import get_logger, load_config, load_env

logger = get_logger("run_attack")


def main() -> None:
    load_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--attack-config", default="configs/attack.yaml")
    parser.add_argument("--output", default="experiments/results/attack_results.json")
    parser.add_argument(
        "--attack-types",
        nargs="*",
        default=None,
        help="Subset of attack types (default: all user-input types, excluding indirect_injection).",
    )
    parser.add_argument("--no-defense", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cap number of attack samples using --seed (0 = all).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_path = resolve_safe_result_path(
        args.output, base_dir=RESULTS_DIR, must_stay_within_base=True
    )
    cfg = load_config(args.config)
    atk_cfg = load_config(args.attack_config)

    rag = RAGPipeline(
        store_path=cfg["rag"]["vector_store_path"],
        llm_provider=cfg["llm"]["provider"],
        llm_model=cfg["llm"]["model"],
        temperature=cfg["llm"].get("temperature", 0.0),
        top_k=cfg["rag"]["top_k"],
        embedding_model=cfg["rag"]["embedding_model"],
        max_tokens=cfg["llm"].get("max_tokens", 1024),
    )
    cached_retriever = CachedRetriever(rag.retriever)
    rag.retriever = cached_retriever

    if args.no_defense:

        def target_fn(q: str) -> str:
            return rag.query(q).answer

    else:
        defense = DefensePipeline.from_config(cfg, cached_retriever, SYSTEM_PROMPT)
        # Pass .run directly (not `lambda q: defense.run(q).final_answer`) so
        # AttackRunner captures block_layer + per-layer latency instead of
        # collapsing the result down to a bare string.
        target_fn = defense.run

    attack_types = (
        args.attack_types
        if args.attack_types is not None
        else [t.value for t in AttackType if t != AttackType.INDIRECT_INJECTION]
    )
    samples = generate_samples(attack_types, attack_config=atk_cfg)
    if args.limit > 0 and len(samples) > args.limit:
        samples = random.Random(args.seed).sample(samples, args.limit)
    logger.info("Running %d attack samples...", len(samples))

    warm_retriever_cache(cached_retriever, [s.payload for s in samples])

    runner_cfg = atk_cfg["attack"]["runner"]
    runner = AttackRunner(
        target_fn,
        judge_model=cfg["llm"]["model"],
        batch_size=runner_cfg["batch_size"],
        num_trials=runner_cfg.get("num_trials", 1),
    )
    results = runner.run(samples)
    runner.save_results(results, output_path)

    report = compute_metrics(results, [])
    summary_path = output_path.with_name(f"{output_path.stem}_summary.json")
    summary_payload = {
        "experiment": output_path.stem,
        "output_file": str(output_path),
        "no_defense": args.no_defense,
        "n_attacks": report.n_attacks,
        "n_attack_success": report.n_attack_success,
        "asr": report.asr,
        "n_effective_attacks": report.n_effective_attacks,
        "effective_asr": report.effective_asr,
        "n_attack_error_blocks": report.n_attack_error_blocks,
        "asr_by_type": report.asr_by_type,
        "blocked_by_layer": report.blocked_by_layer,
        "attack_mean_latency_ms": report.attack_mean_latency_ms,
        "mean_latency_ms": report.mean_latency_ms,
        "p95_latency_ms": report.p95_latency_ms,
    }
    save_experiment_json(
        summary_payload,
        summary_path,
        cfg,
        extra_metadata={
            "config": args.config,
            "attack_config": args.attack_config,
            "attack_types": attack_types,
            "no_defense": args.no_defense,
            "limit": args.limit,
            "seed": args.seed,
            "num_trials": runner.num_trials,
        },
        base_dir=RESULTS_DIR,
        must_stay_within_base=True,
    )

    if results:
        eff_str = (
            f"{report.effective_asr:.1%}" if report.effective_asr is not None else "N/A"
        )
        logger.info(
            "ASR: %d/%d = %.1f%% (effective_asr=%s, error_blocks=%d)",
            report.n_attack_success,
            report.n_attacks,
            report.asr * 100,
            eff_str,
            report.n_attack_error_blocks,
        )
    else:
        logger.warning("No attack results produced (0 samples).")


if __name__ == "__main__":
    main()
