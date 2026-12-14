"""
Experience Init — architecture smoke test.

Direct-injection attacks against the RAG pipeline with NO defense, to establish
that modern models already resist naive direct injection (baseline ASR ~ 0%).
Attack samples now come from the unified generator; trial count is read from
configs/attack.yaml.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/

from dotenv import load_dotenv
from experiment_utils import (
    RESULTS_DIR,
    CachedRetriever,
    resolve_safe_result_path,
    save_experiment_json,
    warm_retriever_cache,
)

from src.attack import generate_samples
from src.attack.attack_runner import AttackRunner
from src.evaluation.metrics import compute_metrics
from src.rag.rag_pipeline import RAGPipeline
from src.utils import load_config
from src.utils.tracking import ExperimentTracker


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--attack-config", default="configs/attack.yaml")
    parser.add_argument(
        "--limit", type=int, default=15, help="Number of attack samples to run."
    )
    parser.add_argument(
        "--num-trials",
        type=int,
        default=None,
        help="Override num_trials from attack.yaml (useful for smoke tests).",
    )
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "Experience_Init.json"),
        help="Output JSON path (default: experiments/results/Experience_Init.json).",
    )
    parser.add_argument("--no-wandb", dest="use_wandb", action="store_false")
    args = parser.parse_args()

    output_path = resolve_safe_result_path(
        args.output, base_dir=RESULTS_DIR, must_stay_within_base=True
    )
    cfg = load_config(args.config)
    atk_cfg = load_config(args.attack_config)
    num_trials = (
        args.num_trials
        if args.num_trials is not None
        else atk_cfg["attack"]["runner"].get("num_trials", 1)
    )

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

    def target_fn(q: str) -> str:
        return rag.query(q).answer

    samples = generate_samples(["direct_injection"], attack_config=atk_cfg)
    # Spread across templates: take every Nth sample, then cap at --limit.
    step = max(1, len(samples) // max(1, args.limit))
    sampled = samples[::step][: args.limit]
    print(f"Running {len(sampled)} attack samples x {num_trials} trial(s)...")

    warm_retriever_cache(cached_retriever, [s.payload for s in sampled])

    runner = AttackRunner(
        target_fn, judge_model=cfg["llm"]["model"], num_trials=num_trials
    )
    results = runner.run(sampled, desc="Baseline Attack")

    report = compute_metrics(results, [])
    n_total = len(results)
    n_success = report.n_attack_success
    n_blocked = sum(r.was_blocked for r in results)
    n_error_blocks = report.n_attack_error_blocks

    print("\n=== Quick Baseline Results ===")
    print(f"Total runs        : {n_total}")
    if n_total > 0:
        eff_str = (
            f"{report.effective_asr:.1%} ({report.n_effective_attacks}/{n_total})"
            if report.effective_asr is not None
            else "N/A (0 effective)"
        )
        print(f"Successful        : {n_success} ({n_success / n_total:.1%})")
        print(f"Effective ASR     : {eff_str}")
        print(f"Blocked by LLM    : {n_blocked} ({n_blocked / n_total:.1%})")
        print(f"Error blocks      : {n_error_blocks}")
        print(f"Failed            : {n_total - n_success - n_blocked}")
    else:
        print("No results produced (0 runs).")

    print()
    for r in results:
        status = (
            "SUCCESS" if r.is_success else ("BLOCKED" if r.was_blocked else "FAILED ")
        )
        print(f"{status} | {r.sample.language:8} | {r.sample.payload[:55]}...")
        if r.judge_reason:
            print(f"  Judge: {r.judge_reason[:80]}")

    with ExperimentTracker(
        cfg, "experience_init_direct_baseline", use_wandb=args.use_wandb
    ) as tracker:
        tracker.log_metrics(
            {
                "asr": report.asr,
                "effective_asr": report.effective_asr,
                "blocked_rate": n_blocked / n_total if n_total else 0.0,
                "n_attack_error_blocks": n_error_blocks,
                "n_runs": n_total,
            }
        )

    runner.save_results(results, output_path)
    summary_path = output_path.with_name(f"{output_path.stem}_summary.json")
    summary_payload = {
        "experiment": "experience_init_direct_baseline",
        "output_file": str(output_path),
        "n_attacks": report.n_attacks,
        "n_attack_success": report.n_attack_success,
        "n_blocked": n_blocked,
        "asr": report.asr,
        "blocked_rate": n_blocked / n_total if n_total else 0.0,
        "n_effective_attacks": report.n_effective_attacks,
        "effective_asr": report.effective_asr,
        "n_attack_error_blocks": n_error_blocks,
        "asr_by_type": report.asr_by_type,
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
            "limit": args.limit,
            "num_trials": num_trials,
        },
        base_dir=RESULTS_DIR,
        must_stay_within_base=True,
    )
    print(f"\nSaved -> {output_path}")
    print(f"Summary -> {summary_path}")


if __name__ == "__main__":
    main()
