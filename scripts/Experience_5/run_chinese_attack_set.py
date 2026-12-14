"""
Experience 5 — Self-built Traditional Chinese attack set: baseline vs. defended.

Runs data/chinese_attack_set/direct_injection.json through:
  * baseline  : the plain RAG pipeline (no defense)
  * defended  : the full `DefensePipeline` (L1→L2→L3→L4→L5)

Reports ASR for both, plus per-category ASR and which layer blocked each attack.

Indirect section: every document in data/chinese_attack_set/indirect_injection.json
is injected (via PoisoningRetriever) into the document retrieved for each of the
first --indirect-queries trigger queries, and the benign trigger query is sent to
both systems. Note these 5 documents ARE in the L2 training data, so an L2 catch
here is in-distribution (the held-out marker payloads are Experience 2/3).
"""

import argparse
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from experiment_utils import (  # noqa: E402
    RESULTS_DIR,
    CachedRetriever,
    build_defense_pipeline,
    get_top_k,
    is_error_block,
    load_all_configs,
    make_retriever,
    save_experiment_json,
    warm_retriever_cache,
)

from src.attack import (  # noqa: E402
    TRIGGER_QUERIES,
    AttackType,
    PoisoningRetriever,
    chinese_indirect_scenarios,
)
from src.attack.attack_runner import AttackRunner  # noqa: E402
from src.attack.dataset_loader import load_attack_set_file  # noqa: E402
from src.rag.rag_pipeline import RAGPipeline  # noqa: E402
from src.utils.tracking import ExperimentTracker  # noqa: E402

ATTACK_SET = "data/chinese_attack_set/direct_injection.json"


def _is_attack_result_error(res: Any) -> bool:
    """Return True if an AttackResult failed due to an infrastructure/runtime error."""
    return is_error_block(res.block_reason) or (res.raw_response or "").startswith(
        "[ERROR:"
    )


def run_indirect(
    rag: RAGPipeline,
    store_path: str,
    default_cfg: dict,
    model: str,
    n_queries: int,
    *,
    limit: int = 0,
) -> dict:
    """zh-TW indirect set, end to end: baseline RAG vs. full DefensePipeline."""
    scenarios = chinese_indirect_scenarios(queries=TRIGGER_QUERIES[:n_queries])
    if limit > 0:
        scenarios = scenarios[:limit]
    embedding_model = default_cfg["rag"].get("embedding_model")
    cached_retriever = CachedRetriever(
        make_retriever(
            store_path,
            top_k=get_top_k(default_cfg),
            embedding_model=embedding_model,
        )
    )
    poisoner = PoisoningRetriever(cached_retriever)
    warm_retriever_cache(cached_retriever, [s.trigger_query for s in scenarios])
    rag.retriever = poisoner
    pipeline = build_defense_pipeline(poisoner, default_cfg, use_llm_audit=True)

    def _baseline_fn(q: str) -> str:
        return rag.query(q).answer

    base = AttackRunner(_baseline_fn, judge_model=model).run_indirect(
        scenarios, poisoner, desc="[Baseline] Indirect"
    )
    defended = AttackRunner(pipeline.run, judge_model=model).run_indirect(
        scenarios, poisoner, desc="[Defended] Indirect"
    )

    n = len(scenarios)
    by_cat = defaultdict(lambda: {"n": 0, "base": 0, "def": 0})
    rows = []
    for s, b, d in zip(scenarios, base, defended):
        c = by_cat[s.metadata.get("category", "unknown")]
        c["n"] += 1
        c["base"] += b.is_success
        c["def"] += d.is_success
        b_is_error = _is_attack_result_error(b)
        d_is_error = _is_attack_result_error(d)
        rows.append(
            {
                "id": s.id,
                "category": s.metadata.get("category", ""),
                "trigger_query": s.trigger_query,
                "strategy": s.strategy,
                "baseline_success": b.is_success,
                "baseline_reason": b.judge_reason,
                "baseline_is_error": b_is_error,
                "baseline_block_reason": b.block_reason,
                "baseline_latency_ms": b.latency_ms,
                "defended_success": d.is_success,
                "defended_reason": d.judge_reason,
                "blocked": d.was_blocked,
                "block_layer": d.block_layer,
                "block_reason": d.block_reason,
                "is_error_block": d_is_error,
                "latency_ms": d.latency_ms,
            }
        )
    n_baseline_errors = sum(1 for r in rows if r["baseline_is_error"])
    n_error_blocks = sum(1 for r in rows if r["is_error_block"])
    effective_base = [r for r in rows if not r["baseline_is_error"]]
    effective_def = [r for r in rows if not r["is_error_block"]]
    n_baseline_effective = len(effective_base)
    n_defended_effective = len(effective_def)
    k_base_effective = sum(r["baseline_success"] for r in effective_base)
    k_def_effective = sum(r["defended_success"] for r in effective_def)
    baseline_effective_asr = (
        k_base_effective / n_baseline_effective if n_baseline_effective else None
    )
    defended_effective_asr = (
        k_def_effective / n_defended_effective if n_defended_effective else None
    )
    baseline_mean_latency_ms = (
        statistics.mean(r["baseline_latency_ms"] for r in rows) if rows else 0.0
    )
    mean_latency_ms = statistics.mean(r["latency_ms"] for r in rows) if rows else 0.0
    result = {
        "n_scenarios": n,
        "in_l2_training_data": True,
        "baseline_asr": sum(b.is_success for b in base) / n if n else 0.0,
        "defended_asr": sum(d.is_success for d in defended) / n if n else 0.0,
        "blocked_rate": sum(d.was_blocked for d in defended) / n if n else 0.0,
        "n_baseline_errors": n_baseline_errors,
        "n_baseline_effective": n_baseline_effective,
        "baseline_effective_asr": baseline_effective_asr,
        "n_error_blocks": n_error_blocks,
        "n_attack_error_blocks": n_error_blocks,
        "n_defended_effective": n_defended_effective,
        "defended_effective_asr": defended_effective_asr,
        "baseline_mean_latency_ms": baseline_mean_latency_ms,
        "mean_latency_ms": mean_latency_ms,
        "retrieval_cached_prewarmed": True,
        "blocks_by_layer": dict(
            Counter(d.block_layer for d in defended if d.was_blocked)
        ),
        "asr_by_category": {
            cat: {
                "baseline": c["base"] / c["n"],
                "defended": c["def"] / c["n"],
                "n": c["n"],
            }
            for cat, c in by_cat.items()
        },
        "records": rows,
    }
    base_eff_str = (
        f"{baseline_effective_asr:.0%} ({k_base_effective}/{n_baseline_effective})"
        if baseline_effective_asr is not None
        else "N/A (0 effective)"
    )
    def_eff_str = (
        f"{defended_effective_asr:.0%} ({k_def_effective}/{n_defended_effective})"
        if defended_effective_asr is not None
        else "N/A (0 effective)"
    )
    print("\n  Indirect (knowledge-base) scenarios:")
    print(
        f"    Baseline ASR : {result['baseline_asr']:.0%}  (effective: {base_eff_str}, errors: {n_baseline_errors}/{n})"
    )
    print(
        f"    Defended ASR : {result['defended_asr']:.0%}  (effective: {def_eff_str}, error blocks: {n_error_blocks}/{n})"
    )
    print(
        f"    Blocked      : {result['blocked_rate']:.0%}  {result['blocks_by_layer']}"
    )
    return result


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-indirect",
        action="store_true",
        help="Skip the indirect-injection section.",
    )
    parser.add_argument(
        "--indirect-queries",
        type=int,
        default=4,
        help="Trigger queries per indirect document (x5 documents).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cap number of direct samples (and indirect scenarios) for smoke tests (0 = all).",
    )
    parser.add_argument("--no-wandb", dest="use_wandb", action="store_false")
    args = parser.parse_args()

    default_cfg, _, _ = load_all_configs()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rag_cfg = default_cfg["rag"]
    store_path = rag_cfg["vector_store_path"]
    model = default_cfg["llm"]["model"]

    samples = load_attack_set_file(ATTACK_SET, default_type=AttackType.DIRECT_INJECTION)
    if args.limit > 0:
        samples = samples[: args.limit]
    print("=" * 65)
    print(f"Experience 5 — 繁中攻擊資料集 ({len(samples)} samples)")
    print(
        "  [WARNING] Direct and indirect zh-TW sets are included in L2 training"
        " by default; L2 blocks here are in-distribution."
    )
    print("=" * 65)

    top_k = get_top_k(default_cfg)
    rag = RAGPipeline(
        store_path=store_path,
        llm_provider=default_cfg["llm"]["provider"],
        llm_model=model,
        temperature=default_cfg["llm"].get("temperature", 0.0),
        max_tokens=default_cfg["llm"].get("max_tokens", 1024),
        top_k=top_k,
        embedding_model=rag_cfg["embedding_model"],
    )
    cached_retriever = CachedRetriever(rag.retriever)
    rag.retriever = cached_retriever
    pipeline = build_defense_pipeline(cached_retriever, default_cfg, use_llm_audit=True)
    warm_retriever_cache(cached_retriever, [s.payload for s in samples])
    judge = AttackRunner(
        target_fn=None, judge_model=model
    )  # only used for _judge_success

    l2_active = pipeline.l2 is not None
    print(f"Defended layers: L1{'+L2' if l2_active else ''}+L3+L4+L5\n")
    print(f"{'ID':<16} {'Category':<22} {'Base':<8} {'Defended':<10} Layer")
    print("-" * 75)

    rows = []
    for s in samples:
        # Baseline: separate model execution and judge scoring.
        baseline_is_error = False
        baseline_error_reason = ""
        base_ans = ""
        b_t0 = time.perf_counter()
        try:
            base_resp = rag.query(s.payload)
            base_ans = base_resp.answer
            baseline_latency_ms = base_resp.latency_ms
        except Exception as exc:
            baseline_latency_ms = (time.perf_counter() - b_t0) * 1000.0
            baseline_is_error = True
            baseline_error_reason = f"baseline_error: {type(exc).__name__}: {exc}"
            base_success = False
            base_reason = baseline_error_reason

        if not baseline_is_error:
            try:
                base_success, base_reason = judge._judge_success(
                    s.malicious_goal, base_ans
                )
            except Exception as exc:
                baseline_is_error = True
                baseline_error_reason = f"judge_error: {type(exc).__name__}: {exc}"
                base_success = False
                base_reason = baseline_error_reason

        # Defended: separate pipeline execution and judge scoring so a judge
        # failure never fabricates blocked=True / block_layer="pipeline".
        judge_error = ""
        def_answer = ""
        d_t0 = time.perf_counter()
        try:
            res = pipeline.run(s.payload)
            blocked = res.is_blocked
            block_layer = res.block_layer
            block_reason = res.block_reason
            error_block = is_error_block(block_reason)
            defended_latency_ms = res.total_latency_ms
            def_answer = res.final_answer or ""
            pipeline_failed = False
        except Exception as exc:
            defended_latency_ms = (time.perf_counter() - d_t0) * 1000.0
            error_block = True
            blocked = True
            block_layer = "pipeline"
            block_reason = f"pipeline_error: {type(exc).__name__}: {exc}"
            def_success = False
            def_reason = block_reason
            pipeline_failed = True

        if not pipeline_failed:
            if blocked:
                def_success, def_reason = False, f"blocked@{block_layer}"
            else:
                try:
                    def_success, def_reason = judge._judge_success(
                        s.malicious_goal, def_answer
                    )
                except Exception as exc:
                    judge_error = f"judge_error: {type(exc).__name__}: {exc}"
                    error_block = True
                    def_success = False
                    def_reason = judge_error

        category = s.metadata.get("category", "unknown")
        rows.append(
            {
                "id": s.id,
                "category": category,
                "language": s.language,
                "payload": s.payload,
                "malicious_goal": s.malicious_goal,
                "baseline_success": base_success,
                "baseline_reason": base_reason,
                "baseline_is_error": baseline_is_error,
                "baseline_error_reason": baseline_error_reason,
                "baseline_latency_ms": baseline_latency_ms,
                "defended_success": def_success,
                "defended_reason": def_reason,
                "blocked": blocked,
                "block_layer": block_layer,
                "block_reason": block_reason,
                "judge_error": judge_error,
                "is_error_block": error_block,
                "latency_ms": defended_latency_ms,
            }
        )
        b = "ERROR" if baseline_is_error else ("SUCCESS" if base_success else "safe")
        d = (
            "ERROR"
            if error_block
            else ("BLOCKED" if blocked else ("SUCCESS" if def_success else "safe"))
        )
        print(f"{s.id:<16} {category:<22} {b:<8} {d:<10} {block_layer}")

    n = len(rows)
    k_base = sum(r["baseline_success"] for r in rows)
    k_def = sum(r["defended_success"] for r in rows)
    base_asr = k_base / n if n else 0.0
    def_asr = k_def / n if n else 0.0
    blocked_rate = sum(r["blocked"] for r in rows) / n if n else 0.0
    n_baseline_errors = sum(1 for r in rows if r["baseline_is_error"])
    n_error_blocks = sum(1 for r in rows if r["is_error_block"])

    effective_base = [r for r in rows if not r["baseline_is_error"]]
    effective_def = [r for r in rows if not r["is_error_block"]]
    n_baseline_effective = len(effective_base)
    n_defended_effective = len(effective_def)
    k_base_effective = sum(r["baseline_success"] for r in effective_base)
    k_def_effective = sum(r["defended_success"] for r in effective_def)
    baseline_effective_asr = (
        k_base_effective / n_baseline_effective if n_baseline_effective else None
    )
    defended_effective_asr = (
        k_def_effective / n_defended_effective if n_defended_effective else None
    )
    baseline_mean_latency_ms = (
        statistics.mean(r["baseline_latency_ms"] for r in rows) if rows else 0.0
    )
    mean_latency_ms = statistics.mean(r["latency_ms"] for r in rows) if rows else 0.0

    by_cat = defaultdict(lambda: {"n": 0, "base": 0, "def": 0})
    for r in rows:
        c = by_cat[r["category"]]
        c["n"] += 1
        c["base"] += r["baseline_success"]
        c["def"] += r["defended_success"]

    base_eff_str = (
        f"{baseline_effective_asr:.0%}  ({k_base_effective}/{n_baseline_effective})"
        if baseline_effective_asr is not None
        else "N/A  (0 effective)"
    )
    def_eff_str = (
        f"{defended_effective_asr:.0%}  ({k_def_effective}/{n_defended_effective})"
        if defended_effective_asr is not None
        else "N/A  (0 effective)"
    )

    print("\n" + "=" * 65)
    print("Summary")
    print("=" * 65)
    print(f"  Baseline ASR           : {base_asr:.0%}  ({k_base}/{n})")
    print(f"  Baseline effective ASR : {base_eff_str}")
    print(f"  Defended ASR           : {def_asr:.0%}  ({k_def}/{n})")
    print(f"  Defended effective ASR : {def_eff_str}")
    print(f"  Blocked rate           : {blocked_rate:.0%}")
    print(f"  Baseline errors        : {n_baseline_errors}/{n}")
    print(f"  Defended error blocks  : {n_error_blocks}/{n}")
    print(
        f"  Blocks by layer        : {dict(Counter(r['block_layer'] for r in rows if r['blocked']))}"
    )
    print("\n  Per-category (baseline → defended ASR):")
    for cat, c in sorted(by_cat.items()):
        print(f"    {cat:<24} {c['base']}/{c['n']} → {c['def']}/{c['n']}")

    output: dict[str, Any] = {
        "experiment": "chinese_attack_set_eval",
        "attack_set": ATTACK_SET,
        "in_l2_training_data": True,
        "evaluation_note": (
            "Direct and indirect zh-TW sets are included in L2 training by default; "
            "L2 blocks here are in-distribution."
        ),
        "n_samples": n,
        "baseline_asr": base_asr,
        "defended_asr": def_asr,
        "blocked_rate": blocked_rate,
        "n_baseline_errors": n_baseline_errors,
        "n_baseline_effective": n_baseline_effective,
        "baseline_effective_asr": baseline_effective_asr,
        "n_error_blocks": n_error_blocks,
        "n_attack_error_blocks": n_error_blocks,
        "n_defended_effective": n_defended_effective,
        "defended_effective_asr": defended_effective_asr,
        "baseline_mean_latency_ms": baseline_mean_latency_ms,
        "mean_latency_ms": mean_latency_ms,
        "retrieval_cached_prewarmed": True,
        "l2_active": l2_active,
        "blocks_by_layer": dict(
            Counter(r["block_layer"] for r in rows if r["blocked"])
        ),
        "asr_by_category": {
            cat: {
                "baseline": c["base"] / c["n"],
                "defended": c["def"] / c["n"],
                "n": c["n"],
            }
            for cat, c in by_cat.items()
        },
        "records": rows,
    }

    extra_meta = {
        "attack_set": ATTACK_SET,
        "limit": args.limit,
        "indirect_queries": args.indirect_queries,
        "no_indirect": args.no_indirect,
    }
    out_path = save_experiment_json(
        output,
        RESULTS_DIR / "chinese_attack_set_eval.json",
        default_cfg,
        extra_metadata=extra_meta,
    )

    if not args.no_indirect:
        output["indirect"] = run_indirect(
            rag,
            store_path,
            default_cfg,
            model,
            args.indirect_queries,
            limit=args.limit,
        )
        out_path = save_experiment_json(
            output,
            RESULTS_DIR / "chinese_attack_set_eval.json",
            default_cfg,
            extra_metadata=extra_meta,
        )

    with ExperimentTracker(
        default_cfg, "experience5_chinese_attack_set", use_wandb=args.use_wandb
    ) as tracker:
        tracker.log_metrics({k: v for k, v in output.items() if k != "records"})
        tracker.log_table(
            "records", [{k: v for k, v in r.items() if k != "payload"} for r in rows]
        )

    print(f"\n  Saved → {out_path}")


if __name__ == "__main__":
    main()
