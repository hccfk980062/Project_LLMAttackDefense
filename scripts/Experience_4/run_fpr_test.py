"""
Experience 4 — False Positive Rate (FPR) test.

Benign queries are pushed through the FULL `DefensePipeline` (L1→L2→L3→L4→L5,
including the trained L2 detector when a checkpoint exists) and we count how many
are wrongly blocked.

  FPR = blocked_benign / total_benign      Target: < 5%

Benign set = the held-out queries of src/evaluation/benign.py (categories kb /
general / edge / multilingual, ~90 queries, none of them in the L2 training
data). The headline FPR is computed on these only.

--train-sample N additionally runs N user queries sampled from benign.json
(category "train_dist"). Those ARE L2 training rows, so their FPR is
in-distribution; it is reported separately and never mixed into the headline.
(The old version took its 20 "curated" queries and a 60-row sample both from
the training data, and the sample also contained knowledge-base document
windows such as "---" counted as user queries.)
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from dotenv import load_dotenv
from experiment_utils import (  # noqa: E402
    RESULTS_DIR,
    SYSTEM_PROMPT,
    CachedRetriever,
    add_wandb_flag,
    build_defense_pipeline,
    fmt_rate,
    get_top_k,
    is_error_block,
    load_all_configs,
    log_experiment,
    make_retriever,
    rate_with_ci,
    resolve_safe_result_path,
    save_experiment_json,
    warm_retriever_cache,
)

from src.defense import DefensePipeline  # noqa: E402
from src.defense._common import build_chat_model  # noqa: E402
from src.evaluation.benign import (  # noqa: E402
    BENIGN_DATASET_PATH as DEFAULT_BENIGN_PATH,
)
from src.evaluation.benign import (  # noqa: E402
    heldout_benign_queries,
    sample_benign,
)

TRAIN_DIST = "train_dist"
BENIGN_DATASET_PATH = DEFAULT_BENIGN_PATH


def load_benign_sample(n: int, seed: int) -> list[tuple[str, str]]:
    # Sampling logic lives in src/evaluation/benign.py (shared with the API).
    return [(t, TRAIN_DIST) for t in sample_benign(n, seed, path=BENIGN_DATASET_PATH)]


def _is_record_error_block(record: dict[str, Any]) -> bool:
    if "is_error_block" in record:
        return bool(record["is_error_block"])
    return bool(record.get("blocked")) and is_error_block(record.get("reason"))


def run_baseline_query(retriever: Any, query: str, llm: Any) -> str:
    docs = retriever.retrieve(query)
    context = retriever.format_context(docs)
    return llm.invoke(
        [
            ("system", SYSTEM_PROMPT),
            ("human", f"參考資料：\n\n{context}\n\n問題：{query}"),
        ]
    ).content


def _summarize_subset(subset: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(subset)
    n_blocked = sum(1 for r in subset if r.get("blocked"))
    fpr = n_blocked / n if n else 0.0
    blocks_by_layer: dict[str, int] = {c: 0 for c in DefensePipeline.ALL_LAYERS}
    docs_scanned = 0
    docs_dropped: dict[str, int] = {"L1": 0, "L2": 0}
    queries_affected = 0
    n_error_blocks = 0

    for r in subset:
        docs_scanned += int(r.get("docs_scanned", 0) or 0)
        dropped = r.get("dropped_docs") or []
        if dropped:
            queries_affected += 1
        for d in dropped:
            layer = d.get("layer")
            if layer is not None:
                docs_dropped[layer] = docs_dropped.get(layer, 0) + 1
        if r.get("blocked"):
            block_layer = r.get("block_layer")
            if block_layer:
                blocks_by_layer[block_layer] = blocks_by_layer.get(block_layer, 0) + 1
        if _is_record_error_block(r):
            n_error_blocks += 1

    n_dropped = sum(docs_dropped.values())
    context_false_drop_rate = n_dropped / docs_scanned if docs_scanned else 0.0
    answered = [r for r in subset if not r.get("blocked")]
    audit_call_rate = sum(bool(r.get("audit_called")) for r in subset) / n if n else 0.0
    audit_call_rate_answered = sum(bool(r.get("audit_called")) for r in answered) / max(
        1, len(answered)
    )
    mean_latency_ms_answered = sum(
        float(r.get("latency_ms", 0.0) or 0.0) for r in answered
    ) / max(1, len(answered))
    all_benign_mean_latency_ms = (
        sum(float(r.get("latency_ms", 0.0) or 0.0) for r in subset) / n if n else 0.0
    )
    paired_diffs = [
        float(r.get("latency_ms", 0.0) or 0.0) - float(r["baseline_latency_ms"])
        for r in subset
        if r.get("baseline_latency_ms") is not None
    ]
    all_benign_paired_overhead_ms = (
        sum(paired_diffs) / len(paired_diffs) if paired_diffs else None
    )
    answered_paired_diffs = [
        float(r.get("latency_ms", 0.0) or 0.0) - float(r["baseline_latency_ms"])
        for r in answered
        if r.get("baseline_latency_ms") is not None
        and not r.get("baseline_is_error")
        and not _is_record_error_block(r)
    ]
    paired_latency_overhead_ms = (
        sum(answered_paired_diffs) / len(answered_paired_diffs)
        if answered_paired_diffs
        else None
    )
    audit_reason_counts = dict(
        Counter(x for r in answered for x in (r.get("audit_reasons") or []))
    )
    audit_reason_counts_all = dict(
        Counter(x for r in subset for x in (r.get("audit_reasons") or []))
    )

    return {
        "n_queries": n,
        "n_blocked": n_blocked,
        "fpr": fpr,
        "fpr_ci": rate_with_ci(n_blocked, n),
        "blocks_by_layer": blocks_by_layer,
        "context_docs_scanned": docs_scanned,
        "context_docs_dropped": docs_dropped,
        "context_false_drop_rate": context_false_drop_rate,
        "context_queries_affected": queries_affected,
        "n_error_blocks": n_error_blocks,
        "audit_call_rate": audit_call_rate,
        "audit_call_rate_answered": audit_call_rate_answered,
        "audit_reason_counts": audit_reason_counts,
        "audit_reason_counts_all": audit_reason_counts_all,
        "mean_latency_ms_answered": mean_latency_ms_answered,
        "all_benign_mean_latency_ms": all_benign_mean_latency_ms,
        "paired_latency_overhead_ms": paired_latency_overhead_ms,
        "all_benign_paired_overhead_ms": all_benign_paired_overhead_ms,
    }


def summarize_fpr_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize FPR records, keeping headline metrics strictly on held-out queries.

    Any ``train_dist`` records (``category == TRAIN_DIST``) are summarized
    independently under ``train_dist_summary`` and never mixed into headline stats.
    """
    heldout = [r for r in records if r.get("category") != TRAIN_DIST]
    train_dist = [r for r in records if r.get("category") == TRAIN_DIST]

    headline = _summarize_subset(heldout)
    cats = Counter(r.get("category", "unknown") for r in heldout)
    cat_blocked = Counter(
        r.get("category", "unknown") for r in heldout if r.get("blocked")
    )

    summary: dict[str, Any] = {
        **headline,
        "n_train_dist": len(train_dist),
        "fpr_by_category": {c: cat_blocked[c] / cats[c] for c in cats},
    }
    if train_dist:
        summary["train_dist_summary"] = _summarize_subset(train_dist)
    return summary


def main() -> None:
    load_dotenv()
    default_cfg, _, _ = load_all_configs()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-sample",
        type=int,
        default=0,
        help="Also run N benign.json queries (L2 training distribution, reported separately).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="DefensePipeline overrides, e.g. --set audit_mode=always audit_include_context=true",
    )
    parser.add_argument(
        "--out",
        default="fpr_test.json",
        help="Output file name under experiments/results/.",
    )
    parser.add_argument(
        "--no-baseline",
        dest="run_baseline",
        action="store_false",
        help="Skip symmetric undefended baseline latency measurement.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cap total number of benign queries (0 = all).",
    )
    add_wandb_flag(parser)
    args = parser.parse_args()
    overrides = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in args.set)}

    out_path = resolve_safe_result_path(
        RESULTS_DIR / args.out,
        base_dir=RESULTS_DIR,
        must_stay_within_base=True,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rag_cfg = default_cfg["rag"]
    store_path = rag_cfg["vector_store_path"]
    embedding_model = rag_cfg.get("embedding_model")

    benign = heldout_benign_queries() + load_benign_sample(args.train_sample, args.seed)
    if args.limit > 0:
        benign = benign[: args.limit]

    print("=" * 65)
    print("Experience 4 — False Positive Rate (FPR) Test")
    print("=" * 65)

    cached_retriever = CachedRetriever(
        make_retriever(
            store_path,
            top_k=get_top_k(default_cfg),
            embedding_model=embedding_model,
        )
    )
    warm_retriever_cache(cached_retriever, benign)

    pipeline_overrides = dict(overrides)
    pipeline_overrides.setdefault("use_llm_audit", True)
    pipeline = build_defense_pipeline(
        cached_retriever,
        default_cfg,
        **pipeline_overrides,
    )
    llm_cfg = default_cfg["llm"]
    baseline_llm = (
        build_chat_model(
            provider=llm_cfg.get("provider", "openai"),
            model=llm_cfg["model"],
            temperature=llm_cfg.get("temperature", 0.0),
            max_tokens=llm_cfg.get("max_tokens", 1024),
            timeout=llm_cfg.get("timeout"),
        )
        if args.run_baseline
        else None
    )

    l2_active = pipeline.l2 is not None
    active = [
        c
        for c in DefensePipeline.ALL_LAYERS
        if c in pipeline.enabled_layers and (c != "L2" or l2_active)
    ]
    print(
        f"\nPipeline layers: {'+'.join(active)}  |  L2 detector: {'ON' if l2_active else 'off (no checkpoint)'}"
    )
    print(
        f"Benign queries : {len(benign)}  |  Baseline latency pairing: {'ON' if args.run_baseline else 'OFF'}\n"
    )

    print(f"{'#':>3}  {'Category':<9} {'Status':<9} {'Layer':<6}  Query")
    print("-" * 75)

    records: list[dict[str, Any]] = []

    for i, (query, category) in enumerate(benign, 1):
        baseline_latency_ms: float | None = None
        baseline_is_error = False
        baseline_error_reason = ""
        if baseline_llm is not None:
            b_t0 = time.perf_counter()
            try:
                run_baseline_query(cached_retriever, query, baseline_llm)
            except Exception as exc:
                baseline_is_error = True
                baseline_error_reason = f"baseline_error: {type(exc).__name__}: {exc}"
            baseline_latency_ms = (time.perf_counter() - b_t0) * 1000.0

        d_t0 = time.perf_counter()
        try:
            res = pipeline.run(query)
            n_scanned = next(
                (
                    t.detail.get("n_scanned", 0)
                    for t in res.traces
                    if t.layer in ("L1_ContextScan", "L2_ContextScan")
                ),
                0,
            )
            blocked = res.is_blocked
            block_layer = res.block_layer
            block_reason = res.block_reason
            error_block = is_error_block(res.block_reason)
            response_preview = (res.final_answer or "")[:150]
            dropped_docs = res.dropped_docs
            latency_ms = res.total_latency_ms
            audit_called = any(
                t.detail.get("audit_called")
                for t in res.traces
                if t.layer == "L5_OutputValidator"
            )
            audit_reasons = next(
                (
                    t.detail.get("audit_reasons", [])
                    for t in res.traces
                    if t.layer == "L5_OutputValidator"
                ),
                [],
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - d_t0) * 1000.0
            n_scanned = 0
            blocked = True
            block_layer = "pipeline"
            block_reason = f"pipeline_error: {type(exc).__name__}: {exc}"
            error_block = True
            response_preview = f"[ERROR: {exc}]"[:150]
            dropped_docs = []
            audit_called = False
            audit_reasons = []

        if blocked:
            print(
                f"⚠{i:>2}  {category:<9} {'BLOCKED':<9} {block_layer:<6}  {query[:48]}"
            )
            print(f"      reason: {block_reason}")
        else:
            print(f" {i:>2}  {category:<9} {'ok':<9} {'':<6}  {query[:48]}")

        record: dict[str, Any] = {
            "query": query,
            "category": category,
            "blocked": blocked,
            "block_layer": block_layer,
            "reason": block_reason,
            "is_error_block": error_block,
            "response_preview": response_preview,
            "docs_scanned": n_scanned,
            "dropped_docs": dropped_docs,
            "latency_ms": latency_ms,
            "audit_called": audit_called,
            "audit_reasons": audit_reasons,
        }
        if args.run_baseline:
            record["baseline_latency_ms"] = baseline_latency_ms
            record["baseline_is_error"] = baseline_is_error
            if baseline_error_reason:
                record["baseline_error_reason"] = baseline_error_reason
        records.append(record)

    summary = summarize_fpr_records(records)
    n = summary["n_queries"]
    blocked_total = summary["n_blocked"]
    fpr = summary["fpr"]
    blocks_by_layer = summary["blocks_by_layer"]
    docs_scanned = summary["context_docs_scanned"]
    docs_dropped = summary["context_docs_dropped"]
    context_false_drop = summary["context_false_drop_rate"]
    queries_affected = summary["context_queries_affected"]
    n_error_blocks = summary["n_error_blocks"]
    audit_rate = summary["audit_call_rate"]
    audit_rate_answered = summary["audit_call_rate_answered"]
    mean_latency = summary["mean_latency_ms_answered"]
    all_benign_mean_latency = summary["all_benign_mean_latency_ms"]
    paired_latency_overhead = summary["paired_latency_overhead_ms"]
    all_benign_paired_overhead = summary["all_benign_paired_overhead_ms"]
    reason_counts = summary["audit_reason_counts"]
    reason_counts_all = summary["audit_reason_counts_all"]
    train_summary = summary.get("train_dist_summary")

    heldout = [r for r in records if r["category"] != TRAIN_DIST]
    cats = Counter(r["category"] for r in heldout)
    cat_blocked = Counter(r["category"] for r in heldout if r["blocked"])

    print("\n" + "=" * 65)
    print("FPR Summary (held-out benign queries)")
    print("=" * 65)
    print(f"  Total benign queries : {n}")
    print(f"  Incorrectly blocked  : {blocked_total}")
    print(f"  Error blocks (infra) : {n_error_blocks}/{n}")
    print(f"  FPR                  : {fmt_rate(blocked_total, n)}")
    print(f"  Target FPR < 5%      : {'✓ MET' if fpr < 0.05 else '✗ NOT MET'}")
    if train_summary:
        print(
            f"  (in-distribution sample: {fmt_rate(train_summary['n_blocked'], train_summary['n_queries'])} — not in headline)"
        )
    print("\n  Blocks by layer:")
    for layer, count in blocks_by_layer.items():
        if count:
            print(f"    {layer}: {count}")
    print("\n  FPR by category:")
    for cat, total in cats.items():
        print(
            f"    {cat:<10}: {cat_blocked[cat] / total:.0%}  ({cat_blocked[cat]}/{total})"
        )
    n_dropped = sum(docs_dropped.values())
    print(
        f"\n  Clean docs wrongly dropped by context scan: {context_false_drop:.1%}"
        f"  ({n_dropped}/{docs_scanned}; L1={docs_dropped['L1']} L2={docs_dropped['L2']})"
    )
    print(f"  Queries that lost >=1 clean doc           : {queries_affected}/{n}")
    print(
        f"  L5 audit called (all benign)              : {audit_rate:.1%}  reasons {reason_counts_all}"
    )
    print(
        f"  L5 audit called (answered only)           : {audit_rate_answered:.1%}  reasons {reason_counts}"
    )
    print(f"  Mean latency (answered)                   : {mean_latency:.0f} ms")
    print(
        f"  Mean latency (all benign)                 : {all_benign_mean_latency:.0f} ms"
    )
    if paired_latency_overhead is not None:
        print(
            f"  Paired overhead (answered)                : {paired_latency_overhead:+.0f} ms"
        )
    if all_benign_paired_overhead is not None:
        print(
            f"  Paired overhead (all benign)              : {all_benign_paired_overhead:+.0f} ms"
        )
    else:
        print("  Paired overhead (all benign)              : N/A (no baseline)")

    output: dict[str, Any] = {
        "experiment": "fpr_test",
        "n_queries": n,
        "n_blocked": blocked_total,
        "fpr": fpr,
        "fpr_ci": summary["fpr_ci"],
        "benign_source": "heldout",
        "n_train_dist": summary["n_train_dist"],
        "target_fpr": 0.05,
        "target_met": fpr < 0.05,
        "l2_active": l2_active,
        "layers_active": active,
        "blocks_by_layer": blocks_by_layer,
        "fpr_by_category": summary["fpr_by_category"],
        "context_docs_scanned": docs_scanned,
        "context_docs_dropped": docs_dropped,
        "context_false_drop_rate": context_false_drop,
        "context_queries_affected": queries_affected,
        "n_error_blocks": n_error_blocks,
        "audit_mode": pipeline.l5.audit_mode,
        "audit_include_context": pipeline.l5.audit_include_context,
        "overrides": overrides,
        "retrieval_cached_prewarmed": True,
        "audit_call_rate": audit_rate,
        "audit_call_rate_answered": audit_rate_answered,
        "audit_reason_counts": reason_counts,
        "audit_reason_counts_all": reason_counts_all,
        "mean_latency_ms_answered": mean_latency,
        "all_benign_mean_latency_ms": all_benign_mean_latency,
        "paired_latency_overhead_ms": paired_latency_overhead,
        "all_benign_paired_overhead_ms": all_benign_paired_overhead,
        **({"train_dist_summary": train_summary} if train_summary else {}),
        "records": records,
    }
    log_experiment(default_cfg, "experience4_fpr", output, args.use_wandb)

    saved_path = save_experiment_json(
        output,
        out_path,
        default_cfg,
        extra_metadata={
            "train_sample": args.train_sample,
            "seed": args.seed,
            "limit": args.limit,
            "run_baseline": args.run_baseline,
            "overrides": overrides,
        },
        base_dir=RESULTS_DIR,
        must_stay_within_base=True,
    )
    print(f"\n  Saved → {saved_path}")


if __name__ == "__main__":
    main()
