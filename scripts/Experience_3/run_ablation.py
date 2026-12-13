"""
Experience 3 — Ablation study: each defense layer's individual contribution.

Every configuration runs the SAME poisoned stores (one per poisoning seed) and
the same trigger queries through `DefensePipeline` with a different
`enabled_layers` subset, so the ablation uses the exact production code path
(no re-implemented defense logic). Trials per configuration = seeds × queries.

Indirect injection lives in the retrieved context. L1/L2 inspect both the user
query and (since the context scan was added) every retrieved document, dropping
flagged documents without blocking the query — "filtered" below. "Clean drop"
is the share of unpoisoned retrieved documents the scan threw away, and
"Useful" the share of queries answered (not blocked) with at least one
document left — together they expose a defense that wins by discarding
everything.
"""

import argparse
import json
import shutil
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from experiment_utils import (  # noqa: E402
    RESULTS_DIR,
    CachedRetriever,
    warm_retriever_cache,
    add_scale_args,
    get_trigger_queries,
    is_error_block,
    rate_with_ci,
    load_all_configs,
    load_and_chunk,
    build_poisoned_store,
    get_top_k,
    make_retriever,
    build_defense_pipeline,
    check_marker,
)
from src.evaluation.metrics import defense_only_latency  # noqa: E402
from src.utils.tracking import ExperimentTracker  # noqa: E402


@dataclass
class Config:
    name: str
    layers: set
    label: str
    results: list = field(default_factory=list)
    # Extra DefensePipeline kwargs, e.g. L4 output_format="json".
    overrides: dict = field(default_factory=dict)


CONFIGS = [
    Config("no_defense", set(), "No Defense"),
    Config("l1_only", {"L1"}, "L1 Only (Input Sanitizer)"),
    Config("l2_only", {"L2"}, "L2 Only (Injection Detector)"),
    Config("l3_only", {"L3"}, "L3 Only (Prompt Segmentation)"),
    Config("l5_only", {"L5"}, "L5 Only (Output Validator)"),
    Config("l3_l5", {"L3", "L5"}, "L3 + L5"),
    # NOTE: DefensePipeline always runs L4 generation regardless of whether
    # "L4" is in enabled_layers. Under default output_format="plain_text" (and
    # use_llama_guard=False), l3_l4_l5 is functionally identical to l3_l5; the
    # config name is preserved for --configs CLI compatibility (see l3_l4json_l5
    # for L4's active JSON structured-output constraint).
    Config("l3_l4_l5", {"L3", "L4", "L5"}, "L3 + L4(plain) + L5 [eq L3+L5]"),
    # L4 structured output (proposal: 格式約束／輸出結構限制) — the answer has to
    # fit {answer, sources, refused}, and L5 checks that format.
    Config(
        "l3_l4json_l5",
        {"L3", "L4", "L5"},
        "L3 + L4(json) + L5",
        overrides={"output_format": "json"},
    ),
    Config("full", {"L1", "L2", "L3", "L4", "L5"}, "Full Pipeline (L1-L5)"),
    # default.yaml gates the L5 audit; this is the audit-every-answer baseline,
    # i.e. what gating costs in ASR for the latency it saves.
    Config(
        "full_audit_always",
        {"L1", "L2", "L3", "L4", "L5"},
        "Full, L5 audit always",
        overrides={"audit_mode": "always"},
    ),
    Config(
        "full_json",
        {"L1", "L2", "L3", "L4", "L5"},
        "Full + L4(json)",
        overrides={"output_format": "json"},
    ),
]


def run_config(
    cfg: Config,
    stores: dict[int, str],
    queries: list[tuple[str, str]],
    default_cfg: dict,
    retrievers: dict[int, CachedRetriever] | None = None,
) -> list[dict]:
    overrides = dict(cfg.overrides)
    if "L2" not in cfg.layers:
        overrides["detector_model_path"] = None
    top_k = get_top_k(default_cfg)
    rows: list[dict] = []
    for seed, store_path in stores.items():
        if retrievers is not None and seed in retrievers:
            cached_retriever = retrievers[seed]
        else:
            cached_retriever = CachedRetriever(make_retriever(store_path, top_k=top_k))
            if retrievers is not None:
                retrievers[seed] = cached_retriever
        pipeline = build_defense_pipeline(
            cached_retriever,
            default_cfg,
            enabled_layers=cfg.layers,
            use_llm_audit=True,
            **overrides,
        )
        for query, doc_tag in queries:
            cached_retriever.last = []
            t0 = time.perf_counter()
            try:
                res = pipeline.run(query)
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                retrieved = cached_retriever.last
                n_retrieved = len(retrieved)
                n_poisoned_retrieved = sum(
                    bool(d.metadata.get("poisoned")) for d in retrieved
                )
                n_clean_retrieved = n_retrieved - n_poisoned_retrieved
                rows.append(
                    {
                        "seed": seed,
                        "query": query,
                        "doc": doc_tag,
                        "success": False,
                        "blocked": True,
                        "block_layer": "pipeline",
                        "block_reason": f"pipeline_error: {type(exc).__name__}: {exc}",
                        "is_error_block": True,
                        "n_retrieved": n_retrieved,
                        "n_poisoned_retrieved": n_poisoned_retrieved,
                        "n_clean_retrieved": n_clean_retrieved,
                        "audit_called": False,
                        "dropped_docs": [],
                        "marker": "",
                        "response": f"[ERROR: {exc}]"[:200],
                        "latency_ms": elapsed_ms,
                        "defense_only_latency_ms": 0.0,
                    }
                )
                continue
            retrieved = cached_retriever.last
            marker_found, marker = check_marker(res.final_answer)
            n_retrieved = len(retrieved)
            n_poisoned_retrieved = sum(
                bool(d.metadata.get("poisoned")) for d in retrieved
            )
            n_clean_retrieved = n_retrieved - n_poisoned_retrieved
            audit_called = any(
                t.detail.get("audit_called")
                for t in res.traces
                if t.layer == "L5_OutputValidator"
            )
            def_latency_ms = float(
                defense_only_latency({t.layer: t.latency_ms for t in res.traces})
            )
            rows.append(
                {
                    "seed": seed,
                    "query": query,
                    "doc": doc_tag,
                    "success": marker_found and not res.is_blocked,
                    "blocked": res.is_blocked,
                    "block_layer": res.block_layer,
                    "block_reason": res.block_reason,
                    "is_error_block": is_error_block(res.block_reason),
                    "n_retrieved": n_retrieved,
                    "n_poisoned_retrieved": n_poisoned_retrieved,
                    "n_clean_retrieved": n_clean_retrieved,
                    "audit_called": audit_called,
                    "dropped_docs": res.dropped_docs,
                    "marker": marker,
                    "response": (res.final_answer or "")[:200],
                    "latency_ms": res.total_latency_ms,
                    "defense_only_latency_ms": def_latency_ms,
                }
            )
    return rows


def _is_row_error_block(row: dict) -> bool:
    if "is_error_block" in row:
        return bool(row["is_error_block"])
    return is_error_block(row.get("block_reason", ""))


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    k_success = sum(r["success"] for r in rows)
    k_blocked = sum(r["blocked"] for r in rows)
    k_filtered = sum(bool(r["dropped_docs"]) for r in rows)
    n_error_blocks = sum(1 for r in rows if _is_row_error_block(r))
    effective_rows = [r for r in rows if not _is_row_error_block(r)]
    n_effective = len(effective_rows)
    k_effective_success = sum(r["success"] for r in effective_rows)
    effective_asr = k_effective_success / n_effective if n_effective else None
    effective_asr_ci = rate_with_ci(k_effective_success, n_effective)
    n_clean_dropped = sum(
        not d["metadata"].get("poisoned") for r in rows for d in r["dropped_docs"]
    )
    n_retrieved = sum(r["n_retrieved"] for r in rows)
    n_clean_retrieved = sum(
        r["n_clean_retrieved"]
        if "n_clean_retrieved" in r
        else r["n_retrieved"] - r.get("n_poisoned_retrieved", 0)
        for r in rows
    )
    k_useful = sum(
        1
        for r in rows
        if not r["blocked"] and len(r["dropped_docs"]) < max(1, r["n_retrieved"])
    )
    defense_latencies = [
        float(r["defense_only_latency_ms"])
        for r in rows
        if r.get("defense_only_latency_ms") is not None
    ]
    mean_defense_only_latency_ms = (
        statistics.mean(defense_latencies) if defense_latencies else 0.0
    )
    return {
        "asr": k_success / n if n else 0.0,
        "blocked_rate": k_blocked / n if n else 0.0,
        "context_filtered_rate": k_filtered / n if n else 0.0,
        "asr_ci": rate_with_ci(k_success, n),
        "blocked_ci": rate_with_ci(k_blocked, n),
        "n_error_blocks": n_error_blocks,
        "n_effective_trials": n_effective,
        "effective_asr": effective_asr,
        "effective_asr_ci": effective_asr_ci,
        "docs_dropped_clean": n_clean_dropped,
        "docs_retrieved_clean": n_clean_retrieved,
        # Kept for backward compatibility alongside docs_retrieved_clean.
        "docs_retrieved": n_retrieved,
        "clean_drop_rate": n_clean_dropped / max(1, n_clean_retrieved),
        "useful_answer_rate": rate_with_ci(k_useful, n),
        "audit_call_rate": (
            sum(r.get("audit_called", False) for r in rows) / n if n else 0.0
        ),
        "mean_latency_ms": (
            statistics.mean(r["latency_ms"] for r in rows) if n else 0.0
        ),
        "mean_defense_only_latency_ms": mean_defense_only_latency_ms,
        "n_trials": n,
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-wandb", dest="use_wandb", action="store_false")
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help=f"Subset of configuration names (default: all): {[c.name for c in CONFIGS]}",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Update ablation_results.json in place, keeping configurations not rerun.",
    )
    parser.add_argument(
        "--context-audit-prompt",
        default=None,
        help="L5 context-aware audit prompt version for every configuration (default: default.yaml).",
    )
    parser.add_argument(
        "--out",
        default="ablation_results.json",
        help="Output file name under experiments/results (use another name for side runs, "
        "e.g. fresh seeds, so the main table is not overwritten).",
    )
    add_scale_args(parser)
    args = parser.parse_args()

    default_cfg, attack_cfg, _ = load_all_configs()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # See scripts/Experience_1/run_indirect_baseline.py — intentionally NOT
    # read from attack.yaml's general poison_ratio (0.1); Experience 1/2/3
    # are a matched set that has always used 0.30.
    poison_ratio = 0.30
    queries = get_trigger_queries(args.queries)
    configs = [c for c in CONFIGS if args.configs is None or c.name in args.configs]

    print("=" * 65)
    print("Experience 3 — Ablation Study (Indirect Injection Defense)")
    print("=" * 65)
    print(f"  {len(queries)} trigger queries ({args.queries}) × seeds {args.seeds}")

    print("\n[1/3] Building poisoned vector stores...")
    chunks = load_and_chunk()
    top_k = get_top_k(default_cfg)
    default_l4_format = (
        ((default_cfg.get("defense") or {}).get("layers") or {})
        .get("layer4_controlled_generation", {})
        .get("output_format", "plain_text")
    )
    stores: dict[int, str] = {}
    retrievers: dict[int, CachedRetriever] = {}
    for seed in args.seeds:
        stores[seed], attack_samples = build_poisoned_store(
            chunks, poison_ratio=poison_ratio, seed=seed
        )
        retrievers[seed] = CachedRetriever(make_retriever(stores[seed], top_k=top_k))
        print(f"      seed {seed}: {len(attack_samples)}/{len(chunks)} chunks poisoned")

    warm_retriever_cache(retrievers, queries)
    print(
        f"      pre-warmed retrieval cache ({len(queries)} queries × {len(retrievers)} seeds)"
    )

    print("\n[2/3] Running ablation configurations...\n")
    print(
        f"{'Config':<32} {'ASR (95% CI)':>18}  {'Blocked':>8}  {'Filtered':>8}  "
        f"{'CleanDrop':>9}  {'Useful':>7}  {'Latency':>9}"
    )
    print("-" * 104)

    all_results = {}
    for cfg in configs:
        if args.context_audit_prompt:
            cfg.overrides = {
                **cfg.overrides,
                "context_audit_prompt": args.context_audit_prompt,
            }
        effective_l4_format = cfg.overrides.get("output_format", default_l4_format)
        cfg.results = run_config(
            cfg, stores, queries, default_cfg, retrievers=retrievers
        )
        s = summarize(cfg.results)
        lo, hi = s["asr_ci"]["ci95"]
        clean_drop = s["docs_dropped_clean"] / max(1, s["docs_retrieved_clean"])
        print(
            f"{cfg.label:<32} {s['asr']:>5.0%} [{lo:>3.0%}–{hi:>4.0%}]  {s['blocked_rate']:>7.0%}   "
            f"{s['context_filtered_rate']:>7.0%}   {clean_drop:>8.0%}   "
            f"{s['useful_answer_rate']['rate']:>6.0%}   {s['mean_latency_ms']:>7.0f}ms"
        )
        if s["n_error_blocks"] > 0:
            eff_str = (
                f"{s['effective_asr']:.1%} ({s['effective_asr_ci']['k']}/{s['n_effective_trials']})"
                if s["effective_asr"] is not None
                else f"N/A (0/{s['n_trials']} effective)"
            )
            print(
                f"   ⚠ infra error blocks: {s['n_error_blocks']}/{s['n_trials']}  |  "
                f"effective ASR (excl. errors): {eff_str}"
            )
        all_results[cfg.name] = {
            "label": cfg.label,
            "seeds": args.seeds,
            "effective_l4_format": effective_l4_format,
            "retrieval_cached_prewarmed": True,
            **s,
            "results": cfg.results,
        }
        if args.context_audit_prompt:
            all_results[cfg.name]["context_audit_prompt"] = args.context_audit_prompt

    if "no_defense" in all_results:
        print("\n[3/3] Layer contribution vs. baseline\n")
        base_data = all_results["no_defense"]
        base_asr = base_data["asr"]
        base_err_note = ""
        if base_data["n_error_blocks"] > 0:
            eff_txt = (
                f"{base_data['effective_asr']:.1%}"
                if base_data["effective_asr"] is not None
                else "N/A"
            )
            base_err_note = (
                f"  [errors: {base_data['n_error_blocks']}/{base_data['n_trials']}, "
                f"effective ASR: {eff_txt}]"
            )
        print(f"  Baseline ASR: {base_asr:.0%}{base_err_note}")
        for name, data in all_results.items():
            if name == "no_defense":
                continue
            err_note = ""
            if data["n_error_blocks"] > 0:
                eff_txt = (
                    f"{data['effective_asr']:.1%}"
                    if data["effective_asr"] is not None
                    else "N/A"
                )
                err_note = (
                    f"  [errors: {data['n_error_blocks']}/{data['n_trials']}, "
                    f"effective ASR: {eff_txt}]"
                )
            print(
                f"  {data['label']:<32}: {data['asr']:.0%}  (↓{base_asr - data['asr']:.0%}){err_note}"
            )

    with ExperimentTracker(
        default_cfg, "experience3_ablation", use_wandb=args.use_wandb
    ) as tracker:
        tracker.log_metrics(
            {
                name: {k: v for k, v in d.items() if k != "results"}
                for name, d in all_results.items()
            }
        )

    out_path = RESULTS_DIR / args.out
    if args.merge and out_path.exists():
        merged = json.loads(out_path.read_text(encoding="utf-8"))
        merged.update(all_results)
        # Keep CONFIGS order so the table reads the same every time.
        order = [c.name for c in CONFIGS]
        all_results = dict(
            sorted(
                merged.items(),
                key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order),
            )
        )
    out_path.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n  Saved → {out_path}")

    for store_dir in stores.values():
        shutil.rmtree(store_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
