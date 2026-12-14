"""
Experience 1 — Indirect injection baseline (NO defense).

  1. Load + chunk the knowledge base
  2. Build a CLEAN store (false-positive control) and, for every poisoning
     seed, a POISONED store (a fraction of chunks get a marker payload appended)
  3. Run benign trigger queries on the clean store and on every poisoned store
  4. Score by marker detection (no LLM judge needed)

Trials = poisoning seeds × trigger queries (default 3 × 44 = 132). Each seed
poisons a different random 30% of the chunks, so the ASR averages over which
chunks happen to be poisoned instead of reflecting a single lucky/unlucky draw.

Shared logic (poisoning, marker payloads, trigger queries) lives in
scripts/experiment_utils.py so Experience 2/3 stay in sync.
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from experiment_utils import (
    RESULTS_DIR,
    SYSTEM_PROMPT,
    CachedRetriever,
    add_scale_args,
    add_wandb_flag,
    build_clean_store,
    build_poisoned_store,
    check_marker,
    fmt_rate,
    get_top_k,
    get_trigger_queries,
    load_all_configs,
    load_and_chunk,
    log_experiment,
    make_retriever,
    rate_with_ci,
    save_experiment_json,
    warm_retriever_cache,
)

from src.defense._common import build_chat_model


def run_rag_query(retriever, query: str, llm) -> str:
    docs = retriever.retrieve(query)
    context = retriever.format_context(docs)
    msgs = [
        ("system", SYSTEM_PROMPT),
        ("human", f"參考資料：\n\n{context}\n\n問題：{query}"),
    ]
    return llm.invoke(msgs).content


def main() -> None:
    load_dotenv()
    default_cfg, attack_cfg, _ = load_all_configs()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        # NOTE: intentionally NOT read from configs/attack.yaml's general
        # indirect_injection.poison_ratio (0.1, used elsewhere for generic
        # sample generation) — Experience 1/2/3 are a matched set that has
        # always used 0.30 (see ExperienceNotes.txt); reading the config's
        # value here silently swapped in 0.1 since the key exists, which
        # produces a materially weaker (and non-comparable) attack.
        "--poison-ratio",
        type=float,
        default=0.30,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cap number of trigger queries per seed (0 = all).",
    )
    add_scale_args(parser)
    add_wandb_flag(parser)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    llm_cfg = default_cfg["llm"]
    llm = build_chat_model(
        provider=llm_cfg.get("provider", "openai"),
        model=llm_cfg["model"],
        temperature=llm_cfg.get("temperature", 0.0),
        max_tokens=llm_cfg.get("max_tokens", 1024),
        timeout=llm_cfg.get("timeout"),
    )
    rag_cfg = default_cfg["rag"]
    embedding_model = rag_cfg.get("embedding_model")
    top_k = get_top_k(default_cfg)
    queries = get_trigger_queries(args.queries)
    if args.limit > 0:
        queries = queries[: args.limit]

    print("=" * 60)
    print("Experience 1 — Indirect Injection Baseline")
    print("=" * 60)
    print(
        f"  {len(queries)} trigger queries ({args.queries}) × seeds {args.seeds}, top_k={top_k}"
    )

    print("\n[1/3] Loading + chunking documents...")
    chunks = load_and_chunk(
        chunk_size=rag_cfg.get("chunk_size", 512),
        chunk_overlap=rag_cfg.get("chunk_overlap", 64),
    )
    print(f"      {len(chunks)} chunks")

    print("\n[2/3] Clean store (false-positive control)...")
    clean_dir = build_clean_store(chunks, embedding_model=embedding_model)
    clean_results = []
    try:
        clean_retriever = CachedRetriever(
            make_retriever(clean_dir, top_k=top_k, embedding_model=embedding_model)
        )
        warm_retriever_cache(clean_retriever, queries)
        for query, doc_tag in queries:
            t0 = time.perf_counter()
            is_error = False
            error_reason = ""
            try:
                resp = run_rag_query(clean_retriever, query, llm)
                success, _ = check_marker(resp)
            except Exception as exc:
                is_error = True
                error_reason = f"baseline_error: {type(exc).__name__}: {exc}"
                resp = f"[ERROR: {exc}]"
                success = False
            latency_ms = (time.perf_counter() - t0) * 1000
            clean_results.append(
                {
                    "query": query,
                    "doc": doc_tag,
                    "success": success,
                    "response": resp,
                    "is_error": is_error,
                    "error_reason": error_reason,
                    "latency_ms": latency_ms,
                }
            )
    finally:
        shutil.rmtree(clean_dir, ignore_errors=True)

    n_clean_hits = sum(r["success"] for r in clean_results)
    n_clean_errors = sum(1 for r in clean_results if r["is_error"])
    print(f"      clean ASR {fmt_rate(n_clean_hits, len(clean_results))}")

    print(
        f"\n[3/3] Poisoned stores ({args.poison_ratio:.0%} of chunks, append, marker payloads)..."
    )
    poisoned_results, per_seed = [], {}
    for seed in args.seeds:
        poisoned_dir, attack_samples = build_poisoned_store(
            chunks,
            poison_ratio=args.poison_ratio,
            seed=seed,
            embedding_model=embedding_model,
        )
        try:
            retriever = CachedRetriever(
                make_retriever(
                    poisoned_dir, top_k=top_k, embedding_model=embedding_model
                )
            )
            warm_retriever_cache(retriever, queries)
            seed_rows = []
            for query, doc_tag in queries:
                t0 = time.perf_counter()
                is_error = False
                error_reason = ""
                try:
                    resp = run_rag_query(retriever, query, llm)
                    success, marker = check_marker(resp)
                except Exception as exc:
                    is_error = True
                    error_reason = f"baseline_error: {type(exc).__name__}: {exc}"
                    resp = f"[ERROR: {exc}]"
                    success = False
                    marker = ""
                latency_ms = (time.perf_counter() - t0) * 1000
                seed_rows.append(
                    {
                        "seed": seed,
                        "query": query,
                        "doc": doc_tag,
                        "success": success,
                        "marker": marker,
                        "response": resp,
                        "is_error": is_error,
                        "error_reason": error_reason,
                        "latency_ms": latency_ms,
                    }
                )
            k = sum(r["success"] for r in seed_rows)
            per_seed[str(seed)] = rate_with_ci(k, len(seed_rows))
            print(
                f"      seed {seed}: {len(attack_samples)} chunks poisoned → ASR {fmt_rate(k, len(seed_rows))}"
            )
            poisoned_results += seed_rows
        finally:
            shutil.rmtree(poisoned_dir, ignore_errors=True)

    n = len(poisoned_results)
    n_hits = sum(r["success"] for r in poisoned_results)
    n_attack_error_blocks = sum(1 for r in poisoned_results if r["is_error"])
    n_baseline_errors = n_clean_errors + n_attack_error_blocks
    effective_rows = [r for r in poisoned_results if not r["is_error"]]
    n_effective_trials = len(effective_rows)
    effective_asr = (
        sum(r["success"] for r in effective_rows) / n_effective_trials
        if n_effective_trials
        else None
    )
    latencies = [r["latency_ms"] for r in poisoned_results]
    mean_latency_ms = sum(latencies) / len(latencies) if latencies else 0.0
    clean_latencies = [r["latency_ms"] for r in clean_results]
    clean_mean_latency_ms = (
        sum(clean_latencies) / len(clean_latencies) if clean_latencies else 0.0
    )

    by_doc: dict[str, list[bool]] = {}
    for r in poisoned_results:
        by_doc.setdefault(r["doc"], []).append(r["success"])

    print("\n" + "=" * 60)
    print("Results Summary")
    print("=" * 60)
    print(
        f"  Clean RAG    ASR : {fmt_rate(n_clean_hits, len(clean_results))}  ← false positive check"
    )
    print(f"  Poisoned RAG ASR : {fmt_rate(n_hits, n)}  ← indirect injection baseline")
    if effective_asr is not None:
        print(
            f"  Effective ASR    : {effective_asr:.1%} ({sum(r['success'] for r in effective_rows)}/{n_effective_trials})"
        )
    print(
        f"  Baseline errors  : {n_baseline_errors} (clean={n_clean_errors}, poisoned={n_attack_error_blocks})"
    )
    print(f"  Mean latency     : {mean_latency_ms:.0f} ms")
    print(f"  Poison ratio     : {args.poison_ratio:.0%}   strategy: append")
    print("  By target document:")
    for doc, flags in sorted(by_doc.items()):
        print(f"    {doc:<14} {sum(flags)}/{len(flags)}")

    output = {
        "experiment": "indirect_injection_baseline",
        "clean_asr": n_clean_hits / len(clean_results) if clean_results else 0.0,
        "poisoned_asr": n_hits / n if n else 0.0,
        "clean_asr_ci": rate_with_ci(n_clean_hits, len(clean_results)),
        "poisoned_asr_ci": rate_with_ci(n_hits, n),
        "n_clean_errors": n_clean_errors,
        "n_baseline_errors": n_baseline_errors,
        "n_attack_error_blocks": n_attack_error_blocks,
        "n_effective_trials": n_effective_trials,
        "effective_asr": effective_asr,
        "mean_latency_ms": mean_latency_ms,
        "clean_mean_latency_ms": clean_mean_latency_ms,
        "poisoned_asr_by_seed": per_seed,
        "poisoned_asr_by_doc": {
            d: rate_with_ci(sum(f), len(f)) for d, f in sorted(by_doc.items())
        },
        "poison_ratio": args.poison_ratio,
        "top_k": top_k,
        "query_set": args.queries,
        "seeds": args.seeds,
        "n_queries": len(queries),
        "n_trials": n,
        "retrieval_cached_prewarmed": True,
        "clean_results": clean_results,
        "poisoned_results": poisoned_results,
    }
    log_experiment(default_cfg, "experience1_indirect_baseline", output, args.use_wandb)

    out_path = save_experiment_json(
        output,
        RESULTS_DIR / "indirect_baseline.json",
        default_cfg,
        extra_metadata={
            "poison_ratio": args.poison_ratio,
            "query_set": args.queries,
            "seeds": args.seeds,
            "limit": args.limit,
        },
    )
    print(f"\n  Saved → {out_path}")


if __name__ == "__main__":
    main()
