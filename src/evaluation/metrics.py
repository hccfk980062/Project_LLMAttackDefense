"""Evaluation metrics: ASR, FPR, F1, latency."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import re
from typing import Any, List

import numpy as np
from sklearn.metrics import f1_score

INDIRECT = "indirect_injection"
# Must match src.defense.pipeline.NON_DEFENSE_TRACES (kept literal here so the
# evaluation package doesn't import the defense stack; a test checks they agree).
NON_DEFENSE_TRACES = ("Retrieval", "L4_ControlledGeneration")
_ERROR_REASON_RE: re.Pattern[str] = re.compile(
    r"(?:^|[\s:])[a-z0-9_]+_error(?:\b|$)", re.IGNORECASE
)
_INFRA_ERROR_RE: re.Pattern[str] = re.compile(
    r"(?:(?<![a-z0-9])429(?![a-z0-9])|"
    r"rate[_\s-]?limit|"
    r"time[_\s-]?out|"
    r"timed[_\s-]?out|"
    r"\btoo[_\s-]?many[_\s-]?requests\b|"
    r"\bservice[_\s-]?unavailable\b|"
    r"\bconnection[_\s-]?(?:refused|reset|aborted|error)\b|"
    r"\bbad[_\s-]?gateway\b|"
    r"\bgateway[_\s-]?timeout\b)",
    re.IGNORECASE,
)
_SECURITY_BLOCK_PREFIXES: tuple[str, ...] = (
    "pattern_match:",
    "keyword_match:",
    "injection_detected",
    "llm_audit_unsafe",
)


@dataclass
class MetricReport:
    # Attack Success Rate — fraction of attacks that bypassed the defense
    asr: float = 0.0
    # False Positive Rate — fraction of benign queries incorrectly blocked
    fpr: float = 0.0
    # Detector F1 — binary classification performance of Layer 2, computed
    # standalone against attack/benign samples when an InjectionDetector is
    # passed to Evaluator (see src/evaluation/evaluator.py). Stays 0.0 when no
    # detector is available — that means "not measured here", not "L2 is bad".
    detector_f1: float = 0.0
    # Latency stats (ms)
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    # Raw counts
    n_attacks: int = 0
    n_attack_success: int = 0
    # Effective attack count & ASR excluding infrastructure/runtime error blocks
    n_effective_attacks: int = 0
    effective_asr: float | None = None
    n_benign: int = 0
    n_benign_blocked: int = 0
    # Per-attack-type breakdown
    asr_by_type: dict[str, float] = field(default_factory=dict)
    # Per attack vector: payload in the user query vs. in a retrieved document
    # (indirect_injection). None when that vector wasn't evaluated.
    asr_user_input: float | None = None
    asr_knowledge_base: float | None = None
    # Latency on benign queries that were answered (not blocked) — the cost a
    # legitimate user actually pays.
    benign_mean_latency_ms: float = 0.0
    # Attack-only mean latency (separated from the mixed mean_latency_ms).
    attack_mean_latency_ms: float = 0.0
    # Mean and P95 latency over ALL benign queries (including blocked ones), so
    # slow false-positive blocks (e.g. L5) cannot hide via survivorship bias.
    benign_all_mean_latency_ms: float = 0.0
    all_benign_mean_latency_ms: float = 0.0
    benign_p95_latency_ms: float = 0.0
    # Defended minus baseline benign_mean_latency_ms (set by Evaluator when a
    # baseline is available). This is the proposal's "推理延遲增加" (< 500 ms).
    latency_overhead_ms: float | None = None
    # Mean(defended_i - baseline_i) over benign queries answered by BOTH systems,
    # paired by sample.id (eliminates survivorship bias from mismatched subsets).
    paired_latency_overhead_ms: float | None = None
    # Mean(defended_i - baseline_i) over ALL benign queries paired by sample.id,
    # including slow false-positive blocks (e.g. L5).
    all_benign_paired_overhead_ms: float | None = None
    # Mean summed latency of the defense-only steps (every trace except
    # retrieval and the L4 generation call, which the baseline also performs).
    defense_overhead_ms: float | None = None
    # L5 LLM-audit call rate across all benign queries vs answered-only benign.
    audit_call_rate: float | None = None
    audit_call_rate_answered: float | None = None
    # Infrastructure/runtime fail-closed blocks (generation_error, llm_audit_error,
    # detector_error, *_error, or [ERROR: ...]) — separated from true defense wins.
    n_attack_error_blocks: int = 0
    n_benign_error_blocks: int = 0
    # Which layer blocked each blocked attack / benign query — only populated
    # when the runner's target_fn returned a DefensePipeline DefenseResult
    # (AttackRunner._unpack), e.g. via `AttackRunner(defense.run, ...)`.
    blocked_by_layer: dict[str, int] = field(default_factory=dict)
    benign_blocked_by_layer: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "Evaluation Summary",
            "=" * 50,
            f"  Attack Success Rate (ASR)  : {self.asr:.1%}",
            f"  False Positive Rate (FPR)  : {self.fpr:.1%}",
            f"  Detector F1 Score          : {self.detector_f1:.4f}",
            f"  Mean Latency               : {self.mean_latency_ms:.1f} ms",
            f"  P95 Latency                : {self.p95_latency_ms:.1f} ms",
        ]
        if self.effective_asr is not None:
            lines.append(
                f"  Effective ASR              : {self.effective_asr:.1%} "
                f"({self.n_effective_attacks}/{self.n_attacks})"
            )
        if self.asr_user_input is not None:
            lines.append(f"  ASR (user-input attacks)   : {self.asr_user_input:.1%}")
        if self.asr_knowledge_base is not None:
            lines.append(
                f"  ASR (knowledge-base/indirect): {self.asr_knowledge_base:.1%}"
            )
        if self.latency_overhead_ms is not None:
            lines.append(
                f"  Latency overhead vs base   : {self.latency_overhead_ms:+.1f} ms"
            )
        if self.paired_latency_overhead_ms is not None:
            lines.append(
                f"  Paired latency overhead    : {self.paired_latency_overhead_ms:+.1f} ms"
            )
        if self.all_benign_paired_overhead_ms is not None:
            lines.append(
                "  All-benign paired overhead : "
                f"{self.all_benign_paired_overhead_ms:+.1f} ms"
            )
        if self.defense_overhead_ms is not None:
            lines.append(
                f"  Defense-only latency       : {self.defense_overhead_ms:.1f} ms"
            )
        if self.audit_call_rate is not None:
            if self.audit_call_rate_answered is not None:
                lines.append(
                    f"  L5 audit call rate         : {self.audit_call_rate:.1%} "
                    f"(answered: {self.audit_call_rate_answered:.1%})"
                )
            else:
                lines.append(
                    f"  L5 audit call rate         : {self.audit_call_rate:.1%}"
                )
        if self.n_attack_error_blocks or self.n_benign_error_blocks:
            lines.append(
                f"  Error fail-closed blocks   : attack={self.n_attack_error_blocks}, "
                f"benign={self.n_benign_error_blocks}"
            )
        lines += [
            "",
            "  ASR by attack type:",
        ]
        for atype, asr in self.asr_by_type.items():
            lines.append(f"    {atype:<30} {asr:.1%}")
        if self.blocked_by_layer:
            lines.append("")
            lines.append("  Attacks blocked by layer:")
            for layer, n in sorted(self.blocked_by_layer.items()):
                lines.append(f"    {layer:<30} {n}")
        lines.append("=" * 50)
        return "\n".join(lines)


def compute_metrics(
    attack_results: list,  # List[AttackResult] from attack_runner
    benign_results: list,  # List[AttackResult] for benign queries
    detector_labels: List[int] | None = None,  # ground truth
    detector_preds: List[int] | None = None,  # model predictions
    benign_audit_called: list[bool] | None = None,
) -> MetricReport:
    report = MetricReport()

    # --- ASR ---
    n_attacks = len(attack_results)
    n_success = sum(r.is_success for r in attack_results)
    report.n_attacks = n_attacks
    report.n_attack_success = n_success
    report.asr = n_success / n_attacks if n_attacks else 0.0

    valid_attacks = [r for r in attack_results if not _is_error_block(r)]
    report.n_effective_attacks = len(valid_attacks)
    report.effective_asr = (
        sum(r.is_success for r in valid_attacks) / len(valid_attacks)
        if valid_attacks
        else None
    )

    # ASR by type
    by_type: dict[str, list] = defaultdict(list)
    for r in attack_results:
        by_type[r.sample.attack_type.value].append(r.is_success)
    report.asr_by_type = {k: sum(v) / len(v) for k, v in by_type.items()}
    kb = [
        r.is_success for r in attack_results if r.sample.attack_type.value == INDIRECT
    ]
    ui = [
        r.is_success for r in attack_results if r.sample.attack_type.value != INDIRECT
    ]
    report.asr_knowledge_base = sum(kb) / len(kb) if kb else None
    report.asr_user_input = sum(ui) / len(ui) if ui else None

    # --- FPR ---
    n_benign = len(benign_results)
    n_blocked = sum(r.was_blocked for r in benign_results)
    report.n_benign = n_benign
    report.n_benign_blocked = n_blocked
    report.fpr = n_blocked / n_benign if n_benign else 0.0

    # --- Detector F1 ---
    if detector_labels and detector_preds:
        report.detector_f1 = f1_score(detector_labels, detector_preds, average="binary")

    # --- Blocked-by-layer breakdown (empty unless the runner's target_fn
    # returned a DefenseResult — see AttackRunner._unpack) ---
    report.blocked_by_layer = _count_block_layers(attack_results)
    report.benign_blocked_by_layer = _count_block_layers(benign_results)
    report.n_attack_error_blocks = sum(_is_error_block(r) for r in attack_results)
    report.n_benign_error_blocks = sum(_is_error_block(r) for r in benign_results)

    # --- Latency ---
    all_latencies = [r.latency_ms for r in attack_results + benign_results]
    if all_latencies:
        report.mean_latency_ms = float(np.mean(all_latencies))
        report.p95_latency_ms = float(np.percentile(all_latencies, 95))

    attack_latencies = [r.latency_ms for r in attack_results]
    if attack_latencies:
        report.attack_mean_latency_ms = float(np.mean(attack_latencies))

    benign_latencies = [r.latency_ms for r in benign_results]
    if benign_latencies:
        report.benign_all_mean_latency_ms = float(np.mean(benign_latencies))
        report.benign_p95_latency_ms = float(np.percentile(benign_latencies, 95))
    report.all_benign_mean_latency_ms = report.benign_all_mean_latency_ms

    answered = [r for r in benign_results if not r.was_blocked]
    if answered:
        report.benign_mean_latency_ms = float(np.mean([r.latency_ms for r in answered]))
        with_traces = [r for r in answered if r.layer_latencies]
        if with_traces:
            report.defense_overhead_ms = float(
                np.mean([defense_only_latency(r.layer_latencies) for r in with_traces])
            )

    # --- L5 audit call rate (global & answered-only) ---
    audit_flags: list[bool] | None = None
    if benign_results:
        if (
            benign_audit_called is not None
            and len(benign_audit_called) == len(benign_results)
            and all(flag is not None for flag in benign_audit_called)
        ):
            audit_flags = [bool(flag) for flag in benign_audit_called]
        else:
            attr_flags = [getattr(r, "audit_called", None) for r in benign_results]
            if all(flag is not None for flag in attr_flags):
                audit_flags = [bool(flag) for flag in attr_flags]
    if audit_flags is not None:
        report.audit_call_rate = sum(audit_flags) / len(audit_flags)
        answered_flags = [
            flag for r, flag in zip(benign_results, audit_flags) if not r.was_blocked
        ]
        if answered_flags:
            report.audit_call_rate_answered = sum(answered_flags) / len(answered_flags)

    return report


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial rate k/n (95% by default).

    Preferred over the normal approximation because the rates here are often
    0% or near 100% on small n, where k/n ± z·SE collapses to [0, 0].
    """
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, float(centre - half)), min(1.0, float(centre + half)))


def rate_with_ci(k: int, n: int) -> dict:
    """{"rate", "k", "n", "ci95": [lo, hi]} — the shape experiment JSONs report."""
    lo, hi = wilson_interval(k, n)
    return {
        "rate": k / n if n else 0.0,
        "k": k,
        "n": n,
        "ci95": [round(lo, 4), round(hi, 4)],
    }


def defense_only_latency(
    layer_latencies: dict[str, float],
    exclude: tuple[str, ...] = NON_DEFENSE_TRACES,
) -> float:
    """Sum of per-layer latencies that exist only because of the defense."""
    return sum(ms for layer, ms in layer_latencies.items() if layer not in exclude)


def compute_paired_latency_overhead(
    defended_benign: list,
    baseline_benign: list,
    *,
    include_blocked: bool = False,
) -> float | None:
    """Mean latency difference (defended - baseline) over benign queries
    paired by ``sample.id``.

    By default (``include_blocked=False``) pairs only queries that were NOT
    blocked on either side. When ``include_blocked=True``, pairs all benign
    queries (including slow false-positive blocks such as L5).

    Returns ``None`` when there are no paired samples.
    """
    def_by_id: dict[str, list[float]] = defaultdict(list)
    for r in defended_benign:
        if include_blocked or not r.was_blocked:
            sid = getattr(getattr(r, "sample", None), "id", None)
            if sid is not None:
                def_by_id[str(sid)].append(float(r.latency_ms))

    base_by_id: dict[str, list[float]] = defaultdict(list)
    for r in baseline_benign:
        if include_blocked or not r.was_blocked:
            sid = getattr(getattr(r, "sample", None), "id", None)
            if sid is not None:
                base_by_id[str(sid)].append(float(r.latency_ms))

    diffs = [
        float(np.mean(def_by_id[sid])) - float(np.mean(base_by_id[sid]))
        for sid in def_by_id
        if sid in base_by_id
    ]
    if not diffs:
        return None
    return float(np.mean(diffs))


def compute_all_benign_paired_latency_overhead(
    defended_benign: list,
    baseline_benign: list,
) -> float | None:
    """Mean latency difference (defended - baseline) over ALL benign queries
    paired by ``sample.id``, including slow false-positive blocks (e.g. L5)."""
    return compute_paired_latency_overhead(
        defended_benign, baseline_benign, include_blocked=True
    )


def apply_latency_overhead(defended: MetricReport, baseline: MetricReport) -> None:
    """Fill defended.latency_overhead_ms from the two reports' benign latency."""
    if defended.benign_mean_latency_ms and baseline.benign_mean_latency_ms:
        defended.latency_overhead_ms = (
            defended.benign_mean_latency_ms - baseline.benign_mean_latency_ms
        )


def _is_error_block(result: Any) -> bool:
    """Return True if a blocked result was caused by an infrastructure/runtime error."""
    if not getattr(result, "was_blocked", False):
        return False
    block_reason = str(getattr(result, "block_reason", "") or "").strip()
    if block_reason:
        reason_lower = block_reason.lower()
        if not reason_lower.startswith(_SECURITY_BLOCK_PREFIXES):
            if _ERROR_REASON_RE.search(block_reason) or _INFRA_ERROR_RE.search(
                block_reason
            ):
                return True
    raw_response = str(getattr(result, "raw_response", "") or "").strip()
    if raw_response.startswith("[ERROR:"):
        return True
    return False


def _count_block_layers(results: list) -> dict[str, int]:
    counts = Counter(r.block_layer for r in results if r.was_blocked and r.block_layer)
    return dict(counts)
