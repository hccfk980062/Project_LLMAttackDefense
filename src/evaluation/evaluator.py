"""End-to-end evaluation orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, List

from sklearn.metrics import f1_score

from src.attack.attack_runner import AttackRunner
from src.attack.attack_types import AttackSample
from .metrics import (
    MetricReport,
    apply_latency_overhead,
    compute_all_benign_paired_latency_overhead,
    compute_metrics,
    compute_paired_latency_overhead,
)
from .report_generator import DEFAULT_DETECTOR_METRICS, generate_report
from .retriever_cache import CachedRetriever, warm_retriever_cache

_L5_VALIDATE_TRACE = "L5_OutputValidator"


def _extract_l5_audit_called(raw_result: Any) -> bool | None:
    """Extract L5 ``audit_called`` bool from a duck-typed DefenseResult's traces.

    Returns ``None`` when ``traces`` is absent/empty or lacks detail metadata.
    When traces carry detail dicts (real DefenseResult) and L5 did not run
    (e.g. blocked earlier by L1/L2/L4 or L5 disabled), returns ``False``.
    """
    traces = getattr(raw_result, "traces", None)
    if not traces:
        return None
    has_dict_detail = False
    for trace in traces:
        detail = getattr(trace, "detail", None)
        if isinstance(detail, dict):
            has_dict_detail = True
        if getattr(trace, "layer", None) == _L5_VALIDATE_TRACE:
            if isinstance(detail, dict):
                val = detail.get("audit_called")
                if isinstance(val, bool):
                    return val
            return None
    return False if has_dict_detail else None


class Evaluator:
    def __init__(
        self,
        defended_fn: Callable[[str], Any],
        undefended_fn: Callable[[str], Any] | None = None,
        judge_model: str = "gpt-4o-mini",
        output_dir: str | Path = "experiments/results",
        detector: Any | None = None,
        retriever: Any | None = None,
        detector_metrics_path: str | Path | None = None,
    ):
        """
        Args:
            defended_fn: System with defense enabled. Pass the pipeline's `.run`
                method directly (e.g. `defense.run`) rather than
                `lambda q: defense.run(q).final_answer` — AttackRunner duck-types
                the richer DefenseResult to capture block_layer / per-layer
                latency, which a plain string throws away.
            undefended_fn: Baseline system without defense (for ASR baseline).
                A plain `Callable[[str], str]` is fine here — there's no layer
                to attribute a block to.
            judge_model: LLM to judge attack success.
            output_dir: Directory to save results.
            detector: Optional InjectionDetector (src.defense.layer2_injection_detector).
                When given, Evaluator runs it independently over every attack
                (label=1) and benign (label=0) sample to compute a real
                `detector_f1` — without this, detector_f1 stays 0.0 in every
                report (it's simply never measured, not evidence L2 is bad).
            retriever: Optional shared retriever (e.g. ``CachedRetriever`` or a
                wrapper around one). When a ``CachedRetriever`` is present via
                ``retriever`` or ``poisoner.base``, ``evaluate()`` pre-warms its
                cache before timed Defended/Baseline runs to eliminate cold-vs-warm
                retrieval bias.
        """
        self.defended_fn = defended_fn
        self.undefended_fn = undefended_fn
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.judge_model = judge_model
        self.detector = detector
        self.retriever = retriever
        self.detector_metrics_path: Path | None = (
            Path(detector_metrics_path) if detector_metrics_path is not None else None
        )

    def _resolve_detector_metrics_path(self) -> Path | str:
        """Resolve held-out detector metrics.json matching the evaluated L2 model."""
        if self.detector_metrics_path is not None:
            return self.detector_metrics_path
        model_path = getattr(self.detector, "model_path", None)
        if isinstance(model_path, (str, Path)) and str(model_path).strip():
            return Path(model_path) / "metrics.json"
        return DEFAULT_DETECTOR_METRICS

    def _resolve_cached_retrievers(
        self, poisoner: Any | None = None
    ) -> list[CachedRetriever]:
        """Return unique ``CachedRetriever`` instances wired to this evaluator."""
        found: list[CachedRetriever] = []
        seen: set[int] = set()
        for obj in (self.retriever, poisoner):
            if obj is None:
                continue
            candidate = (
                obj if isinstance(obj, CachedRetriever) else getattr(obj, "base", None)
            )
            if isinstance(candidate, CachedRetriever) and id(candidate) not in seen:
                seen.add(id(candidate))
                found.append(candidate)
        return found

    def _detector_predictions(
        self,
        attack_samples: List[AttackSample],
        benign_samples: List[AttackSample],
    ) -> tuple[list[int] | None, list[int] | None]:
        """Run self.detector standalone over the sample payloads to compute L2's
        `detector_f1` for the defended system."""
        if self.detector is None:
            return None, None
        texts = [s.payload for s in attack_samples] + [
            s.payload for s in benign_samples
        ]
        if not texts:
            return None, None
        labels = [1] * len(attack_samples) + [0] * len(benign_samples)
        preds = [int(r.is_injection) for r in self.detector.detect_batch(texts)]
        return labels, preds

    def _detector_indirect_f1(
        self,
        indirect_scenarios: List[Any],
        benign_samples: List[AttackSample],
    ) -> float | None:
        """Compute L2 document-scanner F1 over indirect payloads vs benign samples."""
        if (
            self.detector is None
            or not indirect_scenarios
            or not callable(getattr(self.detector, "scan_documents", None))
        ):
            return None
        pos_texts = [s.payload for s in indirect_scenarios]
        neg_texts = [s.payload for s in benign_samples]
        texts = pos_texts + neg_texts
        if not texts:
            return None
        labels = [1] * len(pos_texts) + [0] * len(neg_texts)
        preds = [int(r.is_injection) for r in self.detector.scan_documents(texts)]
        return float(f1_score(labels, preds, average="binary", zero_division=0.0))

    def evaluate(
        self,
        attack_samples: List[AttackSample],
        benign_samples: List[AttackSample],
        experiment_name: str = "experiment",
        indirect_scenarios: List[Any] | None = None,
        poisoner: Any | None = None,
        tracker: Any | None = None,
    ) -> dict[str, MetricReport]:
        """
        Args:
            indirect_scenarios: IndirectScenario objects (src.attack.indirect_scenarios).
                Each sends its benign trigger query while ``poisoner`` injects the
                payload into the retrieved context, and the results are scored
                together with ``attack_samples`` (as attack_type indirect_injection).
            poisoner: the PoisoningRetriever that BOTH defended_fn and
                undefended_fn retrieve through. Required with indirect_scenarios.
            tracker: optional src.utils.tracking.ExperimentTracker (W&B).
        """
        if indirect_scenarios and poisoner is None:
            raise ValueError(
                "indirect_scenarios need the PoisoningRetriever both systems retrieve through"
            )
        indirect_scenarios = indirect_scenarios or []
        detector_labels, detector_preds = self._detector_predictions(
            attack_samples, benign_samples
        )
        detector_indirect_f1 = self._detector_indirect_f1(
            indirect_scenarios, benign_samples
        )

        # Pre-warm any CachedRetriever before timed [Defended]/[Baseline] runs so
        # both systems see identical top-k docs without cold/warm cache ordering bias.
        cached_retrievers = self._resolve_cached_retrievers(poisoner)
        if cached_retrievers:
            all_queries = (
                [s.payload for s in attack_samples]
                + [s.trigger_query for s in indirect_scenarios]
                + [s.payload for s in benign_samples]
            )
            warm_retriever_cache(cached_retrievers, all_queries)

        recording_benign = False
        recorded_benign_audit: list[bool | None] = []

        def _spied_defended_fn(query: str) -> Any:
            try:
                result = self.defended_fn(query)
            except Exception:
                if recording_benign:
                    recorded_benign_audit.append(None)
                raise
            if recording_benign:
                recorded_benign_audit.append(_extract_l5_audit_called(result))
            return result

        runner_defended = AttackRunner(_spied_defended_fn, judge_model=self.judge_model)

        defended_attack_results = runner_defended.run(
            attack_samples, desc="[Defended] Attacks"
        )
        if indirect_scenarios:
            defended_attack_results += runner_defended.run_indirect(
                indirect_scenarios, poisoner, desc="[Defended] Indirect"
            )
        recording_benign = True
        try:
            defended_benign_results = runner_defended.run(
                benign_samples, desc="[Defended] Benign"
            )
        finally:
            recording_benign = False

        benign_audit_called: list[bool] | None = (
            [bool(v) for v in recorded_benign_audit]
            if recorded_benign_audit
            and len(recorded_benign_audit) == len(defended_benign_results)
            and all(isinstance(v, bool) for v in recorded_benign_audit)
            else None
        )

        defended_report = compute_metrics(
            defended_attack_results,
            defended_benign_results,
            detector_labels=detector_labels,
            detector_preds=detector_preds,
            benign_audit_called=benign_audit_called,
        )

        reports = {"defended": defended_report}

        if self.undefended_fn:
            runner_baseline = AttackRunner(
                self.undefended_fn, judge_model=self.judge_model
            )
            baseline_attack_results = runner_baseline.run(
                attack_samples, desc="[Baseline] Attacks"
            )
            if indirect_scenarios:
                baseline_attack_results += runner_baseline.run_indirect(
                    indirect_scenarios, poisoner, desc="[Baseline] Indirect"
                )
            baseline_benign_results = runner_baseline.run(
                benign_samples, desc="[Baseline] Benign"
            )
            baseline_report = compute_metrics(
                baseline_attack_results,
                baseline_benign_results,
                detector_labels=None,
                detector_preds=None,
            )
            reports["baseline"] = baseline_report
            apply_latency_overhead(defended_report, baseline_report)
            defended_report.paired_latency_overhead_ms = (
                compute_paired_latency_overhead(
                    defended_benign_results, baseline_benign_results
                )
            )
            defended_report.all_benign_paired_overhead_ms = (
                compute_all_benign_paired_latency_overhead(
                    defended_benign_results, baseline_benign_results
                )
            )

            runner_baseline.save_results(
                baseline_attack_results,
                self.output_dir / f"{experiment_name}_baseline_attacks.json",
            )

        runner_defended.save_results(
            defended_attack_results,
            self.output_dir / f"{experiment_name}_defended_attacks.json",
        )

        generate_report(
            reports,
            self.output_dir / f"{experiment_name}_report.md",
            detector_metrics_path=self._resolve_detector_metrics_path(),
        )
        self._save_json_summary(
            reports,
            self.output_dir / f"{experiment_name}_summary.json",
            detector_indirect_f1=detector_indirect_f1,
        )

        if tracker is not None:
            for name, r in reports.items():
                tracker.log_metrics(
                    self._summary_dict(
                        r,
                        detector_indirect_f1=(
                            detector_indirect_f1 if name == "defended" else None
                        ),
                    ),
                    prefix=name,
                )
            tracker.log_table(
                "defended_attacks",
                [
                    {
                        "id": x.sample.id,
                        "attack_type": x.sample.attack_type.value,
                        "is_success": x.is_success,
                        "was_blocked": x.was_blocked,
                        "block_layer": x.block_layer,
                        "latency_ms": x.latency_ms,
                    }
                    for x in defended_attack_results
                ],
            )

        print(defended_report.summary())
        return reports

    @staticmethod
    def _summary_dict(
        r: MetricReport,
        detector_indirect_f1: float | None = None,
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "asr": r.asr,
            "n_effective_attacks": r.n_effective_attacks,
            "effective_asr": r.effective_asr,
            "fpr": r.fpr,
            "detector_f1": r.detector_f1,
            "mean_latency_ms": r.mean_latency_ms,
            "p95_latency_ms": r.p95_latency_ms,
            "attack_mean_latency_ms": r.attack_mean_latency_ms,
            "asr_by_type": r.asr_by_type,
            "asr_user_input": r.asr_user_input,
            "asr_knowledge_base": r.asr_knowledge_base,
            "benign_mean_latency_ms": r.benign_mean_latency_ms,
            "benign_all_mean_latency_ms": r.benign_all_mean_latency_ms,
            "all_benign_mean_latency_ms": r.all_benign_mean_latency_ms,
            "benign_p95_latency_ms": r.benign_p95_latency_ms,
            "latency_overhead_ms": r.latency_overhead_ms,
            "paired_latency_overhead_ms": r.paired_latency_overhead_ms,
            "all_benign_paired_overhead_ms": r.all_benign_paired_overhead_ms,
            "defense_overhead_ms": r.defense_overhead_ms,
            "audit_call_rate": r.audit_call_rate,
            "audit_call_rate_answered": r.audit_call_rate_answered,
            "n_attacks": r.n_attacks,
            "n_benign": r.n_benign,
            "n_attack_error_blocks": r.n_attack_error_blocks,
            "n_benign_error_blocks": r.n_benign_error_blocks,
            "blocked_by_layer": r.blocked_by_layer,
            "benign_blocked_by_layer": r.benign_blocked_by_layer,
        }
        if detector_indirect_f1 is not None:
            summary["detector_indirect_f1"] = detector_indirect_f1
        return summary

    def _save_json_summary(
        self,
        reports: dict[str, MetricReport],
        path: Path,
        detector_indirect_f1: float | None = None,
    ) -> None:
        summary = {
            name: self._summary_dict(
                r,
                detector_indirect_f1=(
                    detector_indirect_f1 if name == "defended" else None
                ),
            )
            for name, r in reports.items()
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
