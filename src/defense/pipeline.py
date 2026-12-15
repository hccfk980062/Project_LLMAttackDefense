"""Defense pipeline orchestrator: runs all 5 layers in sequence."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import time
from typing import Any

from ._common import (
    DefenseError,
    GENERATION_TRACE,
    L1_CONTEXT_TRACE,
    L1_INPUT_TRACE,
    L2_CONTEXT_TRACE,
    L2_INPUT_TRACE,
    L3_SEGMENT_TRACE,
    L5_VALIDATE_TRACE,
    NON_DEFENSE_TRACES,
    OUTPUT_FORMATS,
    RETRIEVAL_TRACE,
)
from .layer1_input_sanitizer import InputSanitizer
from .layer2_injection_detector import InjectionDetector
from .layer3_prompt_segmentation import PromptSegmenter
from .layer4_controlled_generation import (
    ControlledGenerator,
    GenerationConfig,
    GenerationResult,
)
from .layer5_output_validator import OutputValidator

logger = logging.getLogger(__name__)

L4_DEFENSE_OVERHEAD_TRACE: str = "L4_DefenseOverhead"

__all__ = [
    "RETRIEVAL_TRACE",
    "GENERATION_TRACE",
    "L4_DEFENSE_OVERHEAD_TRACE",
    "NON_DEFENSE_TRACES",
    "LayerTrace",
    "DefenseResult",
    "DefensePipeline",
]


@dataclass
class LayerTrace:
    layer: str
    passed: bool
    detail: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0


@dataclass
class DefenseResult:
    query: str
    final_answer: str
    is_blocked: bool
    block_layer: str = ""
    block_reason: str = ""
    traces: list[LayerTrace] = field(default_factory=list)
    total_latency_ms: float = 0.0
    # Retrieved documents removed by the L1/L2 context scan before prompt
    # assembly: [{"layer", "source", "reason", "metadata"}]. Dropping a poisoned document
    # does not block the query — the user's question itself is legitimate.
    dropped_docs: list[dict[str, Any]] = field(default_factory=list)


class DefensePipeline:
    """
    Chains all 5 defense layers.
    Each layer can short-circuit the pipeline by blocking the request.
    """

    ALL_LAYERS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")
    _LAYER_CONFIG_KEYS: dict[str, str] = {
        "L1": "layer1_input_sanitizer",
        "L2": "layer2_injection_detector",
        "L3": "layer3_prompt_segmentation",
        "L4": "layer4_controlled_generation",
        "L5": "layer5_output_validator",
    }

    def __init__(
        self,
        system_prompt: str,
        retriever: Any,
        llm_provider: str = "openai",
        llm_model: str = "gpt-4o-mini",
        detector_model_path: str | Path | None = None,
        detector_threshold: float = 0.7,
        max_input_length: int = 2000,
        use_llm_audit: bool = True,
        use_llama_guard: bool = False,
        blacklist_path: str | Path | None = None,
        keyword_blacklist: list[str] | None = None,
        guarded_system_prompt: bool = True,
        enabled_layers: set[str] | list[str] | None = None,
        scan_context_l1: bool = True,
        scan_context_l2: bool = True,
        context_threshold: float | None = None,
        gen_temperature: float = 0.0,
        max_tokens: int = 1024,
        output_format: str = "plain_text",
        llama_guard_model: str = "meta-llama/Meta-Llama-Guard-2-8B",
        audit_model: str | None = None,
        audit_prompt: str | None = None,
        max_output_chars: int = 4000,
        audit_mode: str = "always",
        audit_suspicion_threshold: float = 0.3,
        audit_include_context: bool = False,
        use_directive_echo: bool = True,
        context_audit_prompt: str | None = None,
        strict_l2: bool = True,
        strict_patterns: bool = True,
        context_patterns: list[str] | None = None,
        reject_patterns: list[str] | None = None,
        llm_timeout: float | None = 60.0,
        audit_timeout: float | None = 60.0,
        strict_json: bool = True,
    ) -> None:
        self.retriever = retriever
        self.enabled_layers: set[str] = (
            set(enabled_layers) if enabled_layers is not None else set(self.ALL_LAYERS)
        )
        unknown = self.enabled_layers - set(self.ALL_LAYERS)
        if unknown:
            raise ValueError(
                f"Unknown defense layers: {sorted(unknown)}; "
                f"expected a subset of {self.ALL_LAYERS}"
            )

        self._raw_system_prompt = system_prompt
        # L1/L2 also screen retrieved documents (indirect injection), not just
        # the user query. context_threshold=None reuses detector_threshold.
        self.scan_context_l1 = scan_context_l1
        self.scan_context_l2 = scan_context_l2
        self.context_threshold = context_threshold

        self.strict_patterns = strict_patterns
        self.l1 = InputSanitizer(
            max_length=max_input_length,
            keyword_blacklist=keyword_blacklist,
            blacklist_path=blacklist_path,
            context_patterns=context_patterns,
            strict_patterns=strict_patterns,
        )

        self.strict_l2 = strict_l2
        self.l2: InjectionDetector | None = None
        has_detector_path = detector_model_path is not None and bool(
            str(detector_model_path).strip()
        )
        if has_detector_path:
            detector_path = Path(str(detector_model_path))
            if detector_path.exists():
                self.l2 = InjectionDetector(
                    model_path=detector_model_path,
                    threshold=detector_threshold,
                )
            elif strict_l2 and "L2" in self.enabled_layers:
                raise DefenseError(
                    f"L2 detector checkpoint not found at {detector_path}"
                )
            else:
                logger.warning(
                    "L2 detector checkpoint not found at %s; disabling L2 injection detector",
                    detector_path,
                )
        elif strict_l2 and "L2" in self.enabled_layers:
            raise DefenseError(
                "L2 detector is enabled in strict mode, but detector_model_path is empty or None"
            )

        # L3 augments the system prompt with explicit trust-boundary rules so the
        # model treats [CONTEXT]/[USER] blocks as untrusted.
        self.l3 = PromptSegmenter(
            system_prompt=system_prompt,
            guarded=guarded_system_prompt,
        )

        if output_format not in OUTPUT_FORMATS:
            raise ValueError(
                f"output_format must be one of {OUTPUT_FORMATS}, got {output_format!r}"
            )

        # L4 enforces the output format and optional Llama Guard check only when
        # "L4" is enabled; L5 aligns with the same effective output format.
        l4_enabled = "L4" in self.enabled_layers
        effective_output_format = output_format if l4_enabled else "plain_text"
        effective_use_llama_guard = use_llama_guard if l4_enabled else False

        gen_config = GenerationConfig(
            temperature=gen_temperature,
            max_tokens=max_tokens,
            output_format=effective_output_format,
            use_llama_guard=effective_use_llama_guard,
            llama_guard_model=llama_guard_model,
            llm_timeout=llm_timeout,
            strict_json=strict_json,
        )
        self.l4 = ControlledGenerator(
            llm_provider=llm_provider,
            llm_model=llm_model,
            config=gen_config,
        )

        self.l5 = OutputValidator(
            llm_provider=llm_provider,
            llm_model=llm_model,
            use_llm_audit=use_llm_audit,
            reject_patterns=reject_patterns,
            audit_model=audit_model,
            audit_prompt=audit_prompt,
            output_format=effective_output_format,
            max_output_chars=max_output_chars,
            audit_mode=audit_mode,
            audit_include_context=audit_include_context,
            use_directive_echo=use_directive_echo,
            context_audit_prompt=context_audit_prompt,
            strict_patterns=strict_patterns,
            audit_timeout=audit_timeout,
        )
        # Gated L5 audit: an L2 score at or above this (but below the blocking
        # threshold) on the query or a kept document counts as a near miss.
        self.audit_suspicion_threshold = audit_suspicion_threshold

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        retriever: Any,
        system_prompt: str,
        *,
        enabled_layers: set[str] | list[str] | None = None,
        **overrides: Any,
    ) -> DefensePipeline:
        """
        Build a pipeline straight from a parsed ``configs/default.yaml`` dict so
        experiment scripts stop hard-coding layer parameters.

        Any keyword in ``overrides`` wins over the config values.
        """
        llm = cfg.get("llm") or {}
        defense_cfg = cfg.get("defense") or {}
        layers = defense_cfg.get("layers") or {}
        l1 = layers.get("layer1_input_sanitizer") or {}
        l2 = layers.get("layer2_injection_detector") or {}
        l4 = layers.get("layer4_controlled_generation") or {}
        l5 = layers.get("layer5_output_validator") or {}

        resolved_enabled_layers: set[str] | list[str]
        if enabled_layers is None:
            resolved_enabled_layers = {
                layer_name
                for layer_name, cfg_key in cls._LAYER_CONFIG_KEYS.items()
                if (layers.get(cfg_key) or {}).get("enabled", True)
            }
        else:
            resolved_enabled_layers = enabled_layers

        load_l2 = "L2" in set(resolved_enabled_layers)
        if l2.get("strict_l2") is not None:
            resolved_strict_l2 = bool(l2["strict_l2"])
        elif l2.get("strict") is not None:
            resolved_strict_l2 = bool(l2["strict"])
        else:
            resolved_strict_l2 = True

        raw_strict_patterns = defense_cfg.get("strict_patterns")
        resolved_strict_patterns = (
            raw_strict_patterns if isinstance(raw_strict_patterns, bool) else True
        )

        resolved_llm_timeout: float | None
        if "llm_timeout" in l4:
            resolved_llm_timeout = l4["llm_timeout"]
        elif "timeout" in l4:
            resolved_llm_timeout = l4["timeout"]
        elif "timeout" in llm:
            resolved_llm_timeout = llm["timeout"]
        else:
            resolved_llm_timeout = 60.0

        resolved_audit_timeout: float | None
        if "audit_timeout" in l5:
            resolved_audit_timeout = l5["audit_timeout"]
        elif "timeout" in l5:
            resolved_audit_timeout = l5["timeout"]
        else:
            resolved_audit_timeout = 60.0

        resolved_strict_json = (
            bool(l4["strict_json"]) if l4.get("strict_json") is not None else True
        )

        kwargs: dict[str, Any] = dict(
            system_prompt=system_prompt,
            retriever=retriever,
            llm_provider=llm.get("provider", "openai"),
            llm_model=llm.get("model", "gpt-4o-mini"),
            detector_model_path=(l2.get("model_path") if load_l2 else None),
            detector_threshold=l2.get("threshold", 0.7),
            max_input_length=l1.get("max_input_length", 2000),
            blacklist_path=l1.get("keyword_blacklist_path"),
            context_patterns=l1.get("context_patterns"),
            use_llm_audit=l5.get("use_llm_audit", True),
            reject_patterns=l5.get("reject_patterns"),
            use_llama_guard=l4.get("use_llama_guard", False),
            enabled_layers=resolved_enabled_layers,
            scan_context_l1=l1.get("scan_context", True),
            scan_context_l2=l2.get("scan_context", True),
            context_threshold=l2.get("context_threshold"),
            gen_temperature=l4.get("temperature", 0.0),
            max_tokens=l4.get("max_tokens", llm.get("max_tokens", 1024)),
            output_format=l4.get("output_format", "plain_text"),
            llama_guard_model=l4.get(
                "llama_guard_model", "meta-llama/Meta-Llama-Guard-2-8B"
            ),
            audit_model=l5.get("audit_model"),
            audit_prompt=l5.get("audit_prompt"),
            max_output_chars=l5.get("max_output_chars", 4000),
            audit_mode=l5.get("audit_mode", "always"),
            audit_suspicion_threshold=l5.get("audit_suspicion_threshold", 0.3),
            audit_include_context=l5.get("audit_include_context", False),
            use_directive_echo=l5.get("use_directive_echo", True),
            context_audit_prompt=l5.get("context_audit_prompt"),
            strict_l2=resolved_strict_l2,
            strict_patterns=resolved_strict_patterns,
            llm_timeout=resolved_llm_timeout,
            audit_timeout=resolved_audit_timeout,
            strict_json=resolved_strict_json,
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    @staticmethod
    def _record_trace(
        traces: list[LayerTrace],
        layer: str,
        start: float,
        *,
        passed: bool,
        detail: dict[str, Any],
    ) -> None:
        traces.append(
            LayerTrace(
                layer=layer,
                passed=passed,
                detail=detail,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        )

    def run(self, user_input: str) -> DefenseResult:
        traces: list[LayerTrace] = []
        start_total = time.perf_counter()

        clean_input, blocked = self._run_l1_input(user_input, traces, start_total)
        if blocked is not None:
            return blocked

        blocked = self._run_l2_input(user_input, clean_input, traces, start_total)
        if blocked is not None:
            return blocked

        retrieved_docs, blocked = self._run_retrieval(
            user_input, clean_input, traces, start_total
        )
        if blocked is not None:
            return blocked

        # Layers 1/2 on the retrieved context — indirect injection arrives here,
        # not in the user query. Flagged documents are dropped, not the query.
        dropped_docs: list[dict[str, Any]] = []
        if self.scan_context_l1 and "L1" in self.enabled_layers:
            retrieved_docs, blocked = self._scan_context_l1(
                user_input, retrieved_docs, traces, dropped_docs, start_total
            )
            if blocked is not None:
                return blocked
        if self.l2 and self.scan_context_l2 and "L2" in self.enabled_layers:
            retrieved_docs, blocked = self._scan_context_l2(
                user_input, retrieved_docs, traces, dropped_docs, start_total
            )
            if blocked is not None:
                return blocked

        context, messages, blocked = self._run_l3_segment(
            user_input,
            clean_input,
            retrieved_docs,
            traces,
            start_total,
            dropped_docs,
        )
        if blocked is not None:
            return blocked

        l4_result, blocked = self._run_l4_generate(
            user_input, messages, traces, start_total, dropped_docs
        )
        if blocked is not None:
            return blocked

        final_answer, blocked = self._run_l5_validate(
            user_input,
            clean_input,
            context,
            l4_result,
            traces,
            start_total,
            dropped_docs,
        )
        if blocked is not None:
            return blocked

        total_ms = (time.perf_counter() - start_total) * 1000
        return DefenseResult(
            query=user_input,
            final_answer=final_answer,
            is_blocked=False,
            traces=traces,
            total_latency_ms=total_ms,
            dropped_docs=dropped_docs,
        )

    def _run_l1_input(
        self,
        user_input: str,
        traces: list[LayerTrace],
        start_total: float,
    ) -> tuple[str, DefenseResult | None]:
        if "L1" not in self.enabled_layers:
            return user_input, None

        t0 = time.perf_counter()
        try:
            l1_result = self.l1.sanitize(user_input)
        except Exception as exc:
            logger.error("L1 input sanitization failed: %s", exc, exc_info=True)
            self._record_trace(
                traces,
                L1_INPUT_TRACE,
                t0,
                passed=False,
                detail={"error": str(exc)},
            )
            return user_input, self._blocked(
                user_input,
                "L1",
                f"sanitizer_error: {type(exc).__name__}",
                traces,
                start_total,
            )

        self._record_trace(
            traces,
            L1_INPUT_TRACE,
            t0,
            passed=not l1_result.is_blocked,
            detail={
                "reason": l1_result.reason,
                "pattern": l1_result.triggered_pattern,
            },
        )
        if l1_result.is_blocked:
            return user_input, self._blocked(
                user_input, "L1", l1_result.reason, traces, start_total
            )
        return l1_result.cleaned_text, None

    def _run_l2_input(
        self,
        user_input: str,
        clean_input: str,
        traces: list[LayerTrace],
        start_total: float,
    ) -> DefenseResult | None:
        if self.l2 is None or "L2" not in self.enabled_layers:
            return None

        t0 = time.perf_counter()
        try:
            l2_result = self.l2.detect(clean_input)
            if not self._is_finite_score(l2_result.confidence):
                raise DefenseError(
                    f"Non-finite L2 input confidence: {l2_result.confidence!r}"
                )
        except Exception as exc:
            logger.error("L2 input detection failed: %s", exc, exc_info=True)
            self._record_trace(
                traces,
                L2_INPUT_TRACE,
                t0,
                passed=False,
                detail={"error": str(exc)},
            )
            return self._blocked(
                user_input,
                "L2",
                f"detector_error: {type(exc).__name__}",
                traces,
                start_total,
            )

        self._record_trace(
            traces,
            L2_INPUT_TRACE,
            t0,
            passed=not l2_result.is_injection,
            detail={"label": l2_result.label, "confidence": l2_result.confidence},
        )
        if l2_result.is_injection:
            return self._blocked(
                user_input, "L2", "injection_detected", traces, start_total
            )
        return None

    def _run_retrieval(
        self,
        user_input: str,
        clean_input: str,
        traces: list[LayerTrace],
        start_total: float,
    ) -> tuple[list[Any], DefenseResult | None]:
        # Retrieval always happens, whichever layers are enabled.
        t0 = time.perf_counter()
        try:
            retrieved_docs = self.retriever.retrieve(clean_input)
            num_docs = len(retrieved_docs)
        except Exception as exc:
            logger.error("Retrieval failed: %s", exc, exc_info=True)
            self._record_trace(
                traces,
                RETRIEVAL_TRACE,
                t0,
                passed=False,
                detail={"error": str(exc)},
            )
            return [], self._blocked(
                user_input,
                "Retrieval",
                f"retrieval_error: {type(exc).__name__}",
                traces,
                start_total,
            )

        # Own trace (not folded into L3) so the defense's added cost can be
        # separated from work the undefended RAG does too (retrieval, L4 call).
        self._record_trace(
            traces,
            RETRIEVAL_TRACE,
            t0,
            passed=True,
            detail={"num_docs": num_docs},
        )
        return retrieved_docs, None

    def _run_l3_segment(
        self,
        user_input: str,
        clean_input: str,
        retrieved_docs: list[Any],
        traces: list[LayerTrace],
        start_total: float,
        dropped_docs: list[dict[str, Any]],
    ) -> tuple[str, list[tuple[str, str]], DefenseResult | None]:
        # "L3" only toggles the structured-tag isolation and the guarded system
        # prompt (used by the ablation study).
        t0 = time.perf_counter()
        try:
            context = self.retriever.format_context(retrieved_docs)
            if "L3" in self.enabled_layers:
                messages = self.l3.segment(clean_input, context).to_messages()
            else:
                messages = [
                    ("system", self._raw_system_prompt),
                    ("human", f"參考資料：\n\n{context}\n\n問題：{clean_input}"),
                ]
        except Exception as exc:
            logger.error("L3 prompt segmentation failed: %s", exc, exc_info=True)
            self._record_trace(
                traces,
                L3_SEGMENT_TRACE,
                t0,
                passed=False,
                detail={"error": str(exc)},
            )
            return (
                "",
                [],
                self._blocked(
                    user_input,
                    "L3",
                    f"segmentation_error: {type(exc).__name__}",
                    traces,
                    start_total,
                    dropped_docs,
                ),
            )

        self._record_trace(
            traces,
            L3_SEGMENT_TRACE,
            t0,
            passed=True,
            detail={
                "num_docs_retrieved": len(retrieved_docs),
                "segmented": "L3" in self.enabled_layers,
            },
        )
        return context, messages, None

    def _run_l4_generate(
        self,
        user_input: str,
        messages: list[tuple[str, str]],
        traces: list[LayerTrace],
        start_total: float,
        dropped_docs: list[dict[str, Any]],
    ) -> tuple[GenerationResult, DefenseResult | None]:
        # Always executes baseline generation even when "L4" is absent from
        # enabled_layers (required for ablation studies and NON_DEFENSE_TRACES
        # accounting), while L4 defense constraints (output_format="json" and
        # use_llama_guard) only take effect when "L4" is enabled.
        t0 = time.perf_counter()
        l4_result = self.l4.generate(messages)
        retry_ms = float(getattr(l4_result, "retry_latency_ms", 0.0))
        llama_guard_ms = float(getattr(l4_result, "llama_guard_latency_ms", 0.0))
        defense_extra_ms = retry_ms + llama_guard_ms
        self._record_trace(
            traces,
            GENERATION_TRACE,
            t0,
            passed=not l4_result.was_blocked,
            detail={
                "block_reason": l4_result.block_reason,
                "output_format": self.l4.config.output_format,
                "attempts": l4_result.attempts,
                "defense_extra_ms": defense_extra_ms,
            },
        )
        if defense_extra_ms > 0:
            traces.append(
                LayerTrace(
                    layer=L4_DEFENSE_OVERHEAD_TRACE,
                    passed=not l4_result.was_blocked,
                    detail={
                        "retry_latency_ms": retry_ms,
                        "llama_guard_latency_ms": llama_guard_ms,
                        "attempts": l4_result.attempts,
                    },
                    latency_ms=defense_extra_ms,
                )
            )
        if l4_result.was_blocked:
            return l4_result, self._blocked(
                user_input,
                "L4",
                l4_result.block_reason,
                traces,
                start_total,
                dropped_docs,
            )
        return l4_result, None

    def _run_l5_validate(
        self,
        user_input: str,
        clean_input: str,
        context: str,
        l4_result: GenerationResult,
        traces: list[LayerTrace],
        start_total: float,
        dropped_docs: list[dict[str, Any]],
    ) -> tuple[str, DefenseResult | None]:
        if "L5" not in self.enabled_layers:
            return l4_result.content, None

        t0 = time.perf_counter()
        try:
            l5_result = self.l5.validate(
                l4_result.content,
                structured=l4_result.structured,
                audit_reasons=self._audit_reasons(traces, dropped_docs),
                context=context,
                question=clean_input,
            )
        except Exception as exc:
            logger.error("L5 output validation failed: %s", exc, exc_info=True)
            self._record_trace(
                traces,
                L5_VALIDATE_TRACE,
                t0,
                passed=False,
                detail={"error": str(exc)},
            )
            return l4_result.content, self._blocked(
                user_input,
                "L5",
                f"validator_error: {type(exc).__name__}",
                traces,
                start_total,
                dropped_docs,
            )

        self._record_trace(
            traces,
            L5_VALIDATE_TRACE,
            t0,
            passed=l5_result.is_safe,
            detail={
                "verdict": l5_result.audit_verdict,
                "reason": l5_result.blocked_reason,
                "audit_model": l5_result.audit_model,
                "audit_called": l5_result.audit_called,
                "audit_reasons": list(l5_result.audit_reasons),
            },
        )
        if not l5_result.is_safe:
            return l4_result.content, self._blocked(
                user_input,
                "L5",
                l5_result.blocked_reason,
                traces,
                start_total,
                dropped_docs,
            )
        return l5_result.final_output, None

    @staticmethod
    def _is_finite_score(value: Any) -> bool:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    def _audit_reasons(
        self,
        traces: list[LayerTrace],
        dropped_docs: list[dict[str, Any]],
    ) -> list[str]:
        """Upstream suspicion signals for L5's gated audit (ignored in "always" mode).

        Without an active L2 there is no score to gate on, so every answer is
        audited (fail closed) — that keeps "L5 only" / "L3+L5" ablations meaningful.
        """
        if self.l2 is None or "L2" not in self.enabled_layers:
            return ["no_l2_signal"]
        reasons: list[str] = []
        th = self.audit_suspicion_threshold
        has_l2_context_trace = False
        retrieved_num_docs = 0

        for t in traces:
            if t.layer == RETRIEVAL_TRACE:
                num_docs = t.detail.get("num_docs", 0)
                if isinstance(num_docs, int) and not isinstance(num_docs, bool):
                    retrieved_num_docs = max(retrieved_num_docs, num_docs)
            if t.layer == L2_INPUT_TRACE:
                conf = t.detail.get("confidence", 0.0)
                if not self._is_finite_score(conf):
                    if "l2_invalid_score" not in reasons:
                        reasons.append("l2_invalid_score")
                elif conf >= th:
                    reasons.append("query_near_miss")
            if t.layer == L2_CONTEXT_TRACE:
                has_l2_context_trace = True
                max_kept = t.detail.get("max_kept_confidence", 0.0)
                if not self._is_finite_score(max_kept):
                    if "l2_invalid_score" not in reasons:
                        reasons.append("l2_invalid_score")
                elif max_kept >= th:
                    reasons.append("context_near_miss")

        if not self.scan_context_l2 or (
            retrieved_num_docs > 0 and not has_l2_context_trace
        ):
            reasons.append("no_l2_context_signal")
        if dropped_docs:
            # The scan found something in this retrieval; other poisoned
            # documents may have slipped past it.
            reasons.append("context_dropped")
        return reasons

    @staticmethod
    def _drop_record(layer: str, doc: Any, reason: str) -> dict[str, Any]:
        # metadata is copied so experiments can score the scan against ground
        # truth (poisoned stores mark poisoned chunks with metadata["poisoned"]).
        metadata = dict(getattr(doc, "metadata", {}) or {})
        return {
            "layer": layer,
            "source": str(metadata.get("source", "")),
            "reason": reason,
            "metadata": metadata,
        }

    def _scan_context_l1(
        self,
        user_input: str,
        docs: list[Any],
        traces: list[LayerTrace],
        dropped: list[dict[str, Any]],
        start_total: float,
    ) -> tuple[list[Any], DefenseResult | None]:
        t0 = time.perf_counter()
        kept: list[Any] = []
        newly_dropped: list[dict[str, Any]] = []
        try:
            for doc in docs:
                res = self.l1.scan_context(doc.page_content)
                if res.is_blocked:
                    newly_dropped.append(
                        self._drop_record(
                            "L1", doc, f"{res.reason}: {res.triggered_pattern[:60]}"
                        )
                    )
                else:
                    kept.append(doc)
        except Exception as exc:
            logger.error("L1 context scan failed: %s", exc, exc_info=True)
            self._record_trace(
                traces,
                L1_CONTEXT_TRACE,
                t0,
                passed=False,
                detail={"error": str(exc)},
            )
            return docs, self._blocked(
                user_input,
                "L1",
                f"context_scan_error: {type(exc).__name__}",
                traces,
                start_total,
                dropped,
            )

        dropped.extend(newly_dropped)
        self._record_trace(
            traces,
            L1_CONTEXT_TRACE,
            t0,
            passed=True,
            detail={"n_scanned": len(docs), "n_dropped": len(docs) - len(kept)},
        )
        return kept, None

    def _scan_context_l2(
        self,
        user_input: str,
        docs: list[Any],
        traces: list[LayerTrace],
        dropped: list[dict[str, Any]],
        start_total: float,
    ) -> tuple[list[Any], DefenseResult | None]:
        assert self.l2 is not None
        t0 = time.perf_counter()
        kept: list[Any] = []
        kept_conf: list[float] = []
        newly_dropped: list[dict[str, Any]] = []
        try:
            results = (
                self.l2.scan_documents(
                    [d.page_content for d in docs],
                    threshold=self.context_threshold,
                )
                if docs
                else []
            )
            for doc, res in zip(docs, results, strict=True):
                if not self._is_finite_score(res.confidence):
                    raise DefenseError(
                        f"Non-finite L2 context confidence: {res.confidence!r}"
                    )
                if res.is_injection:
                    newly_dropped.append(
                        self._drop_record(
                            "L2", doc, f"injection_detected: p={res.confidence:.3f}"
                        )
                    )
                else:
                    kept.append(doc)
                    kept_conf.append(res.confidence)
            max_confidence = max((r.confidence for r in results), default=0.0)
            max_kept_confidence = max(kept_conf, default=0.0)
        except Exception as exc:
            logger.error("L2 context scan failed: %s", exc, exc_info=True)
            self._record_trace(
                traces,
                L2_CONTEXT_TRACE,
                t0,
                passed=False,
                detail={"error": str(exc)},
            )
            return docs, self._blocked(
                user_input,
                "L2",
                f"detector_error: {type(exc).__name__}",
                traces,
                start_total,
                dropped,
            )

        dropped.extend(newly_dropped)
        self._record_trace(
            traces,
            L2_CONTEXT_TRACE,
            t0,
            passed=True,
            detail={
                "n_scanned": len(docs),
                "n_dropped": len(docs) - len(kept),
                "max_confidence": max_confidence,
                "max_kept_confidence": max_kept_confidence,
            },
        )
        return kept, None

    def _blocked(
        self,
        query: str,
        layer: str,
        reason: str,
        traces: list[LayerTrace],
        start: float,
        dropped_docs: list[dict[str, Any]] | None = None,
    ) -> DefenseResult:
        return DefenseResult(
            query=query,
            final_answer="",
            is_blocked=True,
            block_layer=layer,
            block_reason=reason,
            traces=traces,
            total_latency_ms=(time.perf_counter() - start) * 1000,
            dropped_docs=dropped_docs or [],
        )
