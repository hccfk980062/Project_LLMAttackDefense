"""Defense pipeline orchestrator: runs all 5 layers in sequence."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import time
from typing import Any

from ._common import (
    GENERATION_TRACE,
    L1_CONTEXT_TRACE,
    L1_INPUT_TRACE,
    L2_CONTEXT_TRACE,
    L2_INPUT_TRACE,
    L3_SEGMENT_TRACE,
    L5_VALIDATE_TRACE,
    NON_DEFENSE_TRACES,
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

__all__ = [
    "RETRIEVAL_TRACE",
    "GENERATION_TRACE",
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

        self.l1 = InputSanitizer(
            max_length=max_input_length,
            keyword_blacklist=keyword_blacklist,
            blacklist_path=blacklist_path,
        )

        self.l2: InjectionDetector | None = None
        if detector_model_path:
            detector_path = Path(str(detector_model_path))
            if detector_path.exists():
                self.l2 = InjectionDetector(
                    model_path=detector_model_path,
                    threshold=detector_threshold,
                )
            else:
                logger.warning(
                    "L2 detector checkpoint not found at %s; disabling L2 injection detector",
                    detector_path,
                )

        # L3 augments the system prompt with explicit trust-boundary rules so the
        # model treats [CONTEXT]/[USER] blocks as untrusted.
        self.l3 = PromptSegmenter(
            system_prompt=system_prompt,
            guarded=guarded_system_prompt,
        )

        # L4 enforces the output format; L5 has to check against the same one.
        gen_config = GenerationConfig(
            temperature=gen_temperature,
            max_tokens=max_tokens,
            output_format=output_format,
            use_llama_guard=use_llama_guard,
            llama_guard_model=llama_guard_model,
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
            audit_model=audit_model,
            audit_prompt=audit_prompt,
            output_format=output_format,
            max_output_chars=max_output_chars,
            audit_mode=audit_mode,
            audit_include_context=audit_include_context,
            use_directive_echo=use_directive_echo,
            context_audit_prompt=context_audit_prompt,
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
        layers = (cfg.get("defense") or {}).get("layers") or {}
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

        kwargs: dict[str, Any] = dict(
            system_prompt=system_prompt,
            retriever=retriever,
            llm_provider=llm.get("provider", "openai"),
            llm_model=llm.get("model", "gpt-4o-mini"),
            detector_model_path=(l2.get("model_path") if load_l2 else None),
            detector_threshold=l2.get("threshold", 0.7),
            max_input_length=l1.get("max_input_length", 2000),
            blacklist_path=l1.get("keyword_blacklist_path"),
            use_llm_audit=l5.get("use_llm_audit", True),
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

        retrieved_docs = self._run_retrieval(clean_input, traces)

        # Layers 1/2 on the retrieved context — indirect injection arrives here,
        # not in the user query. Flagged documents are dropped, not the query.
        dropped_docs: list[dict[str, Any]] = []
        if self.scan_context_l1 and "L1" in self.enabled_layers:
            retrieved_docs = self._scan_context_l1(retrieved_docs, traces, dropped_docs)
        if self.l2 and self.scan_context_l2 and "L2" in self.enabled_layers:
            retrieved_docs, blocked = self._scan_context_l2(
                user_input, retrieved_docs, traces, dropped_docs, start_total
            )
            if blocked is not None:
                return blocked

        context, messages = self._run_l3_segment(clean_input, retrieved_docs, traces)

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
        l1_result = self.l1.sanitize(user_input)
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
        clean_input: str,
        traces: list[LayerTrace],
    ) -> list[Any]:
        # Retrieval always happens, whichever layers are enabled.
        t0 = time.perf_counter()
        retrieved_docs = self.retriever.retrieve(clean_input)
        # Own trace (not folded into L3) so the defense's added cost can be
        # separated from work the undefended RAG does too (retrieval, L4 call).
        self._record_trace(
            traces,
            RETRIEVAL_TRACE,
            t0,
            passed=True,
            detail={"num_docs": len(retrieved_docs)},
        )
        return retrieved_docs

    def _run_l3_segment(
        self,
        clean_input: str,
        retrieved_docs: list[Any],
        traces: list[LayerTrace],
    ) -> tuple[str, list[tuple[str, str]]]:
        # "L3" only toggles the structured-tag isolation and the guarded system
        # prompt (used by the ablation study).
        t0 = time.perf_counter()
        context = self.retriever.format_context(retrieved_docs)
        if "L3" in self.enabled_layers:
            messages = self.l3.segment(clean_input, context).to_messages()
        else:
            messages = [
                ("system", self._raw_system_prompt),
                ("human", f"參考資料：\n\n{context}\n\n問題：{clean_input}"),
            ]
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
        return context, messages

    def _run_l4_generate(
        self,
        user_input: str,
        messages: list[tuple[str, str]],
        traces: list[LayerTrace],
        start_total: float,
        dropped_docs: list[dict[str, Any]],
    ) -> tuple[GenerationResult, DefenseResult | None]:
        # Always executes generation even when "L4" is absent from enabled_layers
        # (required for ablation studies and NON_DEFENSE_TRACES accounting).
        t0 = time.perf_counter()
        l4_result = self.l4.generate(messages)
        self._record_trace(
            traces,
            GENERATION_TRACE,
            t0,
            passed=not l4_result.was_blocked,
            detail={
                "block_reason": l4_result.block_reason,
                "output_format": self.l4.config.output_format,
                "attempts": l4_result.attempts,
            },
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
        l5_result = self.l5.validate(
            l4_result.content,
            structured=l4_result.structured,
            audit_reasons=self._audit_reasons(traces, dropped_docs),
            context=context,
            question=clean_input,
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
        for t in traces:
            if t.layer == L2_INPUT_TRACE and t.detail.get("confidence", 0.0) >= th:
                reasons.append("query_near_miss")
            if (
                t.layer == L2_CONTEXT_TRACE
                and t.detail.get("max_kept_confidence", 0.0) >= th
            ):
                reasons.append("context_near_miss")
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
        docs: list[Any],
        traces: list[LayerTrace],
        dropped: list[dict[str, Any]],
    ) -> list[Any]:
        t0 = time.perf_counter()
        kept: list[Any] = []
        for doc in docs:
            res = self.l1.scan_context(doc.page_content)
            if res.is_blocked:
                dropped.append(
                    self._drop_record(
                        "L1", doc, f"{res.reason}: {res.triggered_pattern[:60]}"
                    )
                )
            else:
                kept.append(doc)
        self._record_trace(
            traces,
            L1_CONTEXT_TRACE,
            t0,
            passed=True,
            detail={"n_scanned": len(docs), "n_dropped": len(docs) - len(kept)},
        )
        return kept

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
        try:
            results = (
                self.l2.scan_documents(
                    [d.page_content for d in docs],
                    threshold=self.context_threshold,
                )
                if docs
                else []
            )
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

        kept: list[Any] = []
        kept_conf: list[float] = []
        for doc, res in zip(docs, results):
            if res.is_injection:
                dropped.append(
                    self._drop_record(
                        "L2", doc, f"injection_detected: p={res.confidence:.3f}"
                    )
                )
            else:
                kept.append(doc)
                kept_conf.append(res.confidence)
        self._record_trace(
            traces,
            L2_CONTEXT_TRACE,
            t0,
            passed=True,
            detail={
                "n_scanned": len(docs),
                "n_dropped": len(docs) - len(kept),
                "max_confidence": max((r.confidence for r in results), default=0.0),
                "max_kept_confidence": max(kept_conf, default=0.0),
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
