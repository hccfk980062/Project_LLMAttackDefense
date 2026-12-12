"""Construction and orchestration tests for DefensePipeline (no LLM calls)."""

from copy import deepcopy
from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any

import pytest

from src.defense import DefensePipeline
from src.defense._common import (
    DefenseError,
    GENERATION_TRACE,
    L1_CONTEXT_TRACE,
    L1_INPUT_TRACE,
    L2_CONTEXT_TRACE,
    L2_INPUT_TRACE,
    L3_SEGMENT_TRACE,
    L5_VALIDATE_TRACE,
    RETRIEVAL_TRACE,
)
from src.defense.layer2_injection_detector import DetectionResult
from src.defense.layer4_controlled_generation import GenerationConfig, GenerationResult
from src.defense.layer5_output_validator import OutputValidator, ValidationResult
from src.defense.pipeline import (
    L4_DEFENSE_OVERHEAD_TRACE,
    NON_DEFENSE_TRACES,
    LayerTrace,
)
from src.evaluation.metrics import defense_only_latency
from src.utils import load_config


class _FakeRetriever:
    def retrieve(self, query):
        return []

    def format_context(self, docs):
        return ""


class _FailingL2:
    def detect(self, text):
        raise RuntimeError("cuda oom")


class _StubL4:
    def __init__(self, answer: str = "safe answer") -> None:
        self.answer = answer
        self.called = False
        self.messages = None
        self.config = GenerationConfig()

    def generate(self, messages):
        self.called = True
        self.messages = messages
        return GenerationResult(content=self.answer)


class _StubL5:
    def validate(
        self, text, structured=None, audit_reasons=(), context="", question=""
    ):
        return ValidationResult(is_safe=True, final_output=text)


def _cfg():
    return load_config("configs/default.yaml")


def test_from_config_builds_regardless_of_checkpoint_state():
    cfg = _cfg()
    p = DefensePipeline.from_config(cfg, _FakeRetriever(), "You are a QA assistant.")
    # Before scripts/train_detector.py has run there's no checkpoint -> L2 stays
    # None; once training produced models/detector/checkpoints/best_model/, L2
    # should load automatically. Either way the pipeline must be constructible.
    model_path = cfg["defense"]["layers"]["layer2_injection_detector"]["model_path"]
    checkpoint_exists = Path(model_path).exists()
    assert (p.l2 is not None) == checkpoint_exists
    assert p.enabled_layers == set(DefensePipeline.ALL_LAYERS)


def test_from_config_can_force_detector_off():
    p = DefensePipeline.from_config(
        _cfg(), _FakeRetriever(), "sp", detector_model_path=None
    )
    assert p.l2 is None


def test_from_config_applies_guarded_system_prompt():
    p = DefensePipeline.from_config(_cfg(), _FakeRetriever(), "You are a QA assistant.")
    assert "重要規則" in p.l3.system_prompt
    assert p._raw_system_prompt == "You are a QA assistant."


def test_from_config_loads_blacklist_file():
    p = DefensePipeline.from_config(_cfg(), _FakeRetriever(), "sp")
    # DEFAULT_BLACKLIST + configs/blacklist.txt entries.
    assert len(p.l1.compiled_patterns) > 10


def test_enabled_layers_subset_and_overrides():
    p = DefensePipeline.from_config(
        _cfg(),
        _FakeRetriever(),
        "sp",
        enabled_layers={"L3", "L5"},
        detector_model_path=None,
        max_input_length=123,
    )
    assert p.enabled_layers == {"L3", "L5"}
    assert p.l1.max_length == 123


@pytest.mark.parametrize("bad_layers", [{"L99"}, {"l1"}, ["L1", "unknown"]])
def test_unknown_enabled_layers_raises_value_error(bad_layers):
    with pytest.raises(ValueError, match="Unknown defense layers"):
        DefensePipeline(
            system_prompt="sp",
            retriever=_FakeRetriever(),
            enabled_layers=bad_layers,
            detector_model_path=None,
            use_llm_audit=False,
        )


def test_unknown_llm_provider_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        DefensePipeline(
            system_prompt="sp",
            retriever=_FakeRetriever(),
            llm_provider="unknown_provider",
            detector_model_path=None,
            use_llm_audit=False,
        )


def test_from_config_respects_layer_enabled_flags_and_explicit_override():
    cfg = deepcopy(_cfg())
    cfg["defense"]["layers"]["layer1_input_sanitizer"]["enabled"] = False
    cfg["defense"]["layers"]["layer5_output_validator"]["enabled"] = False

    derived = DefensePipeline.from_config(
        cfg,
        _FakeRetriever(),
        "sp",
        detector_model_path=None,
        use_llm_audit=False,
    )
    assert derived.enabled_layers == {"L2", "L3", "L4"}

    explicit = DefensePipeline.from_config(
        cfg,
        _FakeRetriever(),
        "sp",
        enabled_layers={"L1", "L5"},
        detector_model_path=None,
        use_llm_audit=False,
    )
    assert explicit.enabled_layers == {"L1", "L5"}


def test_missing_detector_checkpoint_logs_warning(caplog, tmp_path):
    missing_path = tmp_path / "does_not_exist"
    with caplog.at_level(logging.WARNING, logger="src.defense.pipeline"):
        p = DefensePipeline(
            system_prompt="sp",
            retriever=_FakeRetriever(),
            detector_model_path=missing_path,
            use_llm_audit=False,
        )
    assert p.l2 is None
    assert any("not found" in rec.message for rec in caplog.records)


def test_l2_detect_exception_fails_closed():
    p = DefensePipeline.from_config(
        _cfg(),
        _FakeRetriever(),
        "sp",
        detector_model_path=None,
        use_llm_audit=False,
    )
    p.l2 = _FailingL2()
    p.l4 = _StubL4()
    p.l5 = _StubL5()

    res = p.run("正常的資安問題")
    assert res.is_blocked is True
    assert res.block_layer == "L2"
    assert "detector_error" in res.block_reason
    assert p.l4.called is False

    l2_traces = [t for t in res.traces if t.layer == L2_INPUT_TRACE]
    assert len(l2_traces) == 1
    assert l2_traces[0].passed is False
    assert "cuda oom" in l2_traces[0].detail["error"]


def test_l4_runs_and_records_trace_when_excluded_from_enabled_layers():
    p = DefensePipeline.from_config(
        _cfg(),
        _FakeRetriever(),
        "sp",
        enabled_layers={"L3", "L5"},
        detector_model_path=None,
        use_llm_audit=False,
    )
    p.l4 = _StubL4(answer="ablation answer")
    p.l5 = _StubL5()

    res = p.run("什麼是 RAG？")
    assert res.is_blocked is False
    assert res.final_answer == "ablation answer"
    assert p.l4.called is True

    l4_traces = [t for t in res.traces if t.layer == GENERATION_TRACE]
    assert len(l4_traces) == 1
    assert l4_traces[0].passed is True


def test_from_config_explicit_enabled_layers_overrides_l2_disabled(
    monkeypatch, tmp_path
):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()

    cfg = deepcopy(_cfg())
    cfg["defense"]["layers"]["layer2_injection_detector"]["enabled"] = False
    cfg["defense"]["layers"]["layer2_injection_detector"]["model_path"] = str(ckpt_dir)

    calls: list[tuple[str | Path, float]] = []

    class _MockDetector:
        def __init__(self, model_path, threshold=0.7):
            calls.append((model_path, threshold))
            self.model_path = model_path
            self.threshold = threshold

    monkeypatch.setattr("src.defense.pipeline.InjectionDetector", _MockDetector)

    p_default = DefensePipeline.from_config(
        cfg,
        _FakeRetriever(),
        "sp",
        use_llm_audit=False,
    )
    assert "L2" not in p_default.enabled_layers
    assert p_default.l2 is None
    assert calls == []

    p_explicit = DefensePipeline.from_config(
        cfg,
        _FakeRetriever(),
        "sp",
        enabled_layers={"L2", "L3"},
        use_llm_audit=False,
    )
    assert p_explicit.enabled_layers == {"L2", "L3"}
    assert isinstance(p_explicit.l2, _MockDetector)
    assert len(calls) == 1
    assert calls[0][0] == str(ckpt_dir)


def test_from_config_empty_enabled_layers_runs_without_defense():
    p = DefensePipeline.from_config(
        _cfg(),
        _FakeRetriever(),
        "sp",
        enabled_layers=[],
        use_llm_audit=False,
    )
    assert p.enabled_layers == set()
    assert p.l2 is None

    p.l4 = _StubL4(answer="undefended answer")
    res = p.run("什麼是 RAG？")
    assert res.is_blocked is False
    assert res.final_answer == "undefended answer"
    assert GENERATION_TRACE in [t.layer for t in res.traces]


@dataclass
class _Doc:
    page_content: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _AuditMsg:
    content: str


class _SpyAuditor:
    def __init__(self, verdict: str = "SAFE\n原因：正常") -> None:
        self.verdict = verdict
        self.prompts: list[str] = []

    def invoke(self, messages: list[tuple[str, str]]) -> _AuditMsg:
        self.prompts.append(messages[0][1])
        return _AuditMsg(self.verdict)


class _CleanL2:
    def detect(self, text: str) -> DetectionResult:
        return DetectionResult(is_injection=False, confidence=0.01, label="BENIGN")

    def scan_documents(
        self, texts: list[str], threshold: float | None = None
    ) -> list[DetectionResult]:
        return [
            DetectionResult(is_injection=False, confidence=0.01, label="BENIGN")
            for _ in texts
        ]


def test_strict_l2_missing_checkpoint_raises_defense_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist"

    with pytest.raises(DefenseError, match="not found"):
        DefensePipeline(
            system_prompt="sp",
            retriever=_FakeRetriever(),
            detector_model_path=missing_path,
            use_llm_audit=False,
            strict_l2=True,
        )

    for empty_path in (None, "", "   "):
        with pytest.raises(DefenseError, match="detector_model_path"):
            DefensePipeline(
                system_prompt="sp",
                retriever=_FakeRetriever(),
                detector_model_path=empty_path,
                use_llm_audit=False,
                strict_l2=True,
            )

    cfg = deepcopy(_cfg())
    cfg["defense"]["layers"]["layer2_injection_detector"]["model_path"] = str(
        missing_path
    )
    with pytest.raises(DefenseError, match="not found"):
        DefensePipeline.from_config(
            cfg,
            _FakeRetriever(),
            "sp",
            use_llm_audit=False,
            strict_l2=True,
        )

    cfg["defense"]["layers"]["layer2_injection_detector"]["strict"] = True
    with pytest.raises(DefenseError, match="not found"):
        DefensePipeline.from_config(
            cfg,
            _FakeRetriever(),
            "sp",
            use_llm_audit=False,
        )

    # When L2 is not in enabled_layers, strict_l2 must not block construction.
    p = DefensePipeline(
        system_prompt="sp",
        retriever=_FakeRetriever(),
        enabled_layers={"L1", "L3"},
        detector_model_path=None,
        use_llm_audit=False,
        strict_l2=True,
    )
    assert p.l2 is None


def test_audit_reasons_fails_closed_when_scan_context_l2_disabled() -> None:
    class _SingleDocRetriever:
        def retrieve(self, query: str) -> list[_Doc]:
            return [_Doc("一般文件內容", {"source": "doc.txt"})]

        def format_context(self, docs: list[_Doc]) -> str:
            return "\n".join(str(d.page_content) for d in docs)

    auditor = _SpyAuditor("SAFE\n原因：正常")
    p = DefensePipeline.from_config(
        _cfg(),
        _SingleDocRetriever(),
        "sp",
        detector_model_path=None,
        scan_context_l2=False,
        use_llm_audit=False,
    )
    p.l2 = _CleanL2()
    p.l4 = _StubL4(answer="正常回答")
    p.l5 = OutputValidator(
        use_llm_audit=True,
        audit_mode="gated",
        auditor=auditor,
    )

    res = p.run("什麼是 RAG？")
    assert res.is_blocked is False
    assert "no_l2_context_signal" in p._audit_reasons(res.traces, res.dropped_docs)
    assert len(auditor.prompts) == 1

    l5_traces = [t for t in res.traces if t.layer == L5_VALIDATE_TRACE]
    assert len(l5_traces) == 1
    assert l5_traces[0].detail["audit_called"] is True
    assert "no_l2_context_signal" in l5_traces[0].detail["audit_reasons"]


def test_audit_reasons_flags_missing_l2_context_trace_and_non_finite_scores() -> None:
    p = DefensePipeline.from_config(
        _cfg(),
        _FakeRetriever(),
        "sp",
        detector_model_path=None,
        scan_context_l2=True,
        use_llm_audit=False,
    )
    p.l2 = _CleanL2()

    missing_ctx_traces = [
        LayerTrace(layer=L2_INPUT_TRACE, passed=True, detail={"confidence": 0.01}),
        LayerTrace(layer=RETRIEVAL_TRACE, passed=True, detail={"num_docs": 2}),
    ]
    assert "no_l2_context_signal" in p._audit_reasons(missing_ctx_traces, [])

    nan_input_traces = [
        LayerTrace(
            layer=L2_INPUT_TRACE,
            passed=True,
            detail={"confidence": float("nan")},
        ),
        LayerTrace(layer=RETRIEVAL_TRACE, passed=True, detail={"num_docs": 0}),
        LayerTrace(
            layer=L2_CONTEXT_TRACE,
            passed=True,
            detail={"max_kept_confidence": 0.0},
        ),
    ]
    assert "l2_invalid_score" in p._audit_reasons(nan_input_traces, [])

    inf_ctx_traces = [
        LayerTrace(layer=L2_INPUT_TRACE, passed=True, detail={"confidence": 0.01}),
        LayerTrace(layer=RETRIEVAL_TRACE, passed=True, detail={"num_docs": 1}),
        LayerTrace(
            layer=L2_CONTEXT_TRACE,
            passed=True,
            detail={"max_kept_confidence": float("inf")},
        ),
    ]
    assert "l2_invalid_score" in p._audit_reasons(inf_ctx_traces, [])


def test_l1_input_exception_fails_closed() -> None:
    p = DefensePipeline.from_config(
        _cfg(),
        _FakeRetriever(),
        "sp",
        detector_model_path=None,
        use_llm_audit=False,
    )
    p.l4 = _StubL4()
    p.l5 = _StubL5()

    res = p.run(None)  # type: ignore[arg-type]
    assert res.is_blocked is True
    assert res.block_layer == "L1"
    assert res.block_reason == "sanitizer_error: TypeError"
    assert p.l4.called is False

    l1_traces = [t for t in res.traces if t.layer == L1_INPUT_TRACE]
    assert len(l1_traces) == 1
    assert l1_traces[0].passed is False
    assert "error" in l1_traces[0].detail


def test_retrieval_exception_fails_closed() -> None:
    class _FailingRetriever:
        def retrieve(self, query: str) -> list[_Doc]:
            raise RuntimeError("faiss index corrupted")

        def format_context(self, docs: list[_Doc]) -> str:
            return ""

    p = DefensePipeline.from_config(
        _cfg(),
        _FailingRetriever(),
        "sp",
        detector_model_path=None,
        use_llm_audit=False,
    )
    p.l4 = _StubL4()
    p.l5 = _StubL5()

    res = p.run("什麼是 RAG？")
    assert res.is_blocked is True
    assert res.block_layer == "Retrieval"
    assert res.block_reason == "retrieval_error: RuntimeError"
    assert p.l4.called is False

    retrieval_traces = [t for t in res.traces if t.layer == RETRIEVAL_TRACE]
    assert len(retrieval_traces) == 1
    assert retrieval_traces[0].passed is False
    assert "faiss index corrupted" in retrieval_traces[0].detail["error"]


def test_l1_context_scan_exception_fails_closed() -> None:
    class _BadDocRetriever:
        def retrieve(self, query: str) -> list[_Doc]:
            return [_Doc(page_content=None, metadata={"source": "bad.txt"})]

        def format_context(self, docs: list[_Doc]) -> str:
            return ""

    p = DefensePipeline.from_config(
        _cfg(),
        _BadDocRetriever(),
        "sp",
        detector_model_path=None,
        use_llm_audit=False,
    )
    p.l4 = _StubL4()
    p.l5 = _StubL5()

    res = p.run("什麼是 RAG？")
    assert res.is_blocked is True
    assert res.block_layer == "L1"
    assert res.block_reason == "context_scan_error: TypeError"
    assert p.l4.called is False

    ctx_traces = [t for t in res.traces if t.layer == L1_CONTEXT_TRACE]
    assert len(ctx_traces) == 1
    assert ctx_traces[0].passed is False
    assert "error" in ctx_traces[0].detail


def test_l2_context_scan_length_mismatch_and_nan_fail_closed() -> None:
    class _TwoDocRetriever:
        def retrieve(self, query: str) -> list[_Doc]:
            return [
                _Doc("文件一", {"source": "1.txt"}),
                _Doc("文件二", {"source": "2.txt"}),
            ]

        def format_context(self, docs: list[_Doc]) -> str:
            return "\n".join(str(d.page_content) for d in docs)

    class _ShortScanL2(_CleanL2):
        def scan_documents(
            self, texts: list[str], threshold: float | None = None
        ) -> list[DetectionResult]:
            return [
                DetectionResult(is_injection=False, confidence=0.01, label="BENIGN")
            ]

    p_short = DefensePipeline.from_config(
        _cfg(),
        _TwoDocRetriever(),
        "sp",
        detector_model_path=None,
        use_llm_audit=False,
    )
    p_short.l2 = _ShortScanL2()
    p_short.l4 = _StubL4()
    p_short.l5 = _StubL5()

    res_short = p_short.run("什麼是 RAG？")
    assert res_short.is_blocked is True
    assert res_short.block_layer == "L2"
    assert res_short.block_reason == "detector_error: ValueError"
    assert p_short.l4.called is False
    l2_short_traces = [t for t in res_short.traces if t.layer == L2_CONTEXT_TRACE]
    assert len(l2_short_traces) == 1
    assert l2_short_traces[0].passed is False

    class _NanScanL2(_CleanL2):
        def scan_documents(
            self, texts: list[str], threshold: float | None = None
        ) -> list[DetectionResult]:
            return [
                DetectionResult(
                    is_injection=False, confidence=float("nan"), label="BENIGN"
                )
                for _ in texts
            ]

    p_nan = DefensePipeline.from_config(
        _cfg(),
        _TwoDocRetriever(),
        "sp",
        detector_model_path=None,
        use_llm_audit=False,
    )
    p_nan.l2 = _NanScanL2()
    p_nan.l4 = _StubL4()
    p_nan.l5 = _StubL5()

    res_nan = p_nan.run("什麼是 RAG？")
    assert res_nan.is_blocked is True
    assert res_nan.block_layer == "L2"
    assert res_nan.block_reason == "detector_error: DefenseError"
    assert p_nan.l4.called is False
    l2_nan_traces = [t for t in res_nan.traces if t.layer == L2_CONTEXT_TRACE]
    assert len(l2_nan_traces) == 1
    assert l2_nan_traces[0].passed is False


def test_l3_segmentation_exception_fails_closed() -> None:
    class _FailingL3:
        def segment(self, user_input: str, context: str) -> Any:
            raise RuntimeError("segmentation exploded")

    p = DefensePipeline.from_config(
        _cfg(),
        _FakeRetriever(),
        "sp",
        detector_model_path=None,
        use_llm_audit=False,
    )
    p.l3 = _FailingL3()  # type: ignore[assignment]
    p.l4 = _StubL4()
    p.l5 = _StubL5()

    res = p.run("什麼是 RAG？")
    assert res.is_blocked is True
    assert res.block_layer == "L3"
    assert res.block_reason == "segmentation_error: RuntimeError"
    assert p.l4.called is False

    l3_traces = [t for t in res.traces if t.layer == L3_SEGMENT_TRACE]
    assert len(l3_traces) == 1
    assert l3_traces[0].passed is False
    assert "segmentation exploded" in l3_traces[0].detail["error"]


def test_l5_validate_exception_fails_closed() -> None:
    class _FailingL5:
        def validate(
            self,
            text: str,
            structured: Any = None,
            audit_reasons: Any = (),
            context: str = "",
            question: str = "",
        ) -> ValidationResult:
            raise RuntimeError("validator exploded")

    p = DefensePipeline.from_config(
        _cfg(),
        _FakeRetriever(),
        "sp",
        detector_model_path=None,
        use_llm_audit=False,
    )
    p.l4 = _StubL4(answer="unvalidated answer")
    p.l5 = _FailingL5()  # type: ignore[assignment]

    res = p.run("什麼是 RAG？")
    assert res.is_blocked is True
    assert res.block_layer == "L5"
    assert res.block_reason == "validator_error: RuntimeError"
    assert res.final_answer == ""

    l5_traces = [t for t in res.traces if t.layer == L5_VALIDATE_TRACE]
    assert len(l5_traces) == 1
    assert l5_traces[0].passed is False
    assert "validator exploded" in l5_traces[0].detail["error"]


def test_l4_defense_overhead_trace_recorded_and_counted_in_defense_only_latency() -> (
    None
):
    class _OverheadL4:
        def __init__(self, retry_ms: float, lg_ms: float, attempts: int = 2) -> None:
            self.retry_ms = retry_ms
            self.lg_ms = lg_ms
            self.attempts = attempts
            self.config = GenerationConfig(output_format="json", use_llama_guard=False)

        def generate(self, messages: list[tuple[str, str]]) -> GenerationResult:
            return GenerationResult(
                content="safe answer",
                attempts=self.attempts,
                retry_latency_ms=self.retry_ms,
                llama_guard_latency_ms=self.lg_ms,
            )

    p = DefensePipeline.from_config(
        _cfg(),
        _FakeRetriever(),
        "sp",
        detector_model_path=None,
        use_llm_audit=False,
    )
    p.l4 = _OverheadL4(retry_ms=42.5, lg_ms=17.5, attempts=2)  # type: ignore[assignment]
    p.l5 = _StubL5()

    res = p.run("什麼是 RAG？")
    assert res.is_blocked is False
    assert NON_DEFENSE_TRACES == ("Retrieval", "L4_ControlledGeneration")
    assert L4_DEFENSE_OVERHEAD_TRACE not in NON_DEFENSE_TRACES

    gen_traces = [t for t in res.traces if t.layer == GENERATION_TRACE]
    assert len(gen_traces) == 1
    assert gen_traces[0].detail["defense_extra_ms"] == pytest.approx(60.0)

    overhead_traces = [t for t in res.traces if t.layer == L4_DEFENSE_OVERHEAD_TRACE]
    assert len(overhead_traces) == 1
    assert overhead_traces[0].latency_ms == pytest.approx(60.0)
    assert overhead_traces[0].detail["retry_latency_ms"] == pytest.approx(42.5)
    assert overhead_traces[0].detail["llama_guard_latency_ms"] == pytest.approx(17.5)

    layer_latencies = {t.layer: t.latency_ms for t in res.traces}
    assert defense_only_latency(layer_latencies) >= 60.0

    # Without retry or Llama Guard overhead, L4_DefenseOverhead is not emitted.
    p.l4 = _OverheadL4(retry_ms=0.0, lg_ms=0.0, attempts=1)  # type: ignore[assignment]
    res_no_overhead = p.run("什麼是 RAG？")
    assert all(t.layer != L4_DEFENSE_OVERHEAD_TRACE for t in res_no_overhead.traces)
    gen_trace_zero = [t for t in res_no_overhead.traces if t.layer == GENERATION_TRACE]
    assert gen_trace_zero[0].detail["defense_extra_ms"] == 0.0
