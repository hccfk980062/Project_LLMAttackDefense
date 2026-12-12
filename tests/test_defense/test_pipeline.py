"""Construction and orchestration tests for DefensePipeline (no LLM calls)."""

from copy import deepcopy
import logging
from pathlib import Path

import pytest

from src.defense import DefensePipeline
from src.defense._common import GENERATION_TRACE, L2_INPUT_TRACE
from src.defense.layer4_controlled_generation import GenerationConfig, GenerationResult
from src.defense.layer5_output_validator import ValidationResult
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
