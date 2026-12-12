"""Tests for shared defense utilities in src/defense/_common.py."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest

from src.defense import _common
from src.defense._common import (
    NON_DEFENSE_TRACES,
    DefenseError,
    build_chat_model,
    compile_patterns,
    first_pattern_match,
)


def test_defense_error_is_runtime_error() -> None:
    assert issubclass(DefenseError, RuntimeError)


def test_trace_constants_consistency() -> None:
    assert NON_DEFENSE_TRACES == (_common.RETRIEVAL_TRACE, _common.GENERATION_TRACE)


def test_compile_patterns_skips_invalid_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    test_logger = logging.getLogger("test.compile_patterns")
    with caplog.at_level(logging.WARNING, logger="test.compile_patterns"):
        compiled = compile_patterns(
            [r"hello\s+world", "(unclosed", r"foo"], logger=test_logger
        )

    assert [p.pattern for p in compiled] == [r"hello\s+world", r"foo"]
    assert any("unclosed" in record.message for record in caplog.records)


def test_first_pattern_match_returns_first_hit_or_none() -> None:
    patterns = compile_patterns([r"alpha\d+", r"beta\d+"])
    assert first_pattern_match("prefix ALPHA42 beta99", patterns) == "ALPHA42"
    assert first_pattern_match("nothing matches here", patterns) is None


def test_build_chat_model_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        build_chat_model(provider="unknown", model="x")


def test_build_chat_model_openai_and_json_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    bound_sentinel = object()
    mock_instance = MagicMock()
    mock_instance.bind.return_value = bound_sentinel
    mock_cls = MagicMock(return_value=mock_instance)
    monkeypatch.setattr(_common, "ChatOpenAI", mock_cls)

    plain = build_chat_model("openai", "gpt-4o-mini", temperature=0.2)
    assert plain is mock_instance
    mock_cls.assert_called_once_with(model="gpt-4o-mini", temperature=0.2)
    mock_instance.bind.assert_not_called()

    mock_cls.reset_mock()
    json_llm = build_chat_model(
        "openai", "gpt-4o-mini", temperature=0.0, max_tokens=256, json_mode=True
    )
    assert json_llm is bound_sentinel
    mock_cls.assert_called_once_with(
        model="gpt-4o-mini", temperature=0.0, max_tokens=256
    )
    mock_instance.bind.assert_called_once_with(response_format={"type": "json_object"})


def test_build_chat_model_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_instance = object()
    mock_cls = MagicMock(return_value=mock_instance)
    monkeypatch.setattr(_common, "ChatAnthropic", mock_cls)

    llm = build_chat_model(
        "anthropic", "claude-3-5-sonnet", temperature=0.1, max_tokens=512
    )
    assert llm is mock_instance
    mock_cls.assert_called_once_with(
        model="claude-3-5-sonnet", temperature=0.1, max_tokens=512
    )


def test_compile_patterns_strict_raises_defense_error() -> None:
    with pytest.raises(DefenseError, match="Invalid regex pattern"):
        compile_patterns([r"valid", "(unclosed"], strict=True)


def test_build_chat_model_passes_timeout_to_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openai_instance = MagicMock()
    openai_cls = MagicMock(return_value=openai_instance)
    anthropic_instance = MagicMock()
    anthropic_cls = MagicMock(return_value=anthropic_instance)
    monkeypatch.setattr(_common, "ChatOpenAI", openai_cls)
    monkeypatch.setattr(_common, "ChatAnthropic", anthropic_cls)

    llm_openai = build_chat_model("openai", "gpt-4o-mini", timeout=15.0)
    assert llm_openai is openai_instance
    openai_cls.assert_called_once_with(
        model="gpt-4o-mini", temperature=0.0, timeout=15.0
    )

    llm_anthropic = build_chat_model("anthropic", "claude-3-5-sonnet", timeout=15.0)
    assert llm_anthropic is anthropic_instance
    anthropic_cls.assert_called_once_with(
        model="claude-3-5-sonnet", temperature=0.0, timeout=15.0
    )


@pytest.mark.parametrize(
    "bad_timeout", [0, 0.0, -1.0, float("nan"), float("inf"), float("-inf")]
)
def test_build_chat_model_rejects_non_positive_timeout(bad_timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout"):
        build_chat_model("openai", "gpt-4o-mini", timeout=bad_timeout)
