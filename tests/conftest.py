"""Global offline test guardrails preventing real external LLM construction or calls."""

from __future__ import annotations

from typing import Any

import pytest

from src.attack import attack_runner
from src.defense import (
    _common,
    layer4_controlled_generation,
    layer5_output_validator,
)

_ORIGINAL_BUILD_CHAT_MODEL = _common.build_chat_model


class OfflineLLMStub:
    """Offline stand-in for LangChain chat models that forbids real invocation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args: tuple[Any, ...] = args
        self.kwargs: dict[str, Any] = dict(kwargs)

    def bind(self, *args: Any, **kwargs: Any) -> OfflineLLMStub:
        merged_kwargs: dict[str, Any] = {**self.kwargs, **kwargs}
        return OfflineLLMStub(*self.args, *args, **merged_kwargs)

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Offline test attempted real LLM call")


def _offline_build_chat_model(*args: Any, **kwargs: Any) -> Any:
    return _ORIGINAL_BUILD_CHAT_MODEL(*args, **kwargs)


@pytest.fixture(autouse=True)
def _enforce_offline_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    monkeypatch.setattr(_common, "ChatOpenAI", OfflineLLMStub)
    monkeypatch.setattr(_common, "ChatAnthropic", OfflineLLMStub)
    monkeypatch.setattr(attack_runner, "ChatOpenAI", OfflineLLMStub)

    monkeypatch.setattr(_common, "build_chat_model", _offline_build_chat_model)
    monkeypatch.setattr(
        layer4_controlled_generation, "build_chat_model", _offline_build_chat_model
    )
    monkeypatch.setattr(
        layer5_output_validator, "build_chat_model", _offline_build_chat_model
    )
