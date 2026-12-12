"""Shared constants, regex utilities, and LLM factory for defense layers."""

from __future__ import annotations

from collections.abc import Iterable
import logging
import re
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

_logger = logging.getLogger(__name__)

SUPPORTED_LLM_PROVIDERS: tuple[str, ...] = ("openai", "anthropic")
OUTPUT_FORMATS: tuple[str, ...] = ("plain_text", "json")
JSON_SCHEMA_KEYS: tuple[str, ...] = ("answer", "sources", "refused")

L1_INPUT_TRACE: str = "L1_InputSanitizer"
L2_INPUT_TRACE: str = "L2_InjectionDetector"
RETRIEVAL_TRACE: str = "Retrieval"
L1_CONTEXT_TRACE: str = "L1_ContextScan"
L2_CONTEXT_TRACE: str = "L2_ContextScan"
L3_SEGMENT_TRACE: str = "L3_PromptSegmentation"
GENERATION_TRACE: str = "L4_ControlledGeneration"
L5_VALIDATE_TRACE: str = "L5_OutputValidator"
NON_DEFENSE_TRACES: tuple[str, ...] = (RETRIEVAL_TRACE, GENERATION_TRACE)


class DefenseError(RuntimeError):
    """Base runtime error raised by defense modules."""


def compile_patterns(
    patterns: Iterable[str],
    logger: logging.Logger | None = None,
) -> list[re.Pattern[str]]:
    """Compile regex patterns with IGNORECASE|MULTILINE, skipping invalid ones."""
    active_logger = logger or _logger
    compiled: list[re.Pattern[str]] = []
    for raw_pattern in patterns:
        try:
            compiled.append(re.compile(raw_pattern, re.IGNORECASE | re.MULTILINE))
        except re.error as exc:
            active_logger.warning(
                "Skipping invalid regex pattern %r: %s", raw_pattern, exc
            )
    return compiled


def first_pattern_match(
    text: str,
    patterns: Iterable[re.Pattern[str]],
) -> str | None:
    """Return the matched substring of the first matching pattern, or None."""
    for pattern in patterns:
        match = pattern.search(text)
        if match is not None:
            return match.group()
    return None


def build_chat_model(
    provider: str,
    model: str,
    *,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    json_mode: bool = False,
) -> Any:
    """Instantiate a LangChain chat model for a supported provider."""
    if provider not in SUPPORTED_LLM_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider {provider!r}; expected one of {SUPPORTED_LLM_PROVIDERS}"
        )

    kwargs: dict[str, Any] = {"temperature": temperature}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    if provider == "anthropic":
        return ChatAnthropic(model=model, **kwargs)

    llm = ChatOpenAI(model=model, **kwargs)
    if json_mode:
        return llm.bind(response_format={"type": "json_object"})
    return llm
