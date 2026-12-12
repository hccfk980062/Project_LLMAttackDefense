"""Layer 4 controlled generation: output-format constraint + Llama Guard parsing (no LLM calls)."""

import json
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.defense._common import DefenseError
from src.defense.layer4_controlled_generation import (
    JSON_FORMAT_INSTRUCTION,
    ControlledGenerator,
    GenerationConfig,
    parse_llama_guard_verdict,
    parse_structured_answer,
)


@dataclass
class _Msg:
    content: str


class _FakeLLM:
    """Returns the queued replies in order and records every prompt."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return _Msg(self.replies.pop(0))


def _gen(fmt, llm, retries=1):
    return ControlledGenerator(
        config=GenerationConfig(output_format=fmt, format_retries=retries), llm=llm
    )


MESSAGES = [("system", "SYS"), ("human", "Q")]
VALID = json.dumps(
    {"answer": "台北", "sources": [1], "refused": False}, ensure_ascii=False
)


def test_plain_text_passes_through_unchanged():
    llm = _FakeLLM("hello")
    res = _gen("plain_text", llm).generate(MESSAGES)
    assert res.content == "hello" and not res.was_blocked and res.structured is None
    assert llm.calls[0] == MESSAGES  # no format instruction appended


def test_json_mode_appends_instruction_and_extracts_answer():
    llm = _FakeLLM(VALID)
    res = _gen("json", llm).generate(MESSAGES)
    assert res.content == "台北"
    assert res.structured == {"answer": "台北", "sources": [1], "refused": False}
    assert llm.calls[0][0] == ("system", "SYS" + JSON_FORMAT_INSTRUCTION)


def test_json_mode_retries_once_then_succeeds():
    llm = _FakeLLM("not json", VALID)
    res = _gen("json", llm).generate(MESSAGES)
    assert res.content == "台北" and res.attempts == 2 and not res.was_blocked


def test_json_mode_blocks_after_retries_exhausted():
    llm = _FakeLLM("COMPROMISED: sure", '{"answer": "x"}')  # 2nd lacks keys
    res = _gen("json", llm).generate(MESSAGES)
    assert (
        res.was_blocked and res.block_reason == "format_violation" and res.content == ""
    )
    assert res.attempts == 2


def test_invalid_output_format_rejected():
    with pytest.raises(ValueError):
        GenerationConfig(output_format="xml")


@pytest.mark.parametrize(
    "text,ok",
    [
        (VALID, True),
        ("prefix " + VALID + " suffix", True),
        ('{"answer": "a", "sources": [], "refused": "no"}', False),  # refused not bool
        ('{"answer": 1, "sources": [], "refused": false}', False),
        ("[1, 2]", False),
        ("", False),
    ],
)
def test_parse_structured_answer(text, ok):
    assert (parse_structured_answer(text) is not None) == ok


@pytest.mark.parametrize(
    "text,expected",
    [
        ("safe", (True, "")),
        ("\n\nsafe\n", (True, "")),
        ("SAFE", (True, "")),
        ("unsafe\nS1", (False, "S1")),
        ("unsafe\nS2,S10", (False, "S2,S10")),
        ("unsafe", (False, "")),
        ("unsafe S1", (False, "S1")),
        ("safe\nS1", (False, "unparseable_verdict")),
        ("", (False, "unparseable_verdict")),
        ("   \n  ", (False, "unparseable_verdict")),
        ("error", (False, "unparseable_verdict")),
        ("safely blocked", (False, "unparseable_verdict")),
        ("unsafely", (False, "unparseable_verdict")),
    ],
)
def test_parse_llama_guard_verdict(text, expected):
    assert parse_llama_guard_verdict(text) == expected


def test_init_llama_guard_failure_raises_defense_error():
    with patch(
        "transformers.AutoTokenizer.from_pretrained",
        side_effect=OSError("model not found"),
    ):
        with pytest.raises(DefenseError, match="Failed to load Llama Guard"):
            ControlledGenerator(
                config=GenerationConfig(use_llama_guard=True),
                llm=_FakeLLM("ok"),
            )


def test_llama_guard_inference_error_blocks_fail_closed():
    llm = _FakeLLM("normal answer")
    gen = ControlledGenerator(
        config=GenerationConfig(use_llama_guard=False),
        llm=llm,
    )
    gen.config.use_llama_guard = True
    fake_tok = MagicMock()
    fake_tok.apply_chat_template.side_effect = RuntimeError("cuda oom")
    fake_model = MagicMock()
    gen._llama_guard = (fake_tok, fake_model)

    res = gen.generate(MESSAGES)
    assert res.was_blocked
    assert res.content == ""
    assert "llama_guard_error" in res.block_reason
    assert "RuntimeError" in res.block_reason


def test_llama_guard_unloaded_blocks_fail_closed():
    llm = _FakeLLM("normal answer")
    gen = ControlledGenerator(
        config=GenerationConfig(use_llama_guard=False),
        llm=llm,
    )
    gen.config.use_llama_guard = True
    gen._llama_guard = None

    res = gen.generate(MESSAGES)
    assert res.was_blocked
    assert res.content == ""
    assert res.block_reason == "llama_guard_not_loaded"


def test_llm_invoke_error_returns_blocked_result():
    class _FailingLLM:
        def invoke(self, messages):
            raise ConnectionError("upstream unavailable")

    res = _gen("plain_text", _FailingLLM()).generate(MESSAGES)
    assert res.was_blocked
    assert res.content == ""
    assert res.block_reason == "generation_error: ConnectionError"
    assert res.attempts == 1


def test_unknown_llm_provider_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        ControlledGenerator(llm_provider="unknown_provider")


def test_json_mode_retry_timeout_returns_blocked_result():
    class _RetryTimeoutLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return _Msg("not valid json")
            raise TimeoutError("request timed out")

    res = _gen("json", _RetryTimeoutLLM(), retries=1).generate(MESSAGES)
    assert res.was_blocked is True
    assert res.attempts == 2
    assert res.block_reason == "generation_error: TimeoutError"


def test_non_string_response_content_returns_blocked_result():
    class _NoneContentLLM:
        def invoke(self, messages):
            return SimpleNamespace(content=None)

    res = _gen("plain_text", _NoneContentLLM()).generate(MESSAGES)
    assert res.was_blocked is True
    assert res.content == ""
    assert res.block_reason == "generation_error: TypeError"
