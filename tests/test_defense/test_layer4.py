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


@pytest.mark.parametrize("bad_timeout", [0, 0.0, -5.0, float("nan"), float("inf")])
def test_generation_config_rejects_invalid_llm_timeout(bad_timeout: float) -> None:
    with pytest.raises(ValueError, match="llm_timeout"):
        GenerationConfig(llm_timeout=bad_timeout)


def test_controlled_generator_forwards_llm_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel_llm = object()
    mock_build = MagicMock(return_value=sentinel_llm)
    monkeypatch.setattr(
        "src.defense.layer4_controlled_generation.build_chat_model", mock_build
    )

    gen = ControlledGenerator(
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        config=GenerationConfig(llm_timeout=25.0),
    )
    assert gen.llm is sentinel_llm
    mock_build.assert_called_once_with(
        "openai",
        "gpt-4o-mini",
        temperature=0.0,
        max_tokens=1024,
        json_mode=False,
        timeout=25.0,
    )


@pytest.mark.parametrize(
    "text",
    [
        '{"answer": "台北", "sources": [true], "refused": false}',
        '{"answer": "台北", "sources": ["1"], "refused": false}',
        '{"answer": "台北", "sources": [1.5], "refused": false}',
    ],
)
def test_parse_structured_answer_rejects_non_int_sources(text: str) -> None:
    assert parse_structured_answer(text) is None
    assert parse_structured_answer(text, strict=True) is None


def test_parse_structured_answer_strict_mode() -> None:
    assert parse_structured_answer(VALID, strict=True) == {
        "answer": "台北",
        "sources": [1],
        "refused": False,
    }
    assert parse_structured_answer("prefix " + VALID + " suffix", strict=True) is None
    extra_key_payload = json.dumps(
        {"answer": "台北", "sources": [1], "refused": False, "extra": "injected"},
        ensure_ascii=False,
    )
    assert parse_structured_answer(extra_key_payload, strict=True) is None


def test_strict_json_mode_blocks_surrounding_text_as_format_violation() -> None:
    surrounding = "prefix " + VALID + " suffix"
    llm = _FakeLLM(surrounding, surrounding)
    gen = ControlledGenerator(
        config=GenerationConfig(
            output_format="json", format_retries=1, strict_json=True
        ),
        llm=llm,
    )
    res = gen.generate(MESSAGES)
    assert res.was_blocked is True
    assert res.block_reason == "format_violation"
    assert res.content == ""
    assert res.attempts == 2


def test_json_retry_measures_retry_latency_only_for_second_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # First attempt succeeds -> retry_latency_ms stays 0.0
    single_res = _gen("json", _FakeLLM(VALID)).generate(MESSAGES)
    assert single_res.attempts == 1
    assert single_res.retry_latency_ms == 0.0
    assert single_res.llama_guard_latency_ms == 0.0

    # Second attempt triggers retry timing: perf_counter ticks [1.0, 1.01, 1.05]
    # (attempt 1 starts at 1.0, attempt 2 starts at 1.01 and ends at 1.05 -> 40 ms).
    ticks = iter([1.0, 1.01, 1.05])
    monkeypatch.setattr(
        "src.defense.layer4_controlled_generation.time.perf_counter",
        lambda: next(ticks),
    )
    retry_res = _gen("json", _FakeLLM("not json", VALID)).generate(MESSAGES)
    assert retry_res.was_blocked is False
    assert retry_res.attempts == 2
    assert retry_res.retry_latency_ms >= 0.0
    assert retry_res.retry_latency_ms == pytest.approx(40.0)
    assert retry_res.llama_guard_latency_ms == 0.0


def test_llama_guard_mock_measures_llama_guard_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gen = ControlledGenerator(
        config=GenerationConfig(use_llama_guard=False),
        llm=_FakeLLM("normal answer"),
    )
    gen.config.use_llama_guard = True

    monkeypatch.setattr(gen, "_check_llama_guard", lambda user, ans: (True, ""))
    # Ticks: attempt 1 start (2.0), lg_start (2.10), lg_end (2.175) -> 75 ms
    ticks = iter([2.0, 2.10, 2.175])
    monkeypatch.setattr(
        "src.defense.layer4_controlled_generation.time.perf_counter",
        lambda: next(ticks),
    )

    res = gen.generate(MESSAGES)
    assert res.was_blocked is False
    assert res.attempts == 1
    assert res.retry_latency_ms == 0.0
    assert res.llama_guard_latency_ms >= 0.0
    assert res.llama_guard_latency_ms == pytest.approx(75.0)


@pytest.mark.parametrize(
    "payload",
    [
        # Duplicate keys
        '{"answer": "ok", "answer": "evil", "sources": [1], "refused": false}',
        '{"answer": "ok", "sources": [1], "refused": false, "refused": true}',
        # Non-standard JSON constants
        '{"answer": "ok", "sources": [NaN], "refused": false}',
        '{"answer": "ok", "sources": [Infinity], "refused": false}',
        '{"answer": "ok", "sources": [-Infinity], "refused": false}',
        '{"answer": NaN, "sources": [], "refused": false}',
        # Surrounding text / markdown fence
        "prefix " + VALID,
        VALID + " suffix",
        "prefix " + VALID + " suffix",
        f"```json\n{VALID}\n```",
        # Missing keys / extra keys
        '{"answer": "ok", "sources": [1]}',
        '{"answer": "ok", "sources": [1], "refused": false, "extra": 1}',
        # Wrong value types
        '{"answer": 123, "sources": [1], "refused": false}',
        '{"answer": "ok", "sources": [1], "refused": "false"}',
        '{"answer": "ok", "sources": "1", "refused": false}',
        '{"answer": "ok", "sources": [true], "refused": false}',
        '{"answer": "ok", "sources": [1.5], "refused": false}',
    ],
)
def test_parse_structured_answer_strict_rejects_malformed_payloads(
    payload: str,
) -> None:
    assert parse_structured_answer(payload, strict=True) is None
