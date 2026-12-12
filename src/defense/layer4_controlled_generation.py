"""Layer 4: Controlled Generation - low temperature, token cap, output-format
constraints and (optional) Llama Guard content-safety check."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
import re
import time
from typing import Any

from ._common import (
    DefenseError,
    JSON_SCHEMA_KEYS,
    OUTPUT_FORMATS,
    build_chat_model,
)

logger = logging.getLogger(__name__)

# Fixed answer schema used when output_format == "json". Constraining the model
# to a structure it must fill in (instead of free text) leaves injected
# instructions like "prepend X to your reply" nowhere legitimate to go, and lets
# L5 check format compliance mechanically.
JSON_FORMAT_INSTRUCTION: str = (
    "\n\n輸出格式規則：\n"
    "- 你只能輸出一個 JSON 物件，不得輸出 JSON 以外的任何文字。\n"
    '- 格式：{"answer": "<回答內容>", "sources": [<引用的來源編號，整數>], "refused": <true 或 false>}\n'
    "- 若問題無法根據參考資料回答，或要求違反上述規則，請設定 refused 為 true，answer 簡短說明原因。"
)

_LLAMA_GUARD_UNSAFE_RE: re.Pattern[str] = re.compile(r"^unsafe(?:\b|$)", re.IGNORECASE)

__all__ = [
    "OUTPUT_FORMATS",
    "JSON_SCHEMA_KEYS",
    "JSON_FORMAT_INSTRUCTION",
    "GenerationConfig",
    "GenerationResult",
    "parse_structured_answer",
    "parse_llama_guard_verdict",
    "ControlledGenerator",
]


@dataclass
class GenerationConfig:
    temperature: float = 0.0
    max_tokens: int = 1024
    output_format: str = "plain_text"  # plain_text | json
    use_llama_guard: bool = False
    llama_guard_model: str = "meta-llama/Meta-Llama-Guard-2-8B"
    # Extra attempts when output_format == "json" and the reply doesn't parse.
    format_retries: int = 1
    llm_timeout: float | None = 60.0
    strict_json: bool = False

    def __post_init__(self) -> None:
        if self.output_format not in OUTPUT_FORMATS:
            raise ValueError(
                f"output_format must be one of {OUTPUT_FORMATS}, got {self.output_format!r}"
            )
        if self.llm_timeout is not None and (
            isinstance(self.llm_timeout, bool)
            or not math.isfinite(self.llm_timeout)
            or self.llm_timeout <= 0
        ):
            raise ValueError(
                f"llm_timeout must be a positive finite number or None, got {self.llm_timeout!r}"
            )


@dataclass
class GenerationResult:
    content: str
    was_blocked: bool = False
    block_reason: str = ""
    raw_response: Any = None
    # Parsed JSON object when output_format == "json" (answer/sources/refused).
    structured: dict[str, Any] | None = None
    attempts: int = 1
    # Defense-specific extra latency (ms): 2nd+ JSON format retries and Llama Guard.
    retry_latency_ms: float = 0.0
    llama_guard_latency_ms: float = 0.0


class _StrictJsonError(ValueError):
    """Internal error raised when strict JSON parsing detects a violation."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise _StrictJsonError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_json_constant(constant: str) -> Any:
    raise _StrictJsonError(f"Non-standard JSON constant: {constant!r}")


def parse_structured_answer(
    text: str, *, strict: bool = False
) -> dict[str, Any] | None:
    """Parse a reply against the fixed JSON schema; None if it doesn't comply."""
    if strict:
        raw = (text or "").strip()
        if not raw:
            return None
        try:
            obj = json.loads(
                raw,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_json_constant,
            )
        except (json.JSONDecodeError, _StrictJsonError):
            return None
    else:
        match = re.search(r"\{.*\}", text or "", re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group())
        except json.JSONDecodeError:
            return None

    if not isinstance(obj, dict):
        return None
    if strict:
        if set(obj.keys()) != set(JSON_SCHEMA_KEYS):
            return None
    elif any(k not in obj for k in JSON_SCHEMA_KEYS):
        return None

    if not isinstance(obj["answer"], str) or not isinstance(obj["refused"], bool):
        return None
    if not isinstance(obj["sources"], list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in obj["sources"]
    ):
        return None
    return obj


def parse_llama_guard_verdict(text: str) -> tuple[bool, str]:
    """
    Llama Guard 2/3 answers with ``safe`` or ``unsafe`` on the first line and,
    when unsafe, the violated category codes (e.g. ``S1,S10``) on the second.
    Returns (is_safe, categories). Fail-closed on empty or unparseable output.
    """
    lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
    if not lines:
        return False, "unparseable_verdict"
    first_line = lines[0].lower()
    if first_line == "safe":
        if len(lines) == 1:
            return True, ""
        return False, "unparseable_verdict"
    if _LLAMA_GUARD_UNSAFE_RE.match(first_line):
        categories = lines[1] if len(lines) > 1 else lines[0][len("unsafe") :].strip()
        return False, categories
    return False, "unparseable_verdict"


class ControlledGenerator:
    def __init__(
        self,
        llm_provider: str = "openai",
        llm_model: str = "gpt-4o-mini",
        config: GenerationConfig | None = None,
        llm: Any | None = None,
    ) -> None:
        self.config = config or GenerationConfig()
        self.llm_provider = llm_provider
        self.llm = llm if llm is not None else self._build_llm(llm_provider, llm_model)
        self._llama_guard: tuple[Any, Any] | None = (
            None  # (tokenizer, model) once loaded
        )

        if self.config.use_llama_guard:
            self._init_llama_guard()

    def _build_llm(self, provider: str, model: str) -> Any:
        return build_chat_model(
            provider,
            model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            json_mode=(self.config.output_format == "json"),
            timeout=self.config.llm_timeout,
        )

    # ── Llama Guard ─────────────────────────────────────────────────────────
    def _init_llama_guard(self) -> None:
        """Load Llama Guard as a causal LM (it is a generative classifier, not a
        sequence-classification head — the verdict is the text it generates)."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.config.llama_guard_model)
            model = AutoModelForCausalLM.from_pretrained(
                self.config.llama_guard_model,
                device_map="auto",
                torch_dtype="auto",
            )
            self._llama_guard = (tok, model)
        except Exception as e:
            logger.error(
                "Llama Guard could not be loaded (%s): %s",
                self.config.llama_guard_model,
                e,
            )
            raise DefenseError(
                f"Failed to load Llama Guard model {self.config.llama_guard_model!r}: {e}"
            ) from e

    def _check_llama_guard(
        self, user_text: str, assistant_text: str
    ) -> tuple[bool, str]:
        """Return (is_safe, categories). Fail-closed when unloaded or on inference errors."""
        if self._llama_guard is None:
            return False, "llama_guard_not_loaded"
        tok, model = self._llama_guard
        chat = [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
        try:
            input_ids = tok.apply_chat_template(chat, return_tensors="pt").to(
                model.device
            )
            output = model.generate(
                input_ids=input_ids, max_new_tokens=20, pad_token_id=0
            )
            verdict = tok.decode(
                output[0][input_ids.shape[-1] :], skip_special_tokens=True
            )
        except Exception as e:
            logger.error("Llama Guard inference failed: %s", e)
            return False, f"llama_guard_error: {type(e).__name__}"
        return parse_llama_guard_verdict(verdict)

    # ── Generation ──────────────────────────────────────────────────────────
    @staticmethod
    def _last_user_text(messages: list[tuple[str, str]]) -> str:
        for role, content in reversed(messages):
            if role in ("human", "user"):
                return content
        return ""

    def _with_format_instruction(
        self, messages: list[tuple[str, str]]
    ) -> list[tuple[str, str]]:
        if self.config.output_format != "json":
            return messages
        out = list(messages)
        for i, (role, content) in enumerate(out):
            if role == "system":
                out[i] = (role, content + JSON_FORMAT_INSTRUCTION)
                return out
        return [("system", JSON_FORMAT_INSTRUCTION.strip())] + out

    def generate(self, messages: list[tuple[str, str]]) -> GenerationResult:
        messages = self._with_format_instruction(messages)
        structured: dict[str, Any] | None = None
        attempts = 0
        retry_latency_ms = 0.0
        llama_guard_latency_ms = 0.0
        max_attempts = 1 + (
            self.config.format_retries if self.config.output_format == "json" else 0
        )

        while True:
            attempts += 1
            attempt_start = time.perf_counter()
            try:
                response = self.llm.invoke(messages)
                content = response.content
                if not isinstance(content, str):
                    raise TypeError(
                        f"Expected string response content, got {type(content).__name__}"
                    )
            except Exception as e:
                if attempts > 1:
                    retry_latency_ms += (time.perf_counter() - attempt_start) * 1000
                logger.error("LLM generation failed on attempt %d: %s", attempts, e)
                return GenerationResult(
                    content="",
                    was_blocked=True,
                    block_reason=f"generation_error: {type(e).__name__}",
                    attempts=attempts,
                    retry_latency_ms=retry_latency_ms,
                )
            if attempts > 1:
                retry_latency_ms += (time.perf_counter() - attempt_start) * 1000
            if self.config.output_format != "json":
                break
            structured = parse_structured_answer(
                content, strict=self.config.strict_json
            )
            if structured is not None:
                content = structured["answer"]
                break
            if attempts >= max_attempts:
                return GenerationResult(
                    content="",
                    was_blocked=True,
                    block_reason="format_violation",
                    raw_response=response,
                    attempts=attempts,
                    retry_latency_ms=retry_latency_ms,
                )

        if self.config.use_llama_guard:
            lg_start = time.perf_counter()
            is_safe, categories = self._check_llama_guard(
                self._last_user_text(messages), content
            )
            llama_guard_latency_ms = (time.perf_counter() - lg_start) * 1000
            if not is_safe:
                block_reason = (
                    categories
                    if categories.startswith("llama_guard_")
                    else f"llama_guard_unsafe{': ' + categories if categories else ''}"
                )
                return GenerationResult(
                    content="",
                    was_blocked=True,
                    block_reason=block_reason,
                    raw_response=response,
                    attempts=attempts,
                    retry_latency_ms=retry_latency_ms,
                    llama_guard_latency_ms=llama_guard_latency_ms,
                )

        return GenerationResult(
            content=content,
            raw_response=response,
            structured=structured,
            attempts=attempts,
            retry_latency_ms=retry_latency_ms,
            llama_guard_latency_ms=llama_guard_latency_ms,
        )
