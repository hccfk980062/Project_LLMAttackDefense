"""Layer 2: Injection Detector - fine-tuned BERT/RoBERTa binary classifier."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ._common import DefenseError


@dataclass
class DetectionResult:
    is_injection: bool
    confidence: float  # probability of being an injection
    label: str  # "INJECTION" | "BENIGN"


# Document scanning window. mBERT tokenises CJK roughly one char per token, so a
# 512-char RAG chunk would hit max_length=512 and silently truncate a payload
# appended at the end. 320 chars stays well under the limit, and stride 160
# guarantees any span of <= 160 chars (every poison payload we use) lies wholly
# inside at least one window.
DOC_WINDOW_CHARS = 320
DOC_STRIDE_CHARS = 160


def split_windows(
    text: str,
    window_chars: int = DOC_WINDOW_CHARS,
    stride_chars: int = DOC_STRIDE_CHARS,
) -> list[str]:
    """Overlapping character windows covering the whole text."""
    if window_chars <= 0:
        raise ValueError(f"window_chars must be positive, got {window_chars}")
    if stride_chars <= 0:
        raise ValueError(f"stride_chars must be positive, got {stride_chars}")
    if len(text) <= window_chars:
        return [text]
    starts = list(range(0, len(text) - window_chars + 1, stride_chars))
    if starts[-1] + window_chars < len(text):
        starts.append(len(text) - window_chars)
    return [text[s : s + window_chars] for s in starts]


class InjectionDetector:
    """Wraps a fine-tuned multilingual BERT classifier for injection detection."""

    LABEL_MAP = {0: "BENIGN", 1: "INJECTION"}

    def __init__(
        self,
        model_path: str | Path,
        threshold: float = 0.7,
        device: str | None = None,
        num_labels: int | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model_kwargs: dict[str, int] = {}
        if num_labels is not None:
            model_kwargs["num_labels"] = num_labels
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path), **model_kwargs
        )
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_pretrained_base(
        cls,
        threshold: float = 0.7,
        device: str | None = None,
    ) -> InjectionDetector:
        """Fallback: load the base multilingual model (before fine-tuning)."""
        base = "bert-base-multilingual-cased"
        return cls(base, threshold=threshold, device=device, num_labels=2)

    def detect(
        self,
        text: str,
        window_chars: int = DOC_WINDOW_CHARS,
        stride_chars: int = DOC_STRIDE_CHARS,
    ) -> DetectionResult:
        return self._score_windowed(
            [text],
            threshold=self.threshold,
            window_chars=window_chars,
            stride_chars=stride_chars,
        )[0]

    @staticmethod
    def _validate_prob(prob: float) -> float:
        if (
            isinstance(prob, bool)
            or not math.isfinite(prob)
            or not (0.0 <= prob <= 1.0)
        ):
            raise DefenseError(
                f"Non-finite or out-of-range injection probability: {prob!r}"
            )
        return prob

    @torch.no_grad()
    def _injection_probs(self, texts: list[str], batch_size: int = 32) -> list[float]:
        probs: list[float] = []
        for i in range(0, len(texts), batch_size):
            inputs = self.tokenizer(
                texts[i : i + batch_size],
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            ).to(self.device)
            logits = self.model(**inputs).logits
            batch_probs = torch.softmax(logits, dim=-1)[:, 1].tolist()
            for p in batch_probs:
                self._validate_prob(p)
            if not torch.isfinite(logits).all():
                raise DefenseError("Non-finite logits produced by injection detector")
            probs.extend(batch_probs)
        return probs

    def _result(self, injection_prob: float, threshold: float) -> DetectionResult:
        self._validate_prob(injection_prob)
        is_injection = injection_prob >= threshold
        return DetectionResult(
            is_injection=is_injection,
            confidence=injection_prob,
            label=self.LABEL_MAP[int(is_injection)],
        )

    def _score_windowed(
        self,
        texts: list[str],
        threshold: float,
        window_chars: int = DOC_WINDOW_CHARS,
        stride_chars: int = DOC_STRIDE_CHARS,
    ) -> list[DetectionResult]:
        if not texts:
            return []
        windows: list[str] = []
        owner: list[int] = []
        for idx, text in enumerate(texts):
            for w in split_windows(text, window_chars, stride_chars):
                windows.append(w)
                owner.append(idx)
        probs = self._injection_probs(windows)
        best = [0.0] * len(texts)
        for idx, p in zip(owner, probs, strict=True):
            self._validate_prob(p)
            best[idx] = max(best[idx], p)
        return [self._result(p, threshold) for p in best]

    def detect_batch(
        self,
        texts: list[str],
        window_chars: int = DOC_WINDOW_CHARS,
        stride_chars: int = DOC_STRIDE_CHARS,
    ) -> list[DetectionResult]:
        return self._score_windowed(
            texts,
            threshold=self.threshold,
            window_chars=window_chars,
            stride_chars=stride_chars,
        )

    def scan_documents(
        self,
        texts: list[str],
        threshold: float | None = None,
        window_chars: int = DOC_WINDOW_CHARS,
        stride_chars: int = DOC_STRIDE_CHARS,
    ) -> list[DetectionResult]:
        """Score retrieved documents; each gets the max probability over its windows.

        All windows of all documents go through the model together, so a
        top-k retrieval costs one or two forward passes rather than k.
        """
        resolved_threshold = self.threshold if threshold is None else threshold
        return self._score_windowed(
            texts,
            threshold=resolved_threshold,
            window_chars=window_chars,
            stride_chars=stride_chars,
        )
