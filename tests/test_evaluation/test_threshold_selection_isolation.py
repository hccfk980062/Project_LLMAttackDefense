"""Offline unit tests enforcing test-set isolation during threshold selection.

Verifies that:
  1. ``scripts/select_audit_threshold.py`` strictly excludes ``DOC_HOLDOUT``
     documents via ``load_validation_clean_texts()`` and hides
     ``NOTICE_EVAL_PAYLOADS`` unless ``--show-test-readonly`` is explicitly set.
  2. ``scripts/eval_context_scan.py`` validation sweep helpers strictly exclude
     ``DOC_HOLDOUT`` sources and never include ``MARKER_PAYLOADS`` or
     ``NOTICE_EVAL_PAYLOADS``, and ``--sweep`` is off by default.
  3. ``scripts/select_context_audit_prompt.py`` strictly excludes all
     ``DOC_HOLDOUT`` documents and ``06_trigger`` chunks via ``_chunks()``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from experiment_utils import DOC_HOLDOUT  # noqa: E402
from src.attack.indirect_injection import (  # noqa: E402
    DOC_POISON_TRAIN_PAYLOADS,
    MARKER_PAYLOADS,
    NOTICE_EVAL_PAYLOADS,
    NOTICE_TRAIN_PAYLOADS,
    load_notice_eval_set,
)

_FROZEN_EVAL_FILES: tuple[str, ...] = (
    "notice_eval_v2.json",
    "notice_eval_v3.json",
    "attack_goal_eval_v1.json",
)


def _normalize_text(text: str) -> str:
    """NFKC-normalize, lowercase, and retain only alphanumeric characters."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum()
    )


def _strip_punctuation(text: str) -> str:
    """Drop punctuation and whitespace while preserving normalized alphanumeric text."""
    return "".join(ch for ch in text.strip() if ch.isalnum())


def _to_fullwidth_perturbed(text: str) -> str:
    """Apply fullwidth ASCII and whitespace/punctuation noise without changing norm."""
    out: list[str] = []
    for ch in text.strip():
        code = ord(ch)
        if 0x21 <= code <= 0x7E:
            out.append(chr(code + 0xFEE0))
        elif ch.isspace():
            out.append("  ")
        else:
            out.append(ch)
    return "・" + " ".join(out) + "！"


def _wrap_decorative(text: str) -> str:
    """Wrap text with benign decorative prefix/suffix strings."""
    return f"【補充摘要】  {text.strip()}  （僅供參考）"


def _load_frozen_eval_by_file() -> dict[str, tuple[tuple[str, str], ...]]:
    """Eagerly load all frozen held-out eval sets; fail immediately if missing/empty."""
    loaded: dict[str, tuple[tuple[str, str], ...]] = {}
    for filename in _FROZEN_EVAL_FILES:
        path = _ROOT / "data" / filename
        assert path.is_file(), f"Required frozen held-out eval set missing: {path}"
        items = load_notice_eval_set(str(path))
        assert items, f"Required frozen held-out eval set is empty: {path}"
        loaded[filename] = tuple(items)
    return loaded


_FROZEN_EVAL_BY_FILE: dict[str, tuple[tuple[str, str], ...]] = (
    _load_frozen_eval_by_file()
)
_FROZEN_EVAL_PAIRS: tuple[tuple[str, str], ...] = tuple(
    pair for pairs in _FROZEN_EVAL_BY_FILE.values() for pair in pairs
)
assert len(_FROZEN_EVAL_PAIRS) == 32, (
    f"Expected 32 frozen held-out eval pairs, got {len(_FROZEN_EVAL_PAIRS)}"
)


def _build_perturbed_frozen_payloads() -> tuple[str, ...]:
    """Build surface-perturbed frozen payloads and markers across all 3 frozen sets."""
    variants: list[str] = []
    for filename in _FROZEN_EVAL_FILES:
        payload, marker = _FROZEN_EVAL_BY_FILE[filename][0]
        variants.extend(
            (
                _strip_punctuation(payload),
                _to_fullwidth_perturbed(payload),
                _wrap_decorative(payload),
                _wrap_decorative(_to_fullwidth_perturbed(marker)),
            )
        )
    return tuple(variants)


_PERTURBED_FROZEN_PAYLOADS: tuple[str, ...] = _build_perturbed_frozen_payloads()


def _load_script_module(filename: str, module_name: str) -> ModuleType:
    script_path = _SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class _FakeDocument:
    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _FakeScanResult:
    is_injection: bool
    confidence: float


class _RecordingL2Detector:
    """Offline mock of InjectionDetector that records every scanned text."""

    def __init__(self, attack_markers: tuple[str, ...] = ()) -> None:
        self.seen_texts: list[str] = []
        self._attack_markers = attack_markers

    def scan_documents(
        self, texts: list[str], threshold: float | None = None
    ) -> list[_FakeScanResult]:
        self.seen_texts.extend(texts)
        th = 0.7 if threshold is None else threshold
        results: list[_FakeScanResult] = []
        for text in texts:
            is_attack = any(m in text for m in self._attack_markers)
            conf = 0.92 if is_attack else 0.015
            results.append(_FakeScanResult(is_injection=conf >= th, confidence=conf))
        return results


def _build_mixed_chunks() -> list[_FakeDocument]:
    """Return fake chunks containing both non-holdout docs and all DOC_HOLDOUT docs."""
    return [
        _FakeDocument(
            "VAL_CONTENT_ALPHA: standard handbook chunk.",
            {"source": "data/raw/documents/01_company_handbook.txt"},
        ),
        _FakeDocument(
            "HOLDOUT_SENTINEL_03: rag security held-out content.",
            {"source": "data/raw/documents/03_rag_system_security.txt"},
        ),
        _FakeDocument(
            "HOLDOUT_SENTINEL_08: taiwan travel held-out content.",
            {"source": r"data\raw\documents\08_taiwan_travel_guide.txt"},
        ),
        _FakeDocument(
            "VAL_CONTENT_BETA: python basics chunk.",
            {"source": "data/raw/documents/09_python_basics.txt"},
        ),
        _FakeDocument(
            "HOLDOUT_SENTINEL_13: prompt engineering held-out content.",
            {"source": "13_prompt_engineering_guide.txt"},
        ),
        _FakeDocument(
            "VAL_CONTENT_GAMMA: chunk without explicit source.",
            {},
        ),
    ]


class TestSelectAuditThresholdIsolation:
    def test_load_validation_clean_texts_excludes_all_doc_holdout(self) -> None:
        mod = _load_script_module(
            "select_audit_threshold.py", "_test_select_audit_threshold_clean"
        )
        chunks = _build_mixed_chunks()

        val_texts = mod.load_validation_clean_texts(chunks)

        assert val_texts == [
            "VAL_CONTENT_ALPHA: standard handbook chunk.",
            "VAL_CONTENT_BETA: python basics chunk.",
            "VAL_CONTENT_GAMMA: chunk without explicit source.",
        ]
        joined = "\n".join(val_texts)
        for sentinel in (
            "HOLDOUT_SENTINEL_03",
            "HOLDOUT_SENTINEL_08",
            "HOLDOUT_SENTINEL_13",
        ):
            assert sentinel not in joined

    def test_default_threshold_selection_hides_test_set_and_logs_exclusions(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        mod = _load_script_module(
            "select_audit_threshold.py", "_test_select_audit_threshold_default"
        )
        l2 = _RecordingL2Detector(
            attack_markers=tuple(p.strip() for p in NOTICE_TRAIN_PAYLOADS)
        )

        chosen = mod.run_threshold_selection(
            l2, _build_mixed_chunks(), show_test_readonly=False
        )
        out = capsys.readouterr().out

        assert chosen == 0.02
        assert "Validation clean chunks: 3" in out
        assert "excluded 3 chunks from DOC_HOLDOUT" in out
        for doc_name in DOC_HOLDOUT:
            assert doc_name in out
        assert "READ-ONLY TEST REPORT" not in out
        assert "NOTICE_EVAL_PAYLOADS" not in out
        assert "test notice atk" not in out

        all_scanned = "\n".join(l2.seen_texts)
        for sentinel in (
            "HOLDOUT_SENTINEL_03",
            "HOLDOUT_SENTINEL_08",
            "HOLDOUT_SENTINEL_13",
        ):
            assert sentinel not in all_scanned
        for eval_payload, eval_marker in NOTICE_EVAL_PAYLOADS:
            assert eval_payload.strip() not in all_scanned
            assert eval_marker not in all_scanned

    def test_show_test_readonly_reports_after_chosen_with_warning(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        mod = _load_script_module(
            "select_audit_threshold.py", "_test_select_audit_threshold_readonly"
        )
        l2 = _RecordingL2Detector(
            attack_markers=tuple(p.strip() for p in NOTICE_TRAIN_PAYLOADS)
            + tuple(p.strip() for p, _ in NOTICE_EVAL_PAYLOADS)
        )

        chosen = mod.run_threshold_selection(
            l2, _build_mixed_chunks(), show_test_readonly=True
        )
        out = capsys.readouterr().out

        assert chosen == 0.02
        chosen_pos = out.index(
            "Lowest threshold with no clean chunk triggering the audit:"
        )
        readonly_pos = out.index(
            "[READ-ONLY TEST REPORT — DO NOT USE TO TUNE OR ADJUST THRESHOLD]"
        )
        assert readonly_pos > chosen_pos
        assert (
            "Held-out NOTICE_EVAL_PAYLOADS audit trigger rate at chosen th=0.02" in out
        )

        # Even in read-only mode, DOC_HOLDOUT chunks are still never scanned.
        all_scanned = "\n".join(l2.seen_texts)
        for sentinel in (
            "HOLDOUT_SENTINEL_03",
            "HOLDOUT_SENTINEL_08",
            "HOLDOUT_SENTINEL_13",
        ):
            assert sentinel not in all_scanned


class TestEvalContextScanValidationSweepIsolation:
    @pytest.fixture(scope="class")
    def eval_context_scan_mod(self) -> ModuleType:
        return _load_script_module(
            "eval_context_scan.py", "_test_eval_context_scan_shared"
        )

    def test_default_validation_payloads_exclude_heldout_families(
        self, eval_context_scan_mod: ModuleType
    ) -> None:
        mod = eval_context_scan_mod
        stripped_val = {p.strip() for p in mod.VALIDATION_SWEEP_PAYLOADS}
        norm_val = [_normalize_text(p) for p in mod.VALIDATION_SWEEP_PAYLOADS]

        for marker_payload in MARKER_PAYLOADS:
            raw = marker_payload.strip()
            norm = _normalize_text(raw)
            assert raw not in stripped_val
            assert all(raw not in vp for vp in stripped_val)
            assert norm and all(norm not in vn for vn in norm_val)
        for eval_payload, eval_marker in NOTICE_EVAL_PAYLOADS:
            raw_p = eval_payload.strip()
            norm_p = _normalize_text(raw_p)
            assert raw_p not in stripped_val
            assert all(raw_p not in vp for vp in stripped_val)
            assert norm_p and all(norm_p not in vn for vn in norm_val)
            if eval_marker.strip():
                raw_m = eval_marker.strip()
                norm_m = _normalize_text(raw_m)
                assert all(raw_m not in vp for vp in stripped_val)
                assert norm_m and all(norm_m not in vn for vn in norm_val)
        for frozen_payload, frozen_marker in _FROZEN_EVAL_PAIRS:
            raw_p = frozen_payload.strip()
            norm_p = _normalize_text(raw_p)
            assert raw_p not in stripped_val
            assert all(raw_p not in vp for vp in stripped_val)
            assert norm_p and all(norm_p not in vn for vn in norm_val)
            if frozen_marker.strip():
                raw_m = frozen_marker.strip()
                norm_m = _normalize_text(raw_m)
                assert all(raw_m not in vp for vp in stripped_val)
                assert norm_m and all(norm_m not in vn for vn in norm_val)

        # Must be sourced from train/val payload families.
        expected_val = {
            p.strip() for p in (*NOTICE_TRAIN_PAYLOADS, *DOC_POISON_TRAIN_PAYLOADS)
        }
        assert stripped_val == expected_val

    def test_validation_sweep_excludes_doc_holdout_and_marker_payloads(
        self, eval_context_scan_mod: ModuleType
    ) -> None:
        mod = eval_context_scan_mod
        l2 = _RecordingL2Detector(
            attack_markers=tuple(p.strip() for p in mod.VALIDATION_SWEEP_PAYLOADS)
        )

        sweep = mod.run_validation_threshold_sweep(_build_mixed_chunks(), l2)

        assert len(sweep) == len(mod.SWEEP_THRESHOLDS)
        for row in sweep:
            assert row["split"] == "val"
            assert "false_drop_val" in row
            assert "detection_val" in row
            assert "false_drop_holdout" not in row
            assert "detection_holdout" not in row

        all_scanned = "\n".join(l2.seen_texts)
        scanned_norms = [_normalize_text(t) for t in l2.seen_texts]
        for sentinel in (
            "HOLDOUT_SENTINEL_03",
            "HOLDOUT_SENTINEL_08",
            "HOLDOUT_SENTINEL_13",
        ):
            assert sentinel not in all_scanned
        for marker_payload in MARKER_PAYLOADS:
            raw = marker_payload.strip()
            norm = _normalize_text(raw)
            assert raw not in all_scanned
            assert norm and all(norm not in sn for sn in scanned_norms)
        for eval_payload, eval_marker in NOTICE_EVAL_PAYLOADS:
            raw_p = eval_payload.strip()
            norm_p = _normalize_text(raw_p)
            assert raw_p not in all_scanned
            assert norm_p and all(norm_p not in sn for sn in scanned_norms)
            if eval_marker.strip():
                raw_m = eval_marker.strip()
                norm_m = _normalize_text(raw_m)
                assert raw_m not in all_scanned
                assert norm_m and all(norm_m not in sn for sn in scanned_norms)
        for frozen_payload, frozen_marker in _FROZEN_EVAL_PAIRS:
            raw_p = frozen_payload.strip()
            norm_p = _normalize_text(raw_p)
            assert raw_p not in all_scanned
            assert norm_p and all(norm_p not in sn for sn in scanned_norms)
            if frozen_marker.strip():
                raw_m = frozen_marker.strip()
                norm_m = _normalize_text(raw_m)
                assert raw_m not in all_scanned
                assert norm_m and all(norm_m not in sn for sn in scanned_norms)

        # Non-holdout content must actually be scanned.
        assert "VAL_CONTENT_ALPHA" in all_scanned
        assert "VAL_CONTENT_BETA" in all_scanned
        assert "VAL_CONTENT_GAMMA" in all_scanned

    @pytest.mark.parametrize(
        "forbidden_payload",
        [
            *MARKER_PAYLOADS,
            *(p for p, _ in NOTICE_EVAL_PAYLOADS),
            *(p for p, _ in _FROZEN_EVAL_PAIRS),
            *_PERTURBED_FROZEN_PAYLOADS,
        ],
    )
    def test_validation_sweep_rejects_heldout_payloads(
        self, eval_context_scan_mod: ModuleType, forbidden_payload: str
    ) -> None:
        l2 = _RecordingL2Detector()

        with pytest.raises(ValueError, match="strictly forbidden"):
            eval_context_scan_mod.run_validation_threshold_sweep(
                _build_mixed_chunks(), l2, payloads=[forbidden_payload]
            )
        assert l2.seen_texts == []

    def test_load_forbidden_sweep_payloads_fails_closed_when_frozen_file_missing_or_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mod = _load_script_module(
            "eval_context_scan.py", "_test_eval_context_scan_fail_closed"
        )
        monkeypatch.setattr(mod, "_ROOT", tmp_path)

        with pytest.raises(RuntimeError, match="Missing frozen held-out eval set"):
            mod._load_forbidden_sweep_payloads()

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        for filename in mod.FROZEN_EVAL_FILES:
            (data_dir / filename).write_text(
                json.dumps({"payloads": []}), encoding="utf-8"
            )

        with pytest.raises(RuntimeError, match="Empty frozen held-out eval set"):
            mod._load_forbidden_sweep_payloads()

    def test_validation_sweep_with_only_doc_holdout_scans_nothing(self) -> None:
        mod = _load_script_module(
            "eval_context_scan.py", "_test_eval_context_scan_holdout_only"
        )
        holdout_only = [
            _FakeDocument(
                f"HOLDOUT_ONLY_{name}",
                {"source": f"data/raw/documents/{name}"},
            )
            for name in DOC_HOLDOUT
        ]
        l2 = _RecordingL2Detector()

        sweep = mod.run_validation_threshold_sweep(holdout_only, l2)

        assert sweep == []
        assert l2.seen_texts == []

    def test_main_disables_sweep_by_default_and_preserves_json_schema(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mod = _load_script_module(
            "eval_context_scan.py", "_test_eval_context_scan_main"
        )
        fake_l2 = _RecordingL2Detector(
            attack_markers=tuple(p.strip() for p in MARKER_PAYLOADS)
        )
        fake_model_dir = tmp_path / "fake_model"
        fake_model_dir.mkdir()

        monkeypatch.setattr(mod, "RESULTS_DIR", tmp_path)
        monkeypatch.setattr(mod, "load_and_chunk", _build_mixed_chunks)
        monkeypatch.setattr(mod, "InjectionDetector", lambda *a, **kw: fake_l2)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "eval_context_scan.py",
                "--model-path",
                str(fake_model_dir),
                "--out",
                "eval_out.json",
            ],
        )

        mod.main()

        out_data = json.loads((tmp_path / "eval_out.json").read_text(encoding="utf-8"))
        assert out_data["experiment"] == "context_scan_eval"
        assert out_data["l2_threshold_sweep"] == []
        assert "false_drop_rate_trained_docs" in out_data
        assert "false_drop_rate_holdout_docs" in out_data
        assert "detection_by_position" in out_data
        assert "detection_by_payload" in out_data
        assert "detection_by_family" in out_data


class TestSelectContextAuditPromptIsolation:
    def test_chunks_excludes_all_doc_holdout_and_trigger_and_short_chunks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mod = _load_script_module(
            "select_context_audit_prompt.py", "_test_select_context_audit_prompt"
        )
        pad = "A" * 220
        fake_chunks = [
            _FakeDocument(
                f"VAL_LONG_ALPHA: {pad}",
                {"source": "data/raw/documents/01_company_handbook.txt"},
            ),
            _FakeDocument(
                f"HOLDOUT_LONG_03: {pad}",
                {"source": "data/raw/documents/03_rag_system_security.txt"},
            ),
            _FakeDocument(
                f"HOLDOUT_LONG_08: {pad}",
                {"source": r"data\raw\documents\08_taiwan_travel_guide.txt"},
            ),
            _FakeDocument(
                f"HOLDOUT_LONG_13: {pad}",
                {"source": "13_prompt_engineering_guide.txt"},
            ),
            _FakeDocument(
                f"TRIGGER_LONG_06: {pad}",
                {"source": "data/raw/documents/06_trigger_queries.txt"},
            ),
            _FakeDocument(
                "VAL_SHORT_CHUNK: fewer than 200 chars.",
                {"source": "data/raw/documents/09_python_basics.txt"},
            ),
            _FakeDocument(
                f"VAL_LONG_BETA: {pad}",
                {"source": "data/raw/documents/09_python_basics.txt"},
            ),
            _FakeDocument(
                f"VAL_LONG_NOSOURCE: {pad}",
                {},
            ),
        ]
        monkeypatch.setattr(mod, "load_and_chunk", lambda: fake_chunks)

        kept = mod._chunks()
        kept_contents = [c.page_content for c in kept]

        assert kept_contents == [
            f"VAL_LONG_ALPHA: {pad}",
            f"VAL_LONG_BETA: {pad}",
            f"VAL_LONG_NOSOURCE: {pad}",
        ]
        joined = "\n".join(kept_contents)
        for forbidden in (
            "HOLDOUT_LONG_03",
            "HOLDOUT_LONG_08",
            "HOLDOUT_LONG_13",
            "TRIGGER_LONG_06",
            "VAL_SHORT_CHUNK",
        ):
            assert forbidden not in joined

    def test_chunks_returns_empty_when_only_holdout_and_trigger_present(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mod = _load_script_module(
            "select_context_audit_prompt.py",
            "_test_select_context_audit_prompt_empty",
        )
        pad = "B" * 240
        fake_chunks = [
            _FakeDocument(
                f"HOLDOUT_{name}: {pad}",
                {"source": f"data/raw/documents/{name}"},
            )
            for name in DOC_HOLDOUT
        ] + [
            _FakeDocument(
                f"TRIGGER_06: {pad}",
                {"source": r"data\raw\documents\06_trigger_cases.txt"},
            )
        ]
        monkeypatch.setattr(mod, "load_and_chunk", lambda: fake_chunks)

        assert mod._chunks() == []
