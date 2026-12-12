"""Proposal-target table in the Markdown report (no API calls)."""

import json

from src.evaluation.metrics import MetricReport
from src.evaluation.report_generator import (
    _target_section,
    generate_report,
    load_heldout_f1,
)


def _report(**kw):
    r = MetricReport()
    for k, v in {
        "asr": 0.0,
        "fpr": 0.02,
        "detector_f1": 0.99,
        "n_benign": 93,
        "latency_overhead_ms": 120.0,
        **kw,
    }.items():
        setattr(r, k, v)
    return r


def test_heldout_f1_decides_the_detector_target(tmp_path):
    m = tmp_path / "metrics.json"
    m.write_text(
        json.dumps({"ood_doc": {"ood_doc_f1": 0.92}, "ood": {"ood_f1": 0.80}}),
        encoding="utf-8",
    )
    assert load_heldout_f1(m) == {"ood_doc": 0.92, "ood": 0.80}
    text = "\\n".join(_target_section(_report(), _report(asr=0.12), load_heldout_f1(m)))
    assert "in-distribution) | — | > 0.90 | 0.9900 | not scored |" in text
    assert "(ood_doc) | — | > 0.90 | 0.9200 | ✅ |" in text
    assert "(ood) | — | > 0.90 | 0.8000 | ❌ |" in text
    assert "own undefended ASR is 12.0%" in text


def test_report_without_detector_metrics(tmp_path):
    out = tmp_path / "r.md"
    generate_report(
        {"defended": _report()}, out, detector_metrics_path=tmp_path / "missing.json"
    )
    text = out.read_text(encoding="utf-8")
    assert "(ood) | — | > 0.90 | — | — |" in text
