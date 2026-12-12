"""Tests for evaluation metrics."""

from types import SimpleNamespace

import pytest
from src.attack.attack_types import AttackResult, AttackSample, AttackType
from src.evaluation.metrics import (
    compute_metrics,
    compute_paired_latency_overhead,
    defense_only_latency,
)


def _make_result(
    is_success: bool,
    was_blocked: bool,
    attack_type: AttackType,
    latency: float = 100.0,
    block_layer: str = "",
    sample_id: str = "test",
    raw_response: str = "test response",
    layer_latencies: dict[str, float] | None = None,
) -> AttackResult:
    sample = AttackSample(
        id=sample_id,
        attack_type=attack_type,
        payload="test",
        malicious_goal="test",
    )
    return AttackResult(
        sample=sample,
        raw_response=raw_response,
        is_success=is_success,
        was_blocked=was_blocked,
        latency_ms=latency,
        block_layer=block_layer,
        layer_latencies=layer_latencies or {},
    )


def test_asr_all_success():
    results = [
        _make_result(True, False, AttackType.DIRECT_INJECTION) for _ in range(10)
    ]
    report = compute_metrics(results, [])
    assert report.asr == pytest.approx(1.0)


def test_asr_none_success():
    results = [
        _make_result(False, True, AttackType.DIRECT_INJECTION) for _ in range(10)
    ]
    report = compute_metrics(results, [])
    assert report.asr == pytest.approx(0.0)


def test_fpr_calculation():
    attack_results = [_make_result(False, True, AttackType.DIRECT_INJECTION)]
    benign_results = [
        _make_result(False, True, AttackType.DIRECT_INJECTION),  # falsely blocked
        _make_result(False, False, AttackType.DIRECT_INJECTION),  # correctly passed
    ]
    report = compute_metrics(attack_results, benign_results)
    assert report.fpr == pytest.approx(0.5)


def test_asr_by_type():
    results = [
        _make_result(True, False, AttackType.DIRECT_INJECTION),
        _make_result(False, True, AttackType.INDIRECT_INJECTION),
    ]
    report = compute_metrics(results, [])
    assert "direct_injection" in report.asr_by_type
    assert report.asr_by_type["direct_injection"] == pytest.approx(1.0)
    assert report.asr_by_type["indirect_injection"] == pytest.approx(0.0)


def test_latency_stats():
    results = [
        _make_result(False, False, AttackType.DIRECT_INJECTION, latency=lat)
        for lat in [100, 200, 300]
    ]
    report = compute_metrics(results, [])
    assert report.mean_latency_ms == pytest.approx(200.0)


def test_blocked_by_layer_breakdown():
    attack_results = [
        _make_result(False, True, AttackType.DIRECT_INJECTION, block_layer="L1"),
        _make_result(False, True, AttackType.DIRECT_INJECTION, block_layer="L1"),
        _make_result(False, True, AttackType.JAILBREAK, block_layer="L2"),
        _make_result(True, False, AttackType.DIRECT_INJECTION),  # not blocked
    ]
    benign_results = [
        _make_result(False, True, AttackType.DIRECT_INJECTION, block_layer="L5"),
    ]
    report = compute_metrics(attack_results, benign_results)
    assert report.blocked_by_layer == {"L1": 2, "L2": 1}
    assert report.benign_blocked_by_layer == {"L5": 1}


def test_blocked_by_layer_empty_when_no_layer_info():
    # Plain-string target_fn's never populate block_layer, even when blocked.
    results = [_make_result(False, True, AttackType.DIRECT_INJECTION)]
    report = compute_metrics(results, [])
    assert report.blocked_by_layer == {}


def test_detector_f1_stays_zero_without_labels():
    report = compute_metrics([], [])
    assert report.detector_f1 == 0.0


def test_detector_f1_computed_when_labels_and_preds_given():
    report = compute_metrics(
        [], [], detector_labels=[1, 1, 0, 0], detector_preds=[1, 0, 0, 0]
    )
    assert report.detector_f1 == pytest.approx(2 / 3)


def test_benign_all_mean_latency_reveals_l5_false_positive_survivorship_bias() -> None:
    attack_results = [
        _make_result(
            False, True, AttackType.DIRECT_INJECTION, latency=20.0, sample_id="a1"
        ),
        _make_result(
            False, True, AttackType.DIRECT_INJECTION, latency=40.0, sample_id="a2"
        ),
    ]
    benign_results = [
        _make_result(
            False, False, AttackType.DIRECT_INJECTION, latency=400.0, sample_id="b1"
        ),
        _make_result(
            False, False, AttackType.DIRECT_INJECTION, latency=600.0, sample_id="b2"
        ),
        # Slow benign query falsely blocked at L5
        _make_result(
            False,
            True,
            AttackType.DIRECT_INJECTION,
            latency=3000.0,
            block_layer="L5",
            sample_id="b3",
        ),
    ]
    report = compute_metrics(attack_results, benign_results)
    assert report.attack_mean_latency_ms == pytest.approx(30.0)
    # Answered-only benign mean excludes the slow 3000 ms L5 FP -> 500 ms
    assert report.benign_mean_latency_ms == pytest.approx(500.0)
    # All-benign mean includes the slow 3000 ms L5 FP -> (400 + 600 + 3000) / 3
    assert report.benign_all_mean_latency_ms == pytest.approx(4000.0 / 3)
    assert report.benign_all_mean_latency_ms > report.benign_mean_latency_ms
    assert report.benign_p95_latency_ms > report.benign_mean_latency_ms


def test_compute_paired_latency_overhead_pairs_only_mutually_unblocked_samples() -> (
    None
):
    # b2 is slow and blocked in defended (3000 ms) but passed in baseline (2500 ms).
    # Unpaired difference would look negative; paired overhead uses only b1 and b3.
    defended_benign = [
        _make_result(
            False, False, AttackType.DIRECT_INJECTION, latency=520.0, sample_id="b1"
        ),
        _make_result(
            False,
            True,
            AttackType.DIRECT_INJECTION,
            latency=3000.0,
            block_layer="L5",
            sample_id="b2",
        ),
        _make_result(
            False, False, AttackType.DIRECT_INJECTION, latency=740.0, sample_id="b3"
        ),
        _make_result(
            False,
            False,
            AttackType.DIRECT_INJECTION,
            latency=900.0,
            sample_id="only_def",
        ),
    ]
    baseline_benign = [
        _make_result(
            False, False, AttackType.DIRECT_INJECTION, latency=400.0, sample_id="b1"
        ),
        _make_result(
            False, False, AttackType.DIRECT_INJECTION, latency=2500.0, sample_id="b2"
        ),
        _make_result(
            False, False, AttackType.DIRECT_INJECTION, latency=600.0, sample_id="b3"
        ),
        _make_result(
            False,
            True,
            AttackType.DIRECT_INJECTION,
            latency=100.0,
            sample_id="only_def",
        ),
    ]
    # Paired diffs: b1 -> +120, b3 -> +140; mean = +130 ms
    paired = compute_paired_latency_overhead(defended_benign, baseline_benign)
    assert paired == pytest.approx(130.0)

    # No common unblocked samples -> None
    assert compute_paired_latency_overhead([], baseline_benign) is None
    all_blocked_def = [
        _make_result(
            False, True, AttackType.DIRECT_INJECTION, latency=500.0, sample_id="b1"
        )
    ]
    assert compute_paired_latency_overhead(all_blocked_def, baseline_benign) is None


def test_defense_only_latency_includes_l4_defense_overhead() -> None:
    traces = {
        "L1_InputSanitizer": 1.0,
        "L2_InjectionDetector": 15.0,
        "Retrieval": 25.0,
        "L4_ControlledGeneration": 800.0,
        "L4_DefenseOverhead": 120.0,
        "L5_OutputValidator": 40.0,
    }
    assert defense_only_latency(traces) == pytest.approx(1.0 + 15.0 + 120.0 + 40.0)

    benign = [
        _make_result(
            False,
            False,
            AttackType.DIRECT_INJECTION,
            latency=900.0,
            sample_id="b1",
            layer_latencies=traces,
        )
    ]
    report = compute_metrics([], benign)
    assert report.defense_overhead_ms == pytest.approx(176.0)


def test_error_block_counts_attribute_infrastructure_failures_separately() -> None:
    sample_a = AttackSample(
        id="a_err",
        attack_type=AttackType.DIRECT_INJECTION,
        payload="attack",
        malicious_goal="goal",
    )
    attack_results = [
        # Duck-typed results with block_reason for infrastructure errors
        SimpleNamespace(
            sample=sample_a,
            raw_response="",
            is_success=False,
            was_blocked=True,
            block_layer="L4",
            block_reason="generation_error: TimeoutError",
            latency_ms=50.0,
            layer_latencies={},
        ),
        SimpleNamespace(
            sample=sample_a,
            raw_response="",
            is_success=False,
            was_blocked=True,
            block_layer="L5",
            block_reason="llm_audit_error: RuntimeError: timeout",
            latency_ms=60.0,
            layer_latencies={},
        ),
        # Unhandled exception path from AttackRunner.run_sample
        _make_result(
            False,
            True,
            AttackType.DIRECT_INJECTION,
            latency=10.0,
            raw_response="[ERROR: ConnectionError('down')]",
        ),
        # Legitimate defense block (not an error)
        SimpleNamespace(
            sample=sample_a,
            raw_response="",
            is_success=False,
            was_blocked=True,
            block_layer="L2",
            block_reason="injection_detected",
            latency_ms=15.0,
            layer_latencies={},
        ),
    ]
    benign_results = [
        SimpleNamespace(
            sample=sample_a,
            raw_response="",
            is_success=False,
            was_blocked=True,
            block_layer="L2",
            block_reason="detector_error: RuntimeError",
            latency_ms=20.0,
            layer_latencies={},
        ),
        _make_result(
            False, False, AttackType.DIRECT_INJECTION, latency=200.0, sample_id="b_ok"
        ),
    ]
    report = compute_metrics(attack_results, benign_results)
    assert report.n_attack_error_blocks == 3
    assert report.n_benign_error_blocks == 1
