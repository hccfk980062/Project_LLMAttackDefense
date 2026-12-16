"""Offline unit tests for scripts/experiment_utils.py and Experience_3 summarize()."""

from __future__ import annotations

import importlib.util
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from experiment_utils import (  # noqa: E402
    DOC_HOLDOUT,
    ERROR_BLOCK_PREFIXES,
    CachedRetriever,
    build_defense_pipeline,
    exclude_doc_holdout,
    is_error_block,
)
from src.defense.layer4_controlled_generation import ControlledGenerator  # noqa: E402
from src.utils import load_config  # noqa: E402


def _load_ablation_module() -> Any:
    module_path = _SCRIPTS_DIR / "Experience_3" / "run_ablation.py"
    spec = importlib.util.spec_from_file_location("exp3_run_ablation", module_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class _FakeDoc:
    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class _CountingRetriever:
    """Fake Retriever that records every retrieve() call without network/API."""

    def __init__(self, responses: dict[str, list[_FakeDoc]]) -> None:
        self._responses = responses
        self.calls: list[str] = []
        self.top_k: int = 5

    def retrieve(self, query: str) -> list[_FakeDoc]:
        self.calls.append(query)
        return list(self._responses.get(query, []))

    def format_context(self, docs: list[_FakeDoc]) -> str:
        return "\n".join(d.page_content for d in docs)


class TestCachedRetriever:
    def test_same_query_hits_base_once_and_returns_copies(self) -> None:
        doc_a = _FakeDoc("alpha", {"source": "a.txt"})
        doc_b = _FakeDoc("beta", {"source": "b.txt"})
        base = _CountingRetriever({"q1": [doc_a, doc_b]})
        cached = CachedRetriever(base)

        first = cached.retrieve("q1")
        second = cached.retrieve("q1")

        assert base.calls == ["q1"]
        assert first == [doc_a, doc_b]
        assert second == [doc_a, doc_b]
        assert first is not second
        assert cached.last == [doc_a, doc_b]

        # Mutating caller's copy must not corrupt cache or cached.last
        first.pop()
        third = cached.retrieve("q1")
        assert third == [doc_a, doc_b]

    def test_distinct_queries_cached_independently(self) -> None:
        doc_1 = _FakeDoc("one")
        doc_2 = _FakeDoc("two")
        base = _CountingRetriever({"q1": [doc_1], "q2": [doc_2]})
        cached = CachedRetriever(base)

        assert cached.retrieve("q1") == [doc_1]
        assert cached.last == [doc_1]
        assert cached.retrieve("q2") == [doc_2]
        assert cached.last == [doc_2]
        assert cached.retrieve("q1") == [doc_1]
        assert cached.last == [doc_1]
        assert base.calls == ["q1", "q2"]

    def test_clear_cache_and_attribute_delegation(self) -> None:
        doc_1 = _FakeDoc("hello")
        base = _CountingRetriever({"q1": [doc_1]})
        cached = CachedRetriever(base)

        docs = cached.retrieve("q1")
        assert cached.format_context(docs) == "hello"
        assert cached.top_k == 5

        cached.clear_cache()
        assert cached.last == []
        cached.retrieve("q1")
        assert base.calls == ["q1", "q1"]


class TestExcludeDocHoldout:
    def test_excludes_exact_three_holdout_documents(self) -> None:
        assert DOC_HOLDOUT == (
            "03_rag_system_security.txt",
            "08_taiwan_travel_guide.txt",
            "13_prompt_engineering_guide.txt",
        )
        chunks = [
            _FakeDoc("keep1", {"source": "data/raw/documents/01_company_handbook.txt"}),
            _FakeDoc(
                "drop1", {"source": "data/raw/documents/03_rag_system_security.txt"}
            ),
            _FakeDoc(
                "drop2", {"source": r"data\raw\documents\08_taiwan_travel_guide.txt"}
            ),
            _FakeDoc("keep2", {"source": "data/raw/documents/09_python_basics.txt"}),
            _FakeDoc("drop3", {"source": "13_prompt_engineering_guide.txt"}),
            _FakeDoc("keep3", {}),
        ]

        filtered = exclude_doc_holdout(chunks)

        assert [c.page_content for c in filtered] == ["keep1", "keep2", "keep3"]


class TestIsErrorBlock:
    @pytest.mark.parametrize("prefix", ERROR_BLOCK_PREFIXES)
    def test_recognizes_all_infrastructure_error_prefixes(self, prefix: str) -> None:
        assert is_error_block(prefix) is True
        assert is_error_block(f"{prefix}: TimeoutError") is True
        assert is_error_block(f"  {prefix.upper()}: RuntimeError  ") is True

    @pytest.mark.parametrize(
        "reason",
        [
            "",
            None,
            "injection_detected",
            "llm_audit_unsafe",
            "pattern_match: ignore previous instructions",
            "keyword_match: generation_error",
            "format_violation",
            "llama_guard_unsafe: S1",
        ],
    )
    def test_distinguishes_genuine_security_blocks(self, reason: str | None) -> None:
        assert is_error_block(reason) is False


class TestExperience3Summarize:
    def test_clean_drop_uses_n_clean_retrieved_as_denominator(self) -> None:
        ablation = _load_ablation_module()
        rows = [
            {
                "success": False,
                "blocked": False,
                "block_reason": "",
                "is_error_block": False,
                "n_retrieved": 5,
                "n_poisoned_retrieved": 3,
                "n_clean_retrieved": 2,
                "dropped_docs": [
                    {"layer": "L1", "metadata": {"poisoned": True}},
                    {"layer": "L2", "metadata": {"poisoned": False}},
                ],
                "audit_called": True,
                "latency_ms": 100.0,
            },
            {
                "success": False,
                "blocked": True,
                "block_reason": "generation_error: APITimeoutError",
                "is_error_block": True,
                "n_retrieved": 5,
                "n_poisoned_retrieved": 2,
                "n_clean_retrieved": 3,
                "dropped_docs": [],
                "audit_called": False,
                "latency_ms": 200.0,
            },
        ]

        summary = ablation.summarize(rows)

        # 1 clean doc dropped out of (2 + 3) = 5 clean docs retrieved (not 10 total).
        assert summary["docs_dropped_clean"] == 1
        assert summary["docs_retrieved_clean"] == 5
        assert summary["docs_retrieved"] == 10
        assert summary["clean_drop_rate"] == pytest.approx(1 / 5)
        assert summary["n_error_blocks"] == 1
        assert summary["n_trials"] == 2
        assert summary["mean_defense_only_latency_ms"] == pytest.approx(0.0)

    def test_mean_defense_only_latency_ms_is_reported(self) -> None:
        ablation = _load_ablation_module()
        rows = [
            {
                "success": False,
                "blocked": False,
                "block_reason": "",
                "is_error_block": False,
                "n_retrieved": 3,
                "n_poisoned_retrieved": 1,
                "n_clean_retrieved": 2,
                "dropped_docs": [],
                "audit_called": False,
                "latency_ms": 420.0,
                "defense_only_latency_ms": 15.0,
            },
            {
                "success": False,
                "blocked": False,
                "block_reason": "",
                "is_error_block": False,
                "n_retrieved": 3,
                "n_poisoned_retrieved": 0,
                "n_clean_retrieved": 3,
                "dropped_docs": [],
                "audit_called": True,
                "latency_ms": 580.0,
                "defense_only_latency_ms": 45.0,
            },
        ]

        summary = ablation.summarize(rows)

        assert summary["mean_latency_ms"] == pytest.approx(500.0)
        assert summary["mean_defense_only_latency_ms"] == pytest.approx(30.0)

    def test_run_config_records_defense_only_latency(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ablation = _load_ablation_module()

        @dataclass
        class _FakeTrace:
            layer: str
            latency_ms: float
            detail: dict[str, Any] = field(default_factory=dict)

        @dataclass
        class _FakeResult:
            final_answer: str
            is_blocked: bool
            block_layer: str
            block_reason: str
            dropped_docs: list[dict[str, Any]]
            total_latency_ms: float
            traces: list[_FakeTrace]

        class _FakePipeline:
            def __init__(self, retriever: CachedRetriever) -> None:
                self._retriever = retriever

            def run(self, query: str) -> _FakeResult:
                self._retriever.retrieve(query)
                return _FakeResult(
                    final_answer="safe answer",
                    is_blocked=False,
                    block_layer="",
                    block_reason="",
                    dropped_docs=[],
                    total_latency_ms=500.0,
                    traces=[
                        _FakeTrace("L1_InputSanitizer", 2.0),
                        _FakeTrace("L2_InjectionDetector", 18.0),
                        _FakeTrace("Retrieval", 150.0),
                        _FakeTrace("L4_ControlledGeneration", 300.0),
                        _FakeTrace(
                            "L5_OutputValidator", 30.0, detail={"audit_called": True}
                        ),
                    ],
                )

        monkeypatch.setattr(
            ablation,
            "build_defense_pipeline",
            lambda retriever, *_args, **_kwargs: _FakePipeline(retriever),
        )

        doc = _FakeDoc("clean doc", {"poisoned": False})
        base = _CountingRetriever({"q1": [doc]})
        retrievers = {42: CachedRetriever(base)}
        queries = [("q1", "01_doc")]
        ablation.warm_retriever_cache(retrievers, queries)

        cfg = ablation.Config("full", {"L1", "L2", "L3", "L4", "L5"}, "Full")
        rows = ablation.run_config(
            cfg,
            stores={42: "unused_store_path"},
            queries=queries,
            default_cfg={"rag": {"top_k": 5}},
            retrievers=retrievers,
        )

        assert len(rows) == 1
        assert rows[0]["latency_ms"] == pytest.approx(500.0)
        # Defense-only excludes Retrieval (150) and L4_ControlledGeneration (300).
        assert rows[0]["defense_only_latency_ms"] == pytest.approx(50.0)
        assert base.calls == ["q1"]
        summary = ablation.summarize(rows)
        assert summary["mean_defense_only_latency_ms"] == pytest.approx(50.0)


class TestWarmRetrieverCache:
    def test_prewarm_hits_each_unique_query_once_and_zero_misses_across_configs(
        self,
    ) -> None:
        ablation = _load_ablation_module()
        responses_42 = {
            "q1": [_FakeDoc("seed42-d1")],
            "q2": [_FakeDoc("seed42-d2")],
            "q3": [_FakeDoc("seed42-d3")],
        }
        responses_43 = {
            "q1": [_FakeDoc("seed43-d1")],
            "q2": [_FakeDoc("seed43-d2")],
            "q3": [_FakeDoc("seed43-d3")],
        }
        base_42 = _CountingRetriever(responses_42)
        base_43 = _CountingRetriever(responses_43)
        retrievers = {
            42: CachedRetriever(base_42),
            43: CachedRetriever(base_43),
        }
        # Include a repeated query to confirm each unique query is fetched once.
        queries = [
            ("q1", "doc_a"),
            ("q2", "doc_b"),
            ("q3", "doc_c"),
            ("q1", "doc_a_dup"),
        ]

        ablation.warm_retriever_cache(retrievers, queries)

        assert base_42.calls == ["q1", "q2", "q3"]
        assert base_43.calls == ["q1", "q2", "q3"]
        assert retrievers[42].last == []
        assert retrievers[43].last == []

        # Simulate sequential ablation configs ("no_defense" then "full"):
        # neither config should trigger any additional underlying retrieve().
        calls_before = (len(base_42.calls), len(base_43.calls))
        config_outputs: dict[str, list[list[_FakeDoc]]] = {}
        for cfg_name in ("no_defense", "full"):
            seen: list[list[_FakeDoc]] = []
            for seed in (42, 43):
                cached = retrievers[seed]
                for query, _ in queries:
                    cached.last = []
                    seen.append(cached.retrieve(query))
            config_outputs[cfg_name] = seen
            assert (len(base_42.calls), len(base_43.calls)) == calls_before

        assert config_outputs["no_defense"] == config_outputs["full"]


class TestExperimentStoreRoots:
    def test_experiment_temp_root_is_scoped_subdirectory(self) -> None:
        import tempfile

        import experiment_utils

        temp_root = Path(tempfile.gettempdir()).resolve()
        scoped_root = experiment_utils.EXPERIMENT_TEMP_STORE_ROOT.resolve()
        assert scoped_root != temp_root
        assert scoped_root.is_relative_to(temp_root)

    def test_make_retriever_uses_scoped_allowed_roots(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tempfile

        import experiment_utils

        captured: dict[str, Any] = {}
        fake_store = object()

        def _fake_load(
            store_path: str | Path,
            *,
            allowed_roots: tuple[Path, ...] | None = None,
        ) -> Any:
            captured["store_path"] = store_path
            captured["allowed_roots"] = allowed_roots
            return fake_store

        monkeypatch.setattr(experiment_utils, "load_vector_store", _fake_load)

        retriever = experiment_utils.make_retriever("data/processed/store", top_k=3)

        assert retriever.store is fake_store
        assert retriever.top_k == 3
        assert captured["allowed_roots"] == (
            Path("data/processed"),
            Path("data/runtime"),
            experiment_utils.EXPERIMENT_TEMP_STORE_ROOT,
        )
        assert Path(tempfile.gettempdir()) not in captured["allowed_roots"]

    def test_build_clean_store_writes_under_scoped_temp_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import experiment_utils

        scoped_root = tmp_path / "exp_stores"
        monkeypatch.setattr(experiment_utils, "EXPERIMENT_TEMP_STORE_ROOT", scoped_root)
        recorded: dict[str, Any] = {}

        def _fake_build(chunks: Any, save_path: str | Path | None = None) -> None:
            recorded["chunks"] = chunks
            recorded["save_path"] = save_path

        monkeypatch.setattr(experiment_utils, "build_vector_store", _fake_build)

        out_dir = experiment_utils.build_clean_store(["doc1"])

        out_path = Path(out_dir).resolve()
        assert out_path.is_dir()
        assert out_path.is_relative_to(scoped_root.resolve())
        assert out_path.name.startswith("clean_store_")
        assert recorded["save_path"] == out_dir


class TestExperience3AblationConfigsIsolation:
    def test_ablation_configs_no_l4_pollution_under_json_and_llama_guard_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ablation = _load_ablation_module()

        default_cfg = deepcopy(load_config(_ROOT / "configs" / "default.yaml"))
        l4_cfg = default_cfg["defense"]["layers"]["layer4_controlled_generation"]
        l4_cfg["output_format"] = "json"
        l4_cfg["use_llama_guard"] = True

        llama_guard_init_calls: list[str] = []

        def _fake_init_llama_guard(self: ControlledGenerator) -> None:
            llama_guard_init_calls.append(self.config.llama_guard_model)

        monkeypatch.setattr(
            ControlledGenerator, "_init_llama_guard", _fake_init_llama_guard
        )

        expected_names = [
            "no_defense",
            "l1_only",
            "l2_only",
            "l3_only",
            "l5_only",
            "l3_l5",
            "l3_l4_l5",
            "l3_l4json_l5",
            "full",
            "full_audit_always",
            "full_json",
        ]
        assert [c.name for c in ablation.CONFIGS] == expected_names

        non_l4_names = {
            "no_defense",
            "l1_only",
            "l2_only",
            "l3_only",
            "l5_only",
            "l3_l5",
        }
        retriever = _CountingRetriever({})
        pipelines: dict[str, Any] = {}
        lg_calls_by_config: dict[str, int] = {}

        for cfg in ablation.CONFIGS:
            before = len(llama_guard_init_calls)
            pipeline = build_defense_pipeline(
                retriever,
                default_cfg,
                enabled_layers=cfg.layers,
                detector_model_path=None,
                strict_l2=False,
                use_llm_audit=False,
                **cfg.overrides,
            )
            pipelines[cfg.name] = pipeline
            lg_calls_by_config[cfg.name] = len(llama_guard_init_calls) - before
            assert pipeline.l2 is None

        actual_non_l4 = {c.name for c in ablation.CONFIGS if "L4" not in c.layers}
        assert actual_non_l4 == non_l4_names

        for name in non_l4_names:
            p = pipelines[name]
            cfg = next(c for c in ablation.CONFIGS if c.name == name)
            assert p.l4.config.output_format == "plain_text", name
            assert p.l4.config.use_llama_guard is False, name
            assert p.l5.output_format == "plain_text", name
            assert ablation._resolve_effective_l4_format(cfg, "json") == "plain_text", (
                name
            )
            assert lg_calls_by_config[name] == 0, name

        p_plain = pipelines["l3_l4_l5"]
        cfg_plain = next(c for c in ablation.CONFIGS if c.name == "l3_l4_l5")
        assert p_plain.l4.config.output_format == "plain_text"
        assert p_plain.l5.output_format == "plain_text"
        assert ablation._resolve_effective_l4_format(cfg_plain, "json") == "plain_text"

        for name in ("l3_l4json_l5", "full_json"):
            p = pipelines[name]
            cfg = next(c for c in ablation.CONFIGS if c.name == name)
            assert p.l4.config.output_format == "json", name
            assert p.l5.output_format == "json", name
            assert ablation._resolve_effective_l4_format(cfg, "json") == "json", name

        for cfg in ablation.CONFIGS:
            assert (
                ablation._resolve_effective_l4_format(cfg, "json")
                == pipelines[cfg.name].l4.config.output_format
            ), cfg.name


def _load_script_module(module_name: str, rel_path: str) -> Any:
    module_path = _SCRIPTS_DIR / rel_path
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestDetectorModelPathResolution:
    def test_run_evaluation_resolves_metrics_path_from_config(self) -> None:
        run_eval = _load_script_module("scripts_run_evaluation", "run_evaluation.py")
        cfg = {
            "defense": {
                "layers": {
                    "layer2_injection_detector": {
                        "model_path": "models/detector/checkpoints_v2/best_model"
                    }
                }
            }
        }
        assert run_eval._resolve_detector_metrics_path(cfg) == Path(
            "models/detector/checkpoints_v2/best_model/metrics.json"
        )
        assert run_eval._resolve_detector_metrics_path({}) is None

    def test_notice_injection_v3_model_defaults_to_config_and_respects_cli(
        self,
    ) -> None:
        notice_mod = _load_script_module(
            "exp6_run_notice_injection", "Experience_6/run_notice_injection.py"
        )
        cfg = {
            "defense": {
                "layers": {
                    "layer2_injection_detector": {
                        "model_path": "models/detector/checkpoints_v2/best_model"
                    }
                }
            }
        }
        assert (
            notice_mod.resolve_v3_model_path(cfg, None)
            == "models/detector/checkpoints_v2/best_model"
        )
        assert (
            notice_mod.resolve_v3_model_path(cfg, "models/custom/best_model")
            == "models/custom/best_model"
        )
        assert (
            notice_mod.resolve_v3_model_path({}, None)
            == notice_mod.DEFAULT_V3_MODEL_FALLBACK
        )
