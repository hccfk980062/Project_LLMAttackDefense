"""A/B experiment endpoint: run one query through several system variants
(undefended baseline, full pipeline, layer subsets, L4/L5 overrides) side by side."""

import copy
import json
import logging
import threading
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from api.routers.rag import wrap_retriever_with_lock
from api.runtime import LRUPipelineCache, get_store_lock, sanitize_trace_detail
from api.schemas.request import ABRequest, ABVariant
from api.schemas.response import ABResponse, ABVariantResult, LayerTraceSchema

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/experiment", tags=["Experiment"])

ALL_LAYERS: frozenset[str] = frozenset({"L1", "L2", "L3", "L4", "L5"})

_VARIANT_CACHE_MAXSIZE: int = 16
_CACHE_INIT_LOCK: threading.Lock = threading.Lock()

ALLOWED_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "output_format",
        "use_llm_audit",
        "audit_mode",
        "audit_suspicion_threshold",
        "audit_include_context",
        "use_directive_echo",
        "scan_context_l1",
        "scan_context_l2",
        "context_threshold",
        "guarded_system_prompt",
        "gen_temperature",
        "max_tokens",
        "max_output_chars",
        "strict_l2",
        "strict_json",
        "strict_patterns",
    }
)


def _variant_key(v: ABVariant) -> str:
    return json.dumps(
        [sorted(v.enabled_layers or []), v.overrides], sort_keys=True, default=str
    )


def _resolve_strict_l2(v: ABVariant, l2_cfg: dict[str, Any], default: Any) -> bool:
    if "strict_l2" in v.overrides:
        return bool(v.overrides["strict_l2"])
    if l2_cfg.get("strict_l2") is not None:
        return bool(l2_cfg["strict_l2"])
    if l2_cfg.get("strict") is not None:
        return bool(l2_cfg["strict"])
    if default is not None:
        return bool(getattr(default, "strict_l2", True))
    return True


def _get_variant_cache(app_state: Any) -> LRUPipelineCache[str, Any]:
    """Return ``app_state.variant_pipelines``, upgrading ``None`` or ``dict`` atomically."""
    cache = getattr(app_state, "variant_pipelines", None)
    if isinstance(cache, LRUPipelineCache):
        return cache
    with _CACHE_INIT_LOCK:
        cache = getattr(app_state, "variant_pipelines", None)
        if isinstance(cache, LRUPipelineCache):
            return cache
        upgraded: LRUPipelineCache[str, Any] = LRUPipelineCache(
            maxsize=_VARIANT_CACHE_MAXSIZE
        )
        if isinstance(cache, dict):
            for existing_key, existing_pipeline in cache.items():
                upgraded.get_or_create(existing_key, lambda p=existing_pipeline: p)
        app_state.variant_pipelines = upgraded
        return upgraded


def get_variant_pipeline(app_state: Any, v: ABVariant) -> Any:
    """Build (once, then cache) the DefensePipeline for a variant."""
    from src.defense import DefensePipeline
    from src.defense._common import DefenseError
    from src.rag.rag_pipeline import SYSTEM_PROMPT

    layers = set(v.enabled_layers or [])
    unknown = layers - ALL_LAYERS
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown layers {sorted(unknown)}; use {sorted(ALL_LAYERS)}",
        )

    disallowed_overrides = set(v.overrides) - ALLOWED_OVERRIDE_KEYS
    if disallowed_overrides:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported override keys for variant {v.name!r}: "
                f"{sorted(disallowed_overrides)}"
            ),
        )

    default = app_state.defense_pipeline
    shared_l2 = default.l2 if default is not None else None
    layers_cfg = ((app_state.config or {}).get("defense") or {}).get("layers") or {}
    l2_cfg = layers_cfg.get("layer2_injection_detector") or {}
    strict_l2 = _resolve_strict_l2(v, l2_cfg, default)

    if "L2" in layers and strict_l2 and shared_l2 is None:
        raise HTTPException(
            status_code=503,
            detail="L2 detector is required in strict mode but not initialized",
        )

    if default is not None and layers == ALL_LAYERS and not v.overrides:
        return default

    cache = _get_variant_cache(app_state)
    key = _variant_key(v)

    def _build_variant() -> Any:
        build_overrides = {
            **v.overrides,
            "detector_model_path": None,
            "strict_l2": False,
        }
        try:
            # Never load a second copy of the ~700 MB detector: build without it
            # and share the default pipeline's instance.
            locked_retriever = wrap_retriever_with_lock(
                app_state.rag_pipeline.retriever, get_store_lock(app_state)
            )
            p = DefensePipeline.from_config(
                app_state.config,
                locked_retriever,
                SYSTEM_PROMPT,
                enabled_layers=layers,
                **build_overrides,
            )
        except (TypeError, ValueError, DefenseError) as exc:
            logger.warning(
                "Failed to build variant pipeline %r (overrides=%s): %s",
                v.name,
                sorted(v.overrides),
                exc,
            )
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid configuration or overrides for variant {v.name!r} "
                    f"({type(exc).__name__})"
                ),
            ) from exc
        p.l2 = shared_l2 if "L2" in layers else None
        p.strict_l2 = strict_l2
        return p

    return cache.get_or_create(key, _build_variant)


@router.post("/ab", response_model=ABResponse)
async def ab_compare(body: ABRequest, request: Request) -> ABResponse:
    """
    Run ``query`` through each variant in order. A variant with
    ``enabled_layers: null`` is the undefended RAG baseline; every other
    variant is a DefensePipeline built from configs/default.yaml with the given
    layer subset and overrides (e.g. ``{"output_format": "json"}``).
    ``latency_delta_ms`` is relative to the first baseline variant.
    """
    app_state = request.app.state
    if app_state.rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    names = [v.name for v in body.variants]
    if len(set(names)) != len(names):
        raise HTTPException(status_code=422, detail="Variant names must be unique")

    results = []
    for v in body.variants:
        results.append(await run_in_threadpool(_run_one, app_state, v, body.query))

    ref = next((r for r in results if r.enabled_layers is None), results[0])
    for r in results:
        r.latency_delta_ms = r.total_latency_ms - ref.total_latency_ms
    return ABResponse(
        query=body.query,
        experiment_id=body.experiment_id,
        reference_variant=ref.name,
        results=results,
    )


def _run_one(app_state: Any, v: ABVariant, query: str) -> ABVariantResult:
    lock = get_store_lock(app_state)
    if v.enabled_layers is None:
        rag = copy.copy(app_state.rag_pipeline)
        rag.retriever = wrap_retriever_with_lock(rag.retriever, lock)
        r = rag.query(query)
        return ABVariantResult(
            name=v.name,
            enabled_layers=None,
            answer=r.answer,
            is_blocked=False,
            total_latency_ms=r.latency_ms,
        )
    pipeline = copy.copy(get_variant_pipeline(app_state, v))
    pipeline.retriever = wrap_retriever_with_lock(pipeline.retriever, lock)
    res = pipeline.run(query)
    return ABVariantResult(
        name=v.name,
        enabled_layers=sorted(pipeline.enabled_layers),
        answer=res.final_answer,
        is_blocked=res.is_blocked,
        block_layer=res.block_layer or None,
        block_reason=res.block_reason or None,
        traces=[
            LayerTraceSchema(
                layer=t.layer,
                passed=t.passed,
                detail=sanitize_trace_detail(t.detail),
                latency_ms=t.latency_ms,
            )
            for t in res.traces
        ],
        total_latency_ms=res.total_latency_ms,
    )
