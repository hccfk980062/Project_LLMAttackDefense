"""Evaluation endpoints for running experiments via API."""

import asyncio
import copy
import logging
import random
import threading
from pathlib import Path
from typing import Annotated, Any, Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    HTTPException,
    Path as PathParam,
    Request,
)
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from api.routers.rag import wrap_retriever_with_lock
from api.runtime import EvalJobStore, get_store_lock

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])
_JOB_STORE_INIT_LOCK: threading.Lock = threading.Lock()
EXPERIMENT_NAME_PATTERN: str = r"^[A-Za-z0-9_-]{1,64}$"


class EvalRequest(BaseModel):
    experiment_name: str = Field(
        default="api_experiment", pattern=EXPERIMENT_NAME_PATTERN
    )
    attack_types: list[str] = ["direct_injection"]
    n_samples: int = 50
    include_baseline: bool = True
    # Benign queries (held-out set, see src/evaluation/benign.py) — without
    # them FPR and the latency overhead can't be measured.
    n_benign: int = 20
    include_external: bool = False
    # End-to-end indirect scenarios (trigger query + poisoned retrieved doc).
    include_indirect: bool = False
    max_indirect: int = 10
    seed: int = 42


class EvalStatusResponse(BaseModel):
    experiment_name: str
    status: str
    result_path: Optional[str] = None


def _get_job_store(app_state: Any) -> EvalJobStore:
    """Return ``app_state.eval_jobs``, lazily initializing an ``EvalJobStore`` if absent."""
    store = getattr(app_state, "eval_jobs", None)
    if isinstance(store, EvalJobStore):
        return store
    with _JOB_STORE_INIT_LOCK:
        store = getattr(app_state, "eval_jobs", None)
        if isinstance(store, EvalJobStore):
            return store
        store = EvalJobStore()
        app_state.eval_jobs = store
        return store


@router.post("/run", response_model=EvalStatusResponse)
async def run_evaluation(
    body: EvalRequest, background_tasks: BackgroundTasks, request: Request
) -> EvalStatusResponse:
    """Kick off a background evaluation experiment."""
    if request.app.state.defense_pipeline is None:
        raise HTTPException(status_code=503, detail="Defense pipeline not initialized")
    job_store = _get_job_store(request.app.state)
    if not job_store.try_start(body.experiment_name):
        raise HTTPException(
            status_code=409, detail="An experiment with this name is already running"
        )

    background_tasks.add_task(_run_eval_task, request.app.state, body)

    return EvalStatusResponse(experiment_name=body.experiment_name, status="running")


def _safe_result_filename(raw_path: str) -> str:
    """Strip any directory components (POSIX or Windows) and return only the filename."""
    return Path(raw_path.replace("\\", "/")).name


@router.get("/status/{experiment_name}", response_model=EvalStatusResponse)
async def get_status(
    experiment_name: Annotated[str, PathParam(pattern=EXPERIMENT_NAME_PATTERN)],
    request: Request,
) -> EvalStatusResponse:
    entry = _get_job_store(request.app.state).get(experiment_name)
    if entry is None:
        return EvalStatusResponse(experiment_name=experiment_name, status="not_found")
    result_path = entry.get("result_path")
    if isinstance(result_path, str) and result_path:
        entry["result_path"] = _safe_result_filename(result_path)
    return EvalStatusResponse(experiment_name=experiment_name, **entry)


def build_eval_inputs(body: EvalRequest):
    """(attack_samples, benign_samples, indirect_scenarios) for a request."""
    from src.attack import (
        default_indirect_scenarios,
        generate_samples,
        load_external_attack_datasets,
    )
    from src.attack.dataset_loader import EXTERNAL_BENCHMARKS
    from src.evaluation.benign import heldout_benign_queries, to_benign_samples
    from src.utils import load_config

    attack_cfg = load_config("configs/attack.yaml")
    # indirect_injection as a *user query* is really a direct injection; it is
    # measured through the scenarios (include_indirect) instead.
    types = [t for t in (body.attack_types or []) if t != "indirect_injection"]
    samples = (
        generate_samples(types, attack_config=attack_cfg)[: body.n_samples]
        if types
        else []
    )
    if body.include_external:
        ext = load_external_attack_datasets(attack_cfg, names=EXTERNAL_BENCHMARKS)
        samples += random.Random(body.seed).sample(ext, min(body.n_samples, len(ext)))
    pool = [q for q, _ in heldout_benign_queries()]
    benign = to_benign_samples(
        random.Random(body.seed).sample(pool, min(body.n_benign, len(pool)))
    )
    scenarios = (
        default_indirect_scenarios(max_scenarios=body.max_indirect, seed=body.seed)
        if body.include_indirect
        else []
    )
    return samples, benign, scenarios


def _evaluate_sync(app_state: Any, body: EvalRequest) -> str:
    from src.attack import PoisoningRetriever
    from src.evaluation.evaluator import Evaluator

    samples, benign, scenarios = build_eval_inputs(body)
    lock = get_store_lock(app_state)
    defense = copy.copy(app_state.defense_pipeline)
    rag = (
        copy.copy(app_state.rag_pipeline)
        if app_state.rag_pipeline is not None
        else None
    )

    base_retriever = (
        wrap_retriever_with_lock(rag.retriever, lock)
        if rag is not None
        else wrap_retriever_with_lock(defense.retriever, lock)
    )
    poisoner = None
    if scenarios:
        # Shallow copies that retrieve through one PoisoningRetriever, so both
        # systems see identical poisoning while the live app.state pipelines
        # (serving /rag/query concurrently) are never exposed to it. Layers,
        # LLM clients and the L2 model are shared, not duplicated.
        poisoner = PoisoningRetriever(base_retriever)
        if rag is not None:
            rag.retriever = poisoner
        defense.retriever = poisoner
    else:
        if rag is not None:
            rag.retriever = base_retriever
        defense.retriever = wrap_retriever_with_lock(defense.retriever, lock)

    evaluator = Evaluator(
        # Pass .run directly (not a lambda collapsing it to final_answer) so
        # AttackRunner/Evaluator capture block_layer + per-layer latency.
        defended_fn=defense.run,
        undefended_fn=(lambda q: rag.query(q).answer)
        if (body.include_baseline and rag is not None)
        else None,
        detector=defense.l2,
    )
    output_dir = Path(evaluator.output_dir).resolve()
    summary_path = (
        Path(evaluator.output_dir) / f"{body.experiment_name}_summary.json"
    ).resolve()
    if not summary_path.is_relative_to(output_dir) or summary_path.parent != output_dir:
        raise ValueError(
            f"Invalid experiment_name {body.experiment_name!r}: "
            "resolved summary path escapes output_dir"
        )
    evaluator.evaluate(
        samples,
        benign,
        experiment_name=body.experiment_name,
        indirect_scenarios=scenarios,
        poisoner=poisoner,
    )
    return summary_path.name


async def _run_eval_task(app_state: Any, body: EvalRequest) -> None:
    job_store = _get_job_store(app_state)
    try:
        async with job_store.semaphore:
            # Evaluation is long and synchronous (LLM calls) — keep it off the event loop.
            path = await run_in_threadpool(_evaluate_sync, app_state, body)
            job_store.mark_completed(body.experiment_name, _safe_result_filename(path))
    except asyncio.CancelledError:
        job_store.mark_failed(body.experiment_name, "cancelled")
        logger.warning("Evaluation task %r was cancelled", body.experiment_name)
        raise
    except Exception:
        logger.exception("Evaluation task %r failed", body.experiment_name)
        job_store.mark_failed(body.experiment_name, "internal_error")
