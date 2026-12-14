"""FastAPI application entry point."""

import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import documents, evaluation, experiment, rag
from api.runtime import (
    DEFAULT_RUNTIME_STORE_DIR,
    EvalJobStore,
    LRUPipelineCache,
    prepare_runtime_store,
    remove_directory,
)
from api.schemas.response import HealthResponse
from src.utils import get_logger, load_config, load_env

logger = get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize RAG and defense pipelines on startup."""
    load_env()
    config = load_config("configs/default.yaml")

    store_path = config["rag"]["vector_store_path"]
    baseline_store_path = Path(store_path)
    explicit_runtime_store = (
        os.getenv("API_RUNTIME_STORE_PATH") or ""
    ).strip() or config["rag"].get("runtime_vector_store_path")
    pytest_offline_skip: bool = bool(
        os.getenv("PYTEST_CURRENT_TEST") and not explicit_runtime_store
    )
    runtime_store_path: Path | None = (
        None
        if pytest_offline_skip
        else Path(explicit_runtime_store or DEFAULT_RUNTIME_STORE_DIR)
    )
    llm_provider = config["llm"]["provider"]
    llm_model = config["llm"]["model"]

    app.state.config = config
    app.state.rag_pipeline = None
    app.state.defense_pipeline = None
    app.state.store_lock = threading.RLock()
    app.state.baseline_store_path = baseline_store_path
    app.state.runtime_store_path = runtime_store_path
    app.state.variant_pipelines = LRUPipelineCache(maxsize=16)
    app.state.eval_jobs = EvalJobStore()

    runtime_store_prepared: bool = False
    try:
        if pytest_offline_skip:
            logger.info(
                "Pytest offline mode without explicit runtime vector store path; "
                "skipping default runtime store clone and real pipeline initialization."
            )
        elif runtime_store_path is not None and os.path.exists(store_path):
            from src.rag import RAGPipeline

            prepare_runtime_store(baseline_store_path, runtime_store_path)
            runtime_store_prepared = True
            app.state.rag_pipeline = RAGPipeline(
                store_path=str(runtime_store_path),
                llm_provider=llm_provider,
                llm_model=llm_model,
                temperature=config["llm"].get("temperature", 0.0),
                top_k=config["rag"]["top_k"],
                embedding_model=config["rag"].get(
                    "embedding_model", "text-embedding-3-small"
                ),
                max_tokens=config["llm"].get("max_tokens", 1024),
                allowed_roots=(runtime_store_path,),
            )
            logger.info(
                f"RAG pipeline initialized from runtime store at {runtime_store_path}."
            )

            if config["defense"]["enabled"]:
                from src.defense import DefensePipeline
                from src.rag.rag_pipeline import SYSTEM_PROMPT

                # Build straight from configs/default.yaml — same helper every
                # Experience_* script and run_evaluation.py use, so the API demo
                # never drifts from the layer parameters (blacklist path, L2
                # threshold, use_llm_audit, use_llama_guard, ...) the rest of the
                # framework is measured with.
                app.state.defense_pipeline = DefensePipeline.from_config(
                    config,
                    app.state.rag_pipeline.retriever,
                    SYSTEM_PROMPT,
                )
                l2_active = app.state.defense_pipeline.l2 is not None
                logger.info(
                    f"Defense pipeline initialized (L2 detector: {'on' if l2_active else 'off — no checkpoint'})."
                )
        else:
            logger.warning(
                f"Vector store not found at {store_path}. "
                "Run scripts/setup_vector_store.py first."
            )

        yield
    finally:
        app.state.rag_pipeline = None
        app.state.defense_pipeline = None
        if runtime_store_prepared and runtime_store_path is not None:
            try:
                remove_directory(runtime_store_path)
            except OSError as exc:
                logger.warning(
                    f"Failed to clean up runtime vector store at {runtime_store_path}: {exc}"
                )
        logger.info("Shutting down.")


app = FastAPI(
    title="Prompt Injection Attack & Defense Framework",
    description="RAG-based Prompt Injection research platform",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(rag.router)
app.include_router(evaluation.router)
app.include_router(documents.router)
app.include_router(experiment.router)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    pipeline = app.state.defense_pipeline
    return HealthResponse(
        status="ok",
        version="0.1.0",
        defense_enabled=pipeline is not None,
        l2_detector_active=bool(pipeline and pipeline.l2 is not None),
    )
