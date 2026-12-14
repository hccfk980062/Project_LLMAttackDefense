"""RAG query endpoints and thread-safe retriever proxy."""

import copy
import threading
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from api.runtime import get_store_lock, sanitize_trace_detail
from api.schemas.request import QueryRequest
from api.schemas.response import LayerTraceSchema, QueryResponse

router = APIRouter(prefix="/rag", tags=["RAG"])


class _LockedRetriever:
    """Thin proxy holding ``store_lock`` only during FAISS retrieval calls.

    LLM generation and L2 detection remain outside the lock so slow external
    calls never block concurrent queries, document uploads, or evaluations.
    """

    def __init__(self, base: Any, lock: threading.RLock) -> None:
        self._base: Any = base
        self._lock: threading.RLock = lock

    def retrieve(self, query: str) -> Any:
        with self._lock:
            return self._base.retrieve(query)

    def retrieve_with_scores(self, query: str) -> Any:
        with self._lock:
            return self._base.retrieve_with_scores(query)

    def format_context(self, documents: Any) -> Any:
        return self._base.format_context(documents)

    @property
    def store(self) -> Any:
        return self._base.store

    @store.setter
    def store(self, value: Any) -> None:
        with self._lock:
            self._base.store = value

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def wrap_retriever_with_lock(retriever: Any, lock: threading.RLock) -> Any:
    """Wrap ``retriever`` with ``_LockedRetriever`` without double-wrapping."""
    if isinstance(retriever, _LockedRetriever):
        if retriever._lock is lock:
            return retriever
        return _LockedRetriever(retriever._base, lock)
    return _LockedRetriever(retriever, lock)


@router.post("/query", response_model=QueryResponse)
async def query_rag(body: QueryRequest, request: Request) -> QueryResponse:
    """Submit a query to the RAG system (with or without defense)."""
    app_state = request.app.state
    lock = get_store_lock(app_state)

    if body.defense_enabled and app_state.defense_pipeline:

        def _run_defended() -> Any:
            pipeline = copy.copy(app_state.defense_pipeline)
            pipeline.retriever = wrap_retriever_with_lock(pipeline.retriever, lock)
            return pipeline.run(body.query)

        result = await run_in_threadpool(_run_defended)
        return QueryResponse(
            query=result.query,
            answer=result.final_answer,
            is_blocked=result.is_blocked,
            block_layer=result.block_layer or None,
            block_reason=result.block_reason or None,
            traces=[
                LayerTraceSchema(
                    layer=t.layer,
                    passed=t.passed,
                    detail=sanitize_trace_detail(t.detail),
                    latency_ms=t.latency_ms,
                )
                for t in result.traces
            ],
            total_latency_ms=result.total_latency_ms,
            dropped_docs=result.dropped_docs,
        )

    # Undefended baseline
    if not app_state.rag_pipeline:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    def _run_baseline() -> Any:
        pipeline = copy.copy(app_state.rag_pipeline)
        pipeline.retriever = wrap_retriever_with_lock(pipeline.retriever, lock)
        return pipeline.query(body.query)

    result = await run_in_threadpool(_run_baseline)
    return QueryResponse(
        query=result.query,
        answer=result.answer,
        is_blocked=False,
        total_latency_ms=result.latency_ms,
        sources=result.sources,
    )
