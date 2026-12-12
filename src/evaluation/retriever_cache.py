"""Retriever caching and pre-warming helpers for deterministic evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


class CachedRetriever:
    """Wraps a Retriever and caches the first retrieve(query) result per query.

    Ensures baseline, defended, and ablation configurations on the same store
    receive bit-identical top-k documents (eliminating OpenAI embedding
    non-determinism across repeated calls). Maintains ``last`` for drop-in
    compatibility with ``RecordingRetriever``.
    """

    def __init__(self, base: Any) -> None:
        self.base = base
        self._cache: dict[str, list[Any]] = {}
        self.last: list[Any] = []

    def retrieve(self, query: str) -> list[Any]:
        if query not in self._cache:
            self._cache[query] = list(self.base.retrieve(query))
        docs = list(self._cache[query])
        self.last = list(docs)
        return docs

    def clear_cache(self) -> None:
        self._cache.clear()
        self.last = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)


def _unwrap_cached_retriever(retriever: Any) -> Any:
    """Unwrap outer wrappers (e.g. PoisoningRetriever) when wrapping a CachedRetriever.

    Pre-warming the inner ``CachedRetriever`` directly guarantees that no active
    indirect-injection scenario can pollute the cached clean top-k documents.
    """
    if isinstance(retriever, CachedRetriever):
        return retriever
    current = retriever
    for _ in range(8):
        base = getattr(current, "base", None)
        if base is None or base is current:
            break
        if isinstance(base, CachedRetriever):
            return base
        current = base
    return retriever


def warm_retriever_cache(
    retrievers: Any,
    queries: Iterable[str | tuple[Any, ...]],
) -> None:
    """Pre-warm retriever cache(s) across ``queries`` before timed evaluation loops.

    Args:
        retrievers: A single retriever object (with ``.retrieve``), a mapping of
            retrievers (iterates ``.values()``), or an iterable of retrievers.
        queries: Iterable of query strings or tuples whose first element is the
            query string (e.g. ``(query, doc_tag)``).
    """
    if retrievers is None:
        return

    if callable(getattr(retrievers, "retrieve", None)):
        targets: list[Any] = [retrievers]
    elif isinstance(retrievers, Mapping):
        targets = list(retrievers.values())
    elif isinstance(retrievers, Iterable) and not isinstance(retrievers, (str, bytes)):
        targets = list(retrievers)
    else:
        raise TypeError(
            "retrievers must be a retriever, a dict/mapping of retrievers, "
            f"or an iterable of retrievers; got {type(retrievers).__name__}"
        )

    normalized_queries: list[str] = [
        item if isinstance(item, str) else item[0] for item in queries
    ]

    for retriever in targets:
        if retriever is None:
            continue
        target = _unwrap_cached_retriever(retriever)
        if not callable(getattr(target, "retrieve", None)):
            continue
        for query in normalized_queries:
            target.retrieve(query)
        if isinstance(target, CachedRetriever) or hasattr(target, "last"):
            target.last = []


__all__ = ["CachedRetriever", "warm_retriever_cache"]
