"""FAISS vector store management."""

from collections.abc import Sequence
import json
import logging
from pathlib import Path
import pickle
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)

DEFAULT_ALLOWED_STORE_ROOTS: tuple[Path, ...] = (
    Path("data/processed"),
    Path("data/runtime"),
)

_REQUIRED_STORE_FILES: tuple[str, ...] = ("index.faiss", "index.pkl")

STORE_META_FILENAME: str = "meta.json"

KNOWN_EMBEDDING_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


def _write_store_meta(save_dir: Path, embedding_model: str, dimension: int) -> None:
    """Persist embedding model and index dimension metadata alongside FAISS files."""
    meta_path = save_dir / STORE_META_FILENAME
    payload = {
        "embedding_model": embedding_model,
        "dimension": int(dimension),
    }
    meta_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _validate_store_meta(
    store_dir: Path,
    store: FAISS,
    embedding_model: str,
    *,
    require_meta: bool = False,
) -> None:
    """Validate optional or required store metadata against the loaded FAISS index."""
    meta_path = store_dir / STORE_META_FILENAME
    if meta_path.is_symlink():
        raise ValueError(
            f"FAISS vector store metadata file must not be a symlink: {meta_path}"
        )

    actual_dimension = store.index.d

    if meta_path.exists():
        if not meta_path.is_file():
            raise RuntimeError(
                f"FAISS vector store metadata path is not a file: {meta_path}"
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Failed to parse FAISS vector store metadata at {meta_path}: {exc}"
            ) from exc

        if (
            not isinstance(meta, dict)
            or not isinstance(meta.get("embedding_model"), str)
            or isinstance(meta.get("dimension"), bool)
            or not isinstance(meta.get("dimension"), int)
        ):
            raise RuntimeError(
                f"Invalid FAISS vector store metadata format at {meta_path}: "
                "expected 'embedding_model' (str) and 'dimension' (int)"
            )

        meta_model = meta["embedding_model"]
        meta_dimension = meta["dimension"]

        if meta_model != embedding_model:
            raise ValueError(
                f"FAISS vector store embedding model mismatch at {store_dir}: "
                f"expected '{embedding_model}', found '{meta_model}'"
            )
        if meta_dimension != actual_dimension:
            raise ValueError(
                f"FAISS vector store dimension mismatch at {store_dir}: "
                f"meta.json declares {meta_dimension}, index has {actual_dimension}"
            )
        return

    if require_meta:
        raise FileNotFoundError(
            f"Required FAISS vector store metadata file not found: {meta_path}"
        )

    logger.warning(
        "FAISS vector store metadata file %s not found; skipping model verification",
        meta_path,
    )
    expected_dimension = KNOWN_EMBEDDING_DIMENSIONS.get(embedding_model)
    if expected_dimension is not None and actual_dimension != expected_dimension:
        raise ValueError(
            f"FAISS vector store dimension mismatch at {store_dir}: "
            f"model '{embedding_model}' expects {expected_dimension}, "
            f"index has {actual_dimension}"
        )


def _validate_store_path(
    store_path: str | Path,
    allowed_roots: Sequence[str | Path] | None = None,
) -> Path:
    """Validate that ``store_path`` is not a symlink and lives under an allowed root."""
    raw_path = Path(store_path)
    if raw_path.is_symlink():
        raise ValueError(f"FAISS vector store path must not be a symlink: {raw_path}")

    resolved = raw_path.resolve()
    roots = DEFAULT_ALLOWED_STORE_ROOTS if allowed_roots is None else allowed_roots
    resolved_roots = tuple(Path(root).resolve() for root in roots)

    if not any(resolved.is_relative_to(root) for root in resolved_roots):
        allowed_display = ", ".join(str(root) for root in resolved_roots)
        raise ValueError(
            f"FAISS vector store path {resolved} is not inside allowed roots: "
            f"[{allowed_display}]"
        )

    return resolved


def build_vector_store(
    documents: List[Document],
    embedding_model: str = "text-embedding-3-small",
    save_path: str | Path | None = None,
) -> FAISS:
    """Build FAISS index from documents and optionally persist it."""
    if not documents:
        raise ValueError("Cannot build vector store from empty documents")

    embeddings = OpenAIEmbeddings(model=embedding_model)
    store = FAISS.from_documents(documents, embeddings)

    if save_path:
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        store.save_local(str(save_path))
        _write_store_meta(save_dir, embedding_model, store.index.d)

    return store


def load_vector_store(
    store_path: str | Path,
    embedding_model: str = "text-embedding-3-small",
    *,
    allowed_roots: Sequence[str | Path] | None = None,
    require_meta: bool = False,
) -> FAISS:
    """Load a persisted FAISS index after path-whitelist and integrity pre-checks."""
    resolved_path = _validate_store_path(store_path, allowed_roots)

    if not resolved_path.exists() or not resolved_path.is_dir():
        raise FileNotFoundError(
            f"FAISS vector store directory not found: {resolved_path}"
        )

    for filename in _REQUIRED_STORE_FILES:
        artifact = resolved_path / filename
        if artifact.is_symlink():
            raise ValueError(
                f"FAISS vector store file must not be a symlink: {artifact}"
            )
        if not artifact.exists() or not artifact.is_file():
            raise FileNotFoundError(
                f"Required FAISS vector store file not found: {artifact}"
            )

    meta_path = resolved_path / STORE_META_FILENAME
    if meta_path.is_symlink():
        raise ValueError(
            f"FAISS vector store metadata file must not be a symlink: {meta_path}"
        )

    embeddings = OpenAIEmbeddings(model=embedding_model)
    try:
        store = FAISS.load_local(
            str(resolved_path),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except (
        RuntimeError,
        EOFError,
        pickle.UnpicklingError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        IndexError,
    ) as exc:
        raise RuntimeError(
            f"Failed to load FAISS vector store at {resolved_path}: {exc}"
        ) from exc

    _validate_store_meta(
        resolved_path,
        store,
        embedding_model,
        require_meta=require_meta,
    )
    return store


def add_documents(
    store: FAISS,
    documents: List[Document],
    save_path: str | Path | None = None,
) -> FAISS:
    """Add new documents to an existing store."""
    if not documents:
        raise ValueError("Cannot add empty documents to vector store")

    store.add_documents(documents)
    if save_path:
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        store.save_local(str(save_path))
        embeddings = getattr(store, "embeddings", None)
        embedding_model = getattr(embeddings, "model", None)
        index = getattr(store, "index", None)
        dimension = getattr(index, "d", None)
        if (
            isinstance(embedding_model, str)
            and embedding_model
            and dimension is not None
        ):
            _write_store_meta(save_dir, embedding_model, dimension)
    return store
