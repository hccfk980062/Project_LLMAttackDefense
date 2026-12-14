"""Offline unit tests for FAISS vector store management."""

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
import pytest

from src.rag import rag_pipeline, vector_store
from src.rag.rag_pipeline import RAGPipeline
from src.rag.vector_store import (
    STORE_META_FILENAME,
    add_documents,
    build_vector_store,
    load_vector_store,
)

FAKE_EMBEDDING_DIM = 16


@pytest.fixture
def sample_documents() -> list[Document]:
    """Provide minimal in-memory documents for FAISS index tests."""
    return [
        Document(page_content="RAG security defense overview.", metadata={"id": 1}),
        Document(
            page_content="Prompt injection mitigation layers.", metadata={"id": 2}
        ),
    ]


@pytest.fixture
def mock_openai_embeddings(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Monkeypatch OpenAIEmbeddings with offline FakeEmbeddings."""
    mock_cls = MagicMock(
        side_effect=lambda *args, **kwargs: FakeEmbeddings(size=FAKE_EMBEDDING_DIM)
    )
    monkeypatch.setattr(vector_store, "OpenAIEmbeddings", mock_cls)
    return mock_cls


def _build_persisted_store(
    store_dir: Path,
    documents: list[Document],
    embedding_model: str = "text-embedding-3-small",
) -> Path:
    """Build and persist a FAISS store inside the provided temporary directory."""
    build_vector_store(
        documents,
        embedding_model=embedding_model,
        save_path=store_dir,
    )
    return store_dir


def test_build_vector_store_empty_documents_raises(
    mock_openai_embeddings: MagicMock,
) -> None:
    """build_vector_store([]) must reject empty input before calling embeddings."""
    with pytest.raises(ValueError, match="empty documents"):
        build_vector_store([])

    mock_openai_embeddings.assert_not_called()


def test_add_documents_empty_documents_raises(
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
) -> None:
    """add_documents(store, []) must raise ValueError."""
    store = build_vector_store(sample_documents)

    with pytest.raises(ValueError, match="empty documents"):
        add_documents(store, [])


def test_build_vector_store_writes_meta_json(
    tmp_path: Path,
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
) -> None:
    """build_vector_store with save_path persists meta.json with model and dimension."""
    save_dir = tmp_path / "allowed" / "store"
    model_name = "text-embedding-3-small"

    store = build_vector_store(
        sample_documents,
        embedding_model=model_name,
        save_path=save_dir,
    )

    meta_path = save_dir / STORE_META_FILENAME
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta == {
        "embedding_model": model_name,
        "dimension": FAKE_EMBEDDING_DIM,
    }
    assert store.index.d == FAKE_EMBEDDING_DIM
    mock_openai_embeddings.assert_called_once_with(model=model_name)


def test_load_vector_store_outside_allowed_roots_raises(
    tmp_path: Path,
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
) -> None:
    """Loading a store outside allowed_roots (including '..' traversal) raises ValueError."""
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    outside_store = _build_persisted_store(tmp_path / "outside", sample_documents)
    mock_openai_embeddings.reset_mock()

    with pytest.raises(ValueError, match="not inside allowed roots"):
        load_vector_store(outside_store, allowed_roots=[allowed_root])

    traversal_path = allowed_root / ".." / "outside"
    with pytest.raises(ValueError, match="not inside allowed roots"):
        load_vector_store(traversal_path, allowed_roots=[allowed_root])

    mock_openai_embeddings.assert_not_called()


@pytest.mark.parametrize(
    "symlink_target_name",
    [None, "index.faiss", "index.pkl", STORE_META_FILENAME],
)
def test_load_vector_store_rejects_symlinks(
    tmp_path: Path,
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    symlink_target_name: str | None,
) -> None:
    """Loading must reject symlinks on the store directory or its required/meta files."""
    allowed_root = (tmp_path / "allowed").resolve()
    store_dir = _build_persisted_store(allowed_root / "store", sample_documents)
    mock_openai_embeddings.reset_mock()

    target = (
        store_dir if symlink_target_name is None else store_dir / symlink_target_name
    )
    original_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self == target:
            return True
        return original_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)

    with pytest.raises(ValueError, match="must not be a symlink"):
        load_vector_store(
            store_dir,
            embedding_model="text-embedding-3-small",
            allowed_roots=[allowed_root],
        )

    mock_openai_embeddings.assert_not_called()


def test_load_vector_store_missing_directory_raises_before_embeddings(
    tmp_path: Path,
    mock_openai_embeddings: MagicMock,
) -> None:
    """Missing store directory raises FileNotFoundError before OpenAIEmbeddings is called."""
    allowed_root = tmp_path / "allowed"
    missing_dir = allowed_root / "nonexistent"

    with pytest.raises(FileNotFoundError, match="directory not found"):
        load_vector_store(missing_dir, allowed_roots=[allowed_root])

    mock_openai_embeddings.assert_not_called()


@pytest.mark.parametrize("missing_filename", ["index.faiss", "index.pkl"])
def test_load_vector_store_missing_required_file_raises_before_embeddings(
    tmp_path: Path,
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
    missing_filename: str,
) -> None:
    """Missing index.faiss or index.pkl raises FileNotFoundError before OpenAIEmbeddings."""
    allowed_root = tmp_path / "allowed"
    store_dir = _build_persisted_store(allowed_root / "store", sample_documents)
    (store_dir / missing_filename).unlink()
    mock_openai_embeddings.reset_mock()

    with pytest.raises(FileNotFoundError, match=missing_filename):
        load_vector_store(store_dir, allowed_roots=[allowed_root])

    mock_openai_embeddings.assert_not_called()


@pytest.mark.parametrize("corrupted_filename", ["index.faiss", "index.pkl"])
def test_load_vector_store_corrupted_files_raise_runtime_error(
    tmp_path: Path,
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
    corrupted_filename: str,
) -> None:
    """Corrupted index.faiss or index.pkl raises RuntimeError instead of empty store."""
    allowed_root = tmp_path / "allowed"
    store_dir = _build_persisted_store(allowed_root / "store", sample_documents)
    (store_dir / corrupted_filename).write_bytes(b"corrupted-garbage-bytes")

    with pytest.raises(RuntimeError, match="Failed to load FAISS vector store"):
        load_vector_store(store_dir, allowed_roots=[allowed_root])


def test_load_vector_store_roundtrip_success(
    tmp_path: Path,
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
) -> None:
    """Persisting and loading with matching model and allowed root succeeds."""
    allowed_root = tmp_path / "allowed"
    model_name = "text-embedding-3-small"
    store_dir = _build_persisted_store(
        allowed_root / "store",
        sample_documents,
        embedding_model=model_name,
    )

    loaded = load_vector_store(
        store_dir,
        embedding_model=model_name,
        allowed_roots=[allowed_root],
        require_meta=True,
    )

    assert loaded.index.d == FAKE_EMBEDDING_DIM
    assert loaded.index.ntotal == len(sample_documents)
    results = loaded.similarity_search("RAG security", k=1)
    assert len(results) == 1


def test_load_vector_store_model_mismatch_raises(
    tmp_path: Path,
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
) -> None:
    """Loading with a different embedding_model than meta.json raises ValueError."""
    allowed_root = tmp_path / "allowed"
    store_dir = _build_persisted_store(
        allowed_root / "store",
        sample_documents,
        embedding_model="text-embedding-3-small",
    )

    with pytest.raises(ValueError, match="embedding model mismatch"):
        load_vector_store(
            store_dir,
            embedding_model="text-embedding-3-large",
            allowed_roots=[allowed_root],
        )


def test_load_vector_store_meta_dimension_mismatch_raises(
    tmp_path: Path,
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
) -> None:
    """Mismatched dimension between meta.json and store.index.d raises ValueError."""
    allowed_root = tmp_path / "allowed"
    model_name = "text-embedding-3-small"
    store_dir = _build_persisted_store(
        allowed_root / "store",
        sample_documents,
        embedding_model=model_name,
    )
    meta_path = store_dir / STORE_META_FILENAME
    meta_path.write_text(
        json.dumps({"embedding_model": model_name, "dimension": 999}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dimension mismatch"):
        load_vector_store(
            store_dir,
            embedding_model=model_name,
            allowed_roots=[allowed_root],
        )


def test_load_vector_store_legacy_missing_meta_require_meta_true_raises(
    tmp_path: Path,
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
) -> None:
    """Legacy store without meta.json raises FileNotFoundError when require_meta=True."""
    allowed_root = tmp_path / "allowed"
    store_dir = _build_persisted_store(allowed_root / "store", sample_documents)
    (store_dir / STORE_META_FILENAME).unlink()

    with pytest.raises(FileNotFoundError, match="metadata file not found"):
        load_vector_store(
            store_dir,
            embedding_model="text-embedding-3-small",
            allowed_roots=[allowed_root],
            require_meta=True,
        )


def test_load_vector_store_legacy_known_model_dimension_mismatch_raises(
    tmp_path: Path,
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
) -> None:
    """Legacy 16-d store loaded with text-embedding-3-small (1536-d) raises ValueError."""
    allowed_root = tmp_path / "allowed"
    store_dir = _build_persisted_store(allowed_root / "store", sample_documents)
    (store_dir / STORE_META_FILENAME).unlink()

    with pytest.raises(ValueError, match="expects 1536, index has 16"):
        load_vector_store(
            store_dir,
            embedding_model="text-embedding-3-small",
            allowed_roots=[allowed_root],
            require_meta=False,
        )


def test_load_vector_store_legacy_unknown_model_loads_with_warning(
    tmp_path: Path,
    sample_documents: list[Document],
    mock_openai_embeddings: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Legacy store loaded with unknown custom model succeeds and emits a warning."""
    allowed_root = tmp_path / "allowed"
    store_dir = _build_persisted_store(allowed_root / "store", sample_documents)
    (store_dir / STORE_META_FILENAME).unlink()

    with caplog.at_level(logging.WARNING, logger="src.rag.vector_store"):
        loaded = load_vector_store(
            store_dir,
            embedding_model="custom-offline-embedding-v1",
            allowed_roots=[allowed_root],
            require_meta=False,
        )

    assert loaded.index.d == FAKE_EMBEDDING_DIM
    assert loaded.index.ntotal == len(sample_documents)
    assert any(
        "metadata file" in record.getMessage() and "not found" in record.getMessage()
        for record in caplog.records
    )


def test_rag_pipeline_forwards_allowed_roots_to_load_vector_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RAGPipeline must forward explicit allowed_roots to load_vector_store."""
    custom_root = tmp_path / "custom_runtime"
    store_path = custom_root / "faiss_index"
    fake_store = MagicMock()
    fake_llm = MagicMock()
    mock_load_vector_store = MagicMock(return_value=fake_store)
    mock_chat_openai = MagicMock(return_value=fake_llm)

    monkeypatch.setattr(rag_pipeline, "load_vector_store", mock_load_vector_store)
    monkeypatch.setattr(rag_pipeline, "ChatOpenAI", mock_chat_openai)

    pipeline = RAGPipeline(
        store_path=store_path,
        embedding_model="text-embedding-3-small",
        allowed_roots=(custom_root,),
    )

    mock_load_vector_store.assert_called_once_with(
        store_path,
        "text-embedding-3-small",
        allowed_roots=(custom_root,),
    )
    mock_chat_openai.assert_called_once_with(model="gpt-4o-mini", temperature=0.0)
    assert pipeline.retriever.store is fake_store
    assert pipeline.llm is fake_llm


def test_rag_pipeline_defaults_allowed_roots_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RAGPipeline must default allowed_roots to None when omitted."""
    store_path = "data/processed/faiss_index"
    fake_store = MagicMock()
    fake_llm = MagicMock()
    mock_load_vector_store = MagicMock(return_value=fake_store)
    mock_chat_openai = MagicMock(return_value=fake_llm)

    monkeypatch.setattr(rag_pipeline, "load_vector_store", mock_load_vector_store)
    monkeypatch.setattr(rag_pipeline, "ChatOpenAI", mock_chat_openai)

    pipeline = RAGPipeline(store_path=store_path)

    mock_load_vector_store.assert_called_once_with(
        store_path,
        "text-embedding-3-small",
        allowed_roots=None,
    )
    mock_chat_openai.assert_called_once_with(model="gpt-4o-mini", temperature=0.0)
    assert pipeline.retriever.store is fake_store
    assert pipeline.llm is fake_llm
