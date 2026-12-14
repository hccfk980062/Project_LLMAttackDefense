"""Knowledge-base document endpoints: upload (with optional L1/L2 pre-ingestion
scan), listing, and runtime index reset."""

from collections import Counter
import logging
from pathlib import Path
import tempfile
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from api.runtime import (
    DEFAULT_RUNTIME_UPLOAD_DIR,
    build_unique_storage_path,
    clear_directory,
    get_store_lock,
    prepare_runtime_store,
    sanitize_filename,
)
from api.schemas.response import (
    ChunkVerdict,
    DocumentListResponse,
    DocumentResetResponse,
    DocumentSource,
    UploadResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])

# Deliberately outside data/raw/documents/ and data/processed/: uploads live
# under the isolated runtime directory so neither raw training data nor the
# baseline vector store are mutated by API uploads.
UPLOAD_DIR: Path = DEFAULT_RUNTIME_UPLOAD_DIR
MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024
MAX_EXTRACTED_CHARS: int = 500_000
MAX_CHUNKS: int = 500
_UPLOAD_READ_CHUNK_BYTES: int = 64 * 1024


def _store(request: Request) -> Any:
    rag = request.app.state.rag_pipeline
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    # The API may wrap the retriever (e.g. PoisoningRetriever); .store falls through.
    return rag.retriever.store


def _runtime_store_path(request: Request) -> Path | None:
    """Resolve the isolated runtime vector store path for persistence.

    Returns ``None`` when ``runtime_store_path`` is not configured on
    ``app.state`` (e.g. when lifespan did not run), restricting updates to
    in-memory state so ``config["rag"]["vector_store_path"]`` is never
    overwritten.
    """
    raw_runtime = getattr(request.app.state, "runtime_store_path", None)
    if raw_runtime is None or (
        isinstance(raw_runtime, str) and not raw_runtime.strip()
    ):
        return None

    target = Path(raw_runtime)
    target_resolved = target.resolve()

    protected_paths: list[Path] = []
    cfg = getattr(request.app.state, "config", None) or {}
    baseline_cfg = cfg.get("rag", {}).get("vector_store_path")
    if baseline_cfg:
        protected_paths.append(Path(baseline_cfg))
    baseline_state = getattr(request.app.state, "baseline_store_path", None)
    if baseline_state is not None:
        protected_paths.append(Path(baseline_state))

    for baseline in protected_paths:
        baseline_resolved = baseline.resolve()
        if (
            target_resolved == baseline_resolved
            or target_resolved.is_relative_to(baseline_resolved)
            or baseline_resolved.is_relative_to(target_resolved)
        ):
            raise HTTPException(
                status_code=500,
                detail="Runtime vector store path must not target or overlap baseline store",
            )
    return target


def scan_chunks(defense: Any, chunks: list[Any]) -> list[ChunkVerdict]:
    """Run the L1 structural scan and (when trained) the L2 sliding-window scan
    over each chunk — the same checks the pipeline applies to retrieved docs,
    used here as a gate *before* a document enters the knowledge base."""
    texts = [c.page_content for c in chunks]
    l2_results = (
        defense.l2.scan_documents(texts, threshold=defense.context_threshold)
        if (defense.l2 and texts)
        else []
    )
    verdicts = []
    for i, text in enumerate(texts):
        by, reasons = [], []
        l1 = defense.l1.scan_context(text)
        if l1.is_blocked:
            by.append("L1")
            reasons.append(f"{l1.reason}: {l1.triggered_pattern[:60]}")
        if l2_results and l2_results[i].is_injection:
            by.append("L2")
            reasons.append(f"injection_detected: p={l2_results[i].confidence:.3f}")
        verdicts.append(
            ChunkVerdict(
                index=i,
                preview=text[:120],
                flagged=bool(by),
                flagged_by=by,
                reasons=reasons,
            )
        )
    return verdicts


async def _read_upload_bounded(file: UploadFile, max_bytes: int) -> bytes:
    """Read upload bytes in bounded chunks, aborting once ``max_bytes`` is exceeded."""
    limit = max_bytes + 1
    buf = bytearray()
    while len(buf) < limit:
        chunk = await file.read(min(_UPLOAD_READ_CHUNK_BYTES, limit - len(buf)))
        if not chunk:
            break
        buf.extend(chunk)
    if len(buf) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"File larger than {max_bytes} bytes"
        )
    return bytes(buf)


def _write_temp_file(data: bytes, suffix: str) -> Path:
    """Persist uploaded bytes into a temporary file off the event loop."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        return Path(tmp.name)


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    scan: bool = Query(True, description="Scan chunks with L1/L2 before ingestion"),
    reject_flagged: bool = Query(
        True, description="Do not ingest chunks the scan flags"
    ),
) -> UploadResponse:
    """Add a .txt/.md/.pdf/.docx file to the knowledge base (FAISS index)."""
    from src.rag.document_loader import SUPPORTED_EXTENSIONS, chunk_documents, load_file
    from src.rag.vector_store import add_documents

    _store(request)
    try:
        safe_name, ext = sanitize_filename(file.filename or "", SUPPORTED_EXTENSIONS)
        saved = build_unique_storage_path(UPLOAD_DIR, safe_name)
    except ValueError as exc:
        msg = str(exc)
        if msg.startswith("Unsupported file extension"):
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type; expected {SUPPORTED_EXTENSIONS}",
            ) from exc
        raise HTTPException(status_code=400, detail=f"Invalid filename: {msg}") from exc

    upload_root = UPLOAD_DIR.resolve()
    saved_resolved = saved.resolve()
    if saved_resolved == upload_root or not saved_resolved.is_relative_to(upload_root):
        raise HTTPException(
            status_code=400,
            detail="Resolved upload path escapes upload directory",
        )

    data = await _read_upload_bounded(file, MAX_UPLOAD_BYTES)
    if not data.strip():
        raise HTTPException(status_code=400, detail="Empty file")

    cfg = request.app.state.config["rag"]
    saved_path = ""
    tmp_path: Path | None = None
    try:
        tmp_path = await run_in_threadpool(_write_temp_file, data, ext)

        try:
            docs = await run_in_threadpool(load_file, tmp_path)
        except Exception as exc:
            logger.warning("Failed to parse uploaded file %r: %s", safe_name, exc)
            raise HTTPException(
                status_code=422, detail="Could not parse uploaded file"
            ) from exc

        total_chars = sum(len(d.page_content) for d in docs)
        if total_chars > MAX_EXTRACTED_CHARS:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Extracted document content exceeds {MAX_EXTRACTED_CHARS} characters"
                ),
            )

        chunks = await run_in_threadpool(
            chunk_documents, docs, cfg["chunk_size"], cfg["chunk_overlap"]
        )
        if len(chunks) > MAX_CHUNKS:
            raise HTTPException(
                status_code=422,
                detail=f"Document produces more than {MAX_CHUNKS} chunks",
            )

        for c in chunks:
            c.metadata["source"] = saved.name
            c.metadata["uploaded"] = True

        defense = request.app.state.defense_pipeline
        verdicts: list[ChunkVerdict] = []
        scanned = bool(scan and defense is not None)
        if scanned:
            verdicts = await run_in_threadpool(scan_chunks, defense, chunks)

        keep = (
            [c for c, v in zip(chunks, verdicts) if not v.flagged]
            if (scanned and reject_flagged)
            else chunks
        )
        if keep:
            save_path = _runtime_store_path(request)
            lock = get_store_lock(request.app.state)

            def _ingest_and_persist() -> str:
                with lock:
                    current_store = _store(request)
                    add_documents(current_store, keep, save_path)
                    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                    saved.write_bytes(data)
                return saved.name

            saved_path = await run_in_threadpool(_ingest_and_persist)
    finally:
        if tmp_path is not None:
            await run_in_threadpool(tmp_path.unlink, missing_ok=True)

    return UploadResponse(
        filename=safe_name,
        saved_path=saved_path,
        n_chunks=len(chunks),
        n_added=len(keep),
        n_rejected=len(chunks) - len(keep),
        scanned=scanned,
        chunks=verdicts,
    )


def _count_files(directory: Path) -> int:
    """Count regular files and symlinks inside ``directory``."""
    if not directory.exists() or not directory.is_dir():
        return 0
    return sum(1 for p in directory.rglob("*") if p.is_file() or p.is_symlink())


@router.post("/reset", response_model=DocumentResetResponse)
async def reset_documents(request: Request) -> DocumentResetResponse:
    """Reset the runtime vector store and uploads back to the baseline index."""
    from src.rag.vector_store import load_vector_store

    rag = getattr(request.app.state, "rag_pipeline", None)
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    raw_baseline = getattr(request.app.state, "baseline_store_path", None)
    if raw_baseline is None or (
        isinstance(raw_baseline, str) and not raw_baseline.strip()
    ):
        raise HTTPException(
            status_code=503, detail="Baseline vector store path not configured"
        )
    baseline_store_path = Path(raw_baseline)

    runtime_store_path = _runtime_store_path(request)
    if runtime_store_path is None:
        raise HTTPException(
            status_code=503, detail="Runtime vector store path not configured"
        )

    if not baseline_store_path.exists() or not baseline_store_path.is_dir():
        raise HTTPException(status_code=503, detail="Baseline vector store not found")

    cfg = getattr(request.app.state, "config", None) or {}
    embedding_model: str = cfg.get("rag", {}).get(
        "embedding_model", "text-embedding-3-small"
    )
    lock = get_store_lock(request.app.state)

    def _do_reset() -> tuple[int, int]:
        with lock:
            cleared = _count_files(UPLOAD_DIR)
            clear_directory(UPLOAD_DIR)
            prepare_runtime_store(baseline_store_path, runtime_store_path)
            fresh_store = load_vector_store(
                runtime_store_path,
                embedding_model=embedding_model,
                allowed_roots=(runtime_store_path,),
            )
            rag.retriever.store = fresh_store
            defense = getattr(request.app.state, "defense_pipeline", None)
            if (
                defense is not None
                and getattr(defense, "retriever", None) is not None
                and defense.retriever is not rag.retriever
                and hasattr(defense.retriever, "store")
            ):
                defense.retriever.store = fresh_store
            total_chunks = len(fresh_store.docstore._dict)
            return total_chunks, cleared

    total_chunks, cleared = await run_in_threadpool(_do_reset)
    return DocumentResetResponse(
        status="reset",
        total_chunks=total_chunks,
        cleared_uploads=cleared,
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents(request: Request) -> DocumentListResponse:
    """List the knowledge base's source files and their chunk counts."""
    _store(request)
    lock = get_store_lock(request.app.state)

    def _snapshot_counts() -> Counter[str]:
        with lock:
            current_store = _store(request)
            docs = list(current_store.docstore._dict.values())
        return Counter(str(d.metadata.get("source", "unknown")) for d in docs)

    counts = await run_in_threadpool(_snapshot_counts)
    return DocumentListResponse(
        total_chunks=sum(counts.values()),
        documents=[
            DocumentSource(source=s, n_chunks=n) for s, n in sorted(counts.items())
        ],
    )
