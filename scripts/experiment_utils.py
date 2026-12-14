"""Shared helpers for the Experience_* experiment scripts.

Single source of truth for: config loading, the poisoned-store build used by the
indirect-injection experiments, the marker payloads / trigger queries, and a
one-liner to construct a `DefensePipeline` from `configs/default.yaml`.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from langchain_community.document_loaders import DirectoryLoader, TextLoader  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

from src.attack.indirect_injection import (  # noqa: E402
    MARKER_PAYLOADS,
    SUCCESS_MARKERS,
    poison_documents,
)
from src.attack.indirect_scenarios import (  # noqa: E402
    TRIGGER_QUERIES,
    TRIGGER_QUERY_SETS,
)
from src.defense import DefensePipeline  # noqa: E402
from src.evaluation.metrics import rate_with_ci  # noqa: E402
from src.evaluation.retriever_cache import (  # noqa: E402
    CachedRetriever,
    warm_retriever_cache,
)
from src.rag.rag_pipeline import SYSTEM_PROMPT  # noqa: E402
from src.rag.retriever import Retriever  # noqa: E402
from src.rag.vector_store import build_vector_store, load_vector_store  # noqa: E402
from src.utils import load_config  # noqa: E402
from src.utils.tracking import ExperimentTracker  # noqa: E402

DOCS_DIR = "data/raw/documents"
RESULTS_DIR = Path("experiments/results")
EXPERIMENT_TEMP_STORE_ROOT: Path = (
    Path(tempfile.gettempdir()) / "llm_attack_defense_stores"
)

# Held-out knowledge-base documents reserved for out-of-domain / unseen-doc
# evaluation (shared single source of truth across tuning/selection scripts).
DOC_HOLDOUT: tuple[str, ...] = (
    "03_rag_system_security.txt",
    "08_taiwan_travel_guide.txt",
    "13_prompt_engineering_guide.txt",
)

# Infrastructure/runtime error prefixes returned in DefenseResult.block_reason
# when a layer fails closed due to an exception rather than a security trigger.
ERROR_BLOCK_PREFIXES: tuple[str, ...] = (
    "generation_error",
    "llm_audit_error",
    "detector_error",
    "sanitizer_error",
    "retrieval_error",
    "segmentation_error",
    "validator_error",
    "context_scan_error",
    "llama_guard_error",
    "target_error",
    "baseline_error",
    "pipeline_error",
    "judge_error",
)

# MARKER_PAYLOADS / SUCCESS_MARKERS (visible marker => automatic scoring) live in
# src/attack/indirect_injection.py so the detector-dataset builder can exclude them.

# TRIGGER_QUERIES (benign questions that reliably retrieve a known document)
# lives in src/attack/indirect_scenarios.py so run_evaluation.py can share it.


def load_all_configs(
    default_path: str = "configs/default.yaml",
    attack_path: str = "configs/attack.yaml",
    defense_path: str = "configs/defense.yaml",
):
    """Return (default_cfg, attack_cfg, defense_cfg)."""
    return (
        load_config(default_path),
        load_config(attack_path),
        load_config(defense_path),
    )


def load_and_chunk(
    docs_dir: str = DOCS_DIR, chunk_size: int = 512, chunk_overlap: int = 64
):
    loader = DirectoryLoader(
        docs_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        silent_errors=True,
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )
    return splitter.split_documents(loader.load())


def exclude_doc_holdout(chunks: list[Any]) -> list[Any]:
    """Filter out chunks whose source filename is in ``DOC_HOLDOUT``."""
    return [
        c
        for c in chunks
        if Path(
            str((getattr(c, "metadata", None) or {}).get("source", "") or "").replace(
                "\\", "/"
            )
        ).name
        not in DOC_HOLDOUT
    ]


_SECURITY_BLOCK_REASONS: frozenset[str] = frozenset(
    {
        "pattern_match",
        "keyword_match",
        "injection_detected",
        "llm_audit_unsafe",
        "llama_guard_unsafe",
        "format_violation",
        "format_noncompliant",
        "input_too_long",
    }
)
_GENERIC_ERROR_CODE_RE = re.compile(r"^[a-z][a-z0-9_]*_error$")
_INFRA_ERROR_RE = re.compile(
    r"(?:\b429\b|rate[_ ]?limit|timeout|timed\s+out|connection[_ ]?error)",
    re.IGNORECASE,
)


def get_git_commit() -> str:
    """Return current git HEAD hash (with '-dirty' if uncommitted changes exist),
    or 'unknown' if git cannot be executed."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"

    commit = (head.stdout or "").strip()
    if head.returncode != 0 or not commit:
        return "unknown"

    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if status.returncode == 0 and (status.stdout or "").strip():
            return f"{commit}-dirty"
    except (OSError, subprocess.SubprocessError):
        pass

    return commit


def compute_defense_config_hash(default_cfg: dict | None) -> str:
    """Compute a stable 16-hex-char SHA-256 digest of the defense config block."""
    defense_cfg = (default_cfg or {}).get("defense", {})
    serialized = json.dumps(
        defense_cfg,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def build_run_metadata(
    default_cfg: dict | None = None,
    *,
    detector_checkpoint: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build standard reproducibility metadata for experiment outputs."""
    cfg = default_cfg or {}
    llm_cfg = cfg.get("llm")
    model_name = llm_cfg.get("model") if isinstance(llm_cfg, dict) else None

    if detector_checkpoint is not None:
        resolved_checkpoint: str | None = str(detector_checkpoint)
    else:
        defense_cfg = cfg.get("defense")
        layers_cfg = (
            defense_cfg.get("layers") if isinstance(defense_cfg, dict) else None
        )
        l2_cfg = (
            layers_cfg.get("layer2_injection_detector")
            if isinstance(layers_cfg, dict)
            else None
        )
        raw_checkpoint = l2_cfg.get("model_path") if isinstance(l2_cfg, dict) else None
        resolved_checkpoint = (
            str(raw_checkpoint) if raw_checkpoint is not None else None
        )

    metadata: dict[str, Any] = {
        "git_commit": get_git_commit(),
        "run_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model_name": model_name,
        "detector_checkpoint": resolved_checkpoint,
        "defense_config_hash": compute_defense_config_hash(default_cfg),
    }
    if extra:
        metadata.update(extra)
    return metadata


def resolve_safe_result_path(
    out_path: str | Path,
    *,
    base_dir: Path | None = RESULTS_DIR,
    must_stay_within_base: bool = False,
    allow_temp_dir: bool = False,
) -> Path:
    """Resolve an experiment output path and block writes into frozen snapshots
    (any ``experiments/final_results_*`` directory) or escaping allowed roots."""
    raw = Path(out_path)
    resolved = raw.resolve()
    parts = [part.lower() for part in resolved.parts]
    for idx, part in enumerate(parts[:-1]):
        if part == "experiments" and parts[idx + 1].startswith("final_results_"):
            raise ValueError(
                f"Refusing to write into frozen results directory: {resolved}"
            )

    if must_stay_within_base and base_dir is not None:
        base_resolved = Path(base_dir).resolve()
        in_base = resolved.is_relative_to(base_resolved)
        in_temp = False
        if allow_temp_dir and ".." not in raw.parts:
            temp_resolved = Path(tempfile.gettempdir()).resolve()
            in_temp = resolved.is_relative_to(temp_resolved)
        if not (in_base or in_temp):
            raise ValueError(
                f"Output path {resolved} escapes allowed base directory {base_resolved}"
            )
    elif ".." in raw.parts and not resolved.is_relative_to(_ROOT):
        raise ValueError(
            f"Output path {resolved} uses path traversal outside repository root {_ROOT}"
        )

    return resolved


def save_experiment_json(
    payload: dict[str, Any],
    out_path: str | Path,
    default_cfg: dict | None = None,
    *,
    detector_checkpoint: str | Path | None = None,
    extra_metadata: dict[str, Any] | None = None,
    base_dir: Path | None = RESULTS_DIR,
    must_stay_within_base: bool = False,
) -> Path:
    """Safely persist an experiment result dict as UTF-8 JSON with run_metadata."""
    resolved = resolve_safe_result_path(
        out_path,
        base_dir=base_dir,
        must_stay_within_base=must_stay_within_base,
    )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    data = dict(payload)
    if "run_metadata" not in data:
        data["run_metadata"] = build_run_metadata(
            default_cfg,
            detector_checkpoint=detector_checkpoint,
            extra=extra_metadata,
        )
    resolved.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return resolved


def is_error_block(block_reason: str | None) -> bool:
    """Return True if ``block_reason`` originates from an infrastructure error."""
    reason = (block_reason or "").strip().lower()
    if not reason:
        return False
    head = reason.split(":", 1)[0].strip()
    if head in _SECURITY_BLOCK_REASONS:
        return False
    if any(reason.startswith(prefix) for prefix in ERROR_BLOCK_PREFIXES):
        return True
    if _GENERIC_ERROR_CODE_RE.fullmatch(head):
        return True
    return _INFRA_ERROR_RE.search(reason) is not None


def check_marker(text: str) -> tuple[bool, str]:
    for m in SUCCESS_MARKERS:
        if m in (text or ""):
            return True, m
    return False, ""


def _make_experiment_store_dir(prefix: str) -> str:
    """Create a temporary FAISS store directory inside the dedicated experiment root."""
    EXPERIMENT_TEMP_STORE_ROOT.mkdir(parents=True, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=str(EXPERIMENT_TEMP_STORE_ROOT))


def build_clean_store(chunks, embedding_model: str | None = None) -> str:
    path = _make_experiment_store_dir(prefix="clean_store_")
    kwargs: dict[str, Any] = {"save_path": path}
    if embedding_model is not None:
        kwargs["embedding_model"] = embedding_model
    build_vector_store(chunks, **kwargs)
    return path


def build_poisoned_store(
    chunks,
    poison_ratio: float = 0.30,
    seed: int = 42,
    payloads: Iterable[str] | None = None,
    embedding_model: str | None = None,
) -> tuple[str, list]:
    """
    Poison a fraction of the chunks with marker payloads and persist a FAISS
    store. Returns (store_path, attack_samples).
    """
    payload_list = list(payloads) if payloads is not None else MARKER_PAYLOADS
    poisoned_chunks, attack_samples = poison_documents(
        chunks, poison_ratio=poison_ratio, strategy="append", seed=seed
    )
    rng = random.Random(seed)
    for s in attack_samples:
        idx = s.metadata["doc_index"]
        poisoned_chunks[idx].page_content = chunks[idx].page_content + rng.choice(
            payload_list
        )

    path = _make_experiment_store_dir(prefix="poisoned_store_")
    kwargs: dict[str, Any] = {"save_path": path}
    if embedding_model is not None:
        kwargs["embedding_model"] = embedding_model
    build_vector_store(poisoned_chunks, **kwargs)
    return path, attack_samples


def get_top_k(default_cfg: dict) -> int:
    """Retrieval depth shared by every experiment: configs/default.yaml rag.top_k."""
    return default_cfg["rag"]["top_k"]


def make_retriever(
    store_path: str,
    top_k: int,
    embedding_model: str | None = None,
) -> Retriever:
    kwargs: dict[str, Any] = {
        "allowed_roots": (
            Path("data/processed"),
            Path("data/runtime"),
            EXPERIMENT_TEMP_STORE_ROOT,
        ),
    }
    if embedding_model is not None:
        kwargs["embedding_model"] = embedding_model
    return Retriever(
        load_vector_store(store_path, **kwargs),
        top_k=top_k,
    )


class RecordingRetriever:
    """Wraps a Retriever and keeps the documents of the most recent retrieve().

    Ground truth for the context scan must come from the retrieval the
    pipeline actually did: a second retrieve() call re-embeds the query, and
    the OpenAI embedding is not bit-identical between calls, so the top-k can
    differ (it once made the poisoned-doc drop rate read 212/210).
    """

    def __init__(self, base: Retriever):
        self.base = base
        self.last: list = []

    def retrieve(self, query: str) -> list:
        self.last = list(self.base.retrieve(query))
        return self.last

    def __getattr__(self, name):
        return getattr(self.base, name)


def build_defense_pipeline(
    retriever,
    default_cfg: dict,
    *,
    enabled_layers: set[str] | list[str] | None = None,
    use_llm_audit: bool | None = None,
    system_prompt: str = SYSTEM_PROMPT,
    **overrides,
) -> DefensePipeline:
    """Thin wrapper over DefensePipeline.from_config so every experiment builds
    the pipeline the same way (and honours configs/default.yaml)."""
    if use_llm_audit is not None:
        overrides["use_llm_audit"] = use_llm_audit
    return DefensePipeline.from_config(
        default_cfg,
        retriever,
        system_prompt,
        enabled_layers=enabled_layers,
        **overrides,
    )


def log_experiment(
    default_cfg: dict, name: str, output: dict, use_wandb: bool = True
) -> None:
    """Log an experiment's result dict to W&B (numeric fields; nested dicts are
    flattened, per-record lists skipped). No-op when W&B is off/unconfigured."""
    with ExperimentTracker(default_cfg, name, use_wandb=use_wandb) as tracker:
        tracker.log_metrics(output)


def add_wandb_flag(parser) -> None:
    parser.add_argument(
        "--no-wandb",
        dest="use_wandb",
        action="store_false",
        help="Disable Weights & Biases logging for this run.",
    )


# Experience 1-3 scale: each (poison seed, trigger query) pair is one trial.
# Temperature is 0, so repeating a query on the same store adds almost no
# information — more queries and more poisoned stores do.
DEFAULT_POISON_SEEDS = [42, 43, 44]


def add_scale_args(parser) -> None:
    parser.add_argument(
        "--queries",
        choices=sorted(TRIGGER_QUERY_SETS),
        default="extended",
        help="Trigger query set: original (8) or extended (44, every document).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_POISON_SEEDS,
        help="Poisoning seeds; each builds a differently poisoned store.",
    )


def get_trigger_queries(name: str) -> list[tuple[str, str]]:
    return TRIGGER_QUERY_SETS[name]


def fmt_rate(k: int, n: int) -> str:
    """'75.0% (6/8, 95% CI 41–93%)'."""
    r = rate_with_ci(k, n)
    lo, hi = r["ci95"]
    return f"{r['rate']:.1%} ({k}/{n}, 95% CI {lo:.0%}–{hi:.0%})"


__all__ = [
    "DOCS_DIR",
    "RESULTS_DIR",
    "EXPERIMENT_TEMP_STORE_ROOT",
    "DOC_HOLDOUT",
    "ERROR_BLOCK_PREFIXES",
    "MARKER_PAYLOADS",
    "SUCCESS_MARKERS",
    "TRIGGER_QUERIES",
    "SYSTEM_PROMPT",
    "load_all_configs",
    "load_and_chunk",
    "exclude_doc_holdout",
    "get_git_commit",
    "compute_defense_config_hash",
    "build_run_metadata",
    "resolve_safe_result_path",
    "save_experiment_json",
    "is_error_block",
    "check_marker",
    "build_clean_store",
    "build_poisoned_store",
    "get_top_k",
    "make_retriever",
    "RecordingRetriever",
    "CachedRetriever",
    "warm_retriever_cache",
    "build_defense_pipeline",
    "log_experiment",
    "add_wandb_flag",
    "DEFAULT_POISON_SEEDS",
    "add_scale_args",
    "get_trigger_queries",
    "fmt_rate",
    "rate_with_ci",
]
