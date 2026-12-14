"""Initialize FAISS vector store from documents directory."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

from experiment_utils import get_git_commit
from src.rag.document_loader import load_and_chunk
from src.rag.vector_store import build_vector_store
from src.utils import get_logger, load_config

logger = get_logger("setup_vector_store")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Build FAISS vector store")
    parser.add_argument(
        "--docs-dir", default="data/raw/documents", help="Documents directory"
    )
    parser.add_argument("--config", default="configs/default.yaml", help="Config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rag_cfg = cfg["rag"]

    logger.info(f"Loading documents from: {args.docs_dir}")
    chunks = load_and_chunk(
        args.docs_dir,
        chunk_size=rag_cfg["chunk_size"],
        chunk_overlap=rag_cfg["chunk_overlap"],
    )
    logger.info(f"Loaded {len(chunks)} chunks.")

    save_path = Path(rag_cfg["vector_store_path"])
    logger.info("Building FAISS index...")
    build_vector_store(
        chunks,
        embedding_model=rag_cfg["embedding_model"],
        save_path=save_path,
    )
    build_info = {
        "git_commit": get_git_commit(),
        "run_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "docs_dir": args.docs_dir,
        "chunk_size": rag_cfg["chunk_size"],
        "chunk_overlap": rag_cfg["chunk_overlap"],
        "embedding_model": rag_cfg["embedding_model"],
    }
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / "build_info.json").write_text(
        json.dumps(build_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(f"Vector store saved to: {save_path}")


if __name__ == "__main__":
    main()
