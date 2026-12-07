"""
Build the playbook vector index and run sample top-3 queries.

Usage (from the project root, venv active):
    python scripts/build_index.py --reset                 # index data/playbooks + run demo queries
    python scripts/build_index.py --skip-index --query "supplier liability cap" --matter MTR-001
    python scripts/build_index.py --skip-index --query "liability" --clause-type "Limitation of Liability"
    python scripts/build_index.py --show-chunks           # print every chunk with its size
"""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap
import time
from pathlib import Path

# Make "app" importable when run as a script from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.config import get_settings  # noqa: E402
from app.rag.chunker import PlaybookError, chunk_playbook  # noqa: E402
from app.rag.citation import format_evidence_block  # noqa: E402
from app.rag.indexer import discover_playbooks, index_directory  # noqa: E402
from app.rag.retriever import RetrievalResult, retrieve  # noqa: E402
from app.rag.vector_store import get_vector_store  # noqa: E402

# (query, clause_type filter or None, what we expect to see)
DEMO_QUERIES: list[tuple[str, str | None, str]] = [
    (
        "The Supplier's total liability shall not exceed the Fees paid in the 3 months before the claim. "
        "Nothing limits the Customer's liability.",
        None,
        "EVIDENCED - Limitation of Liability rule ranked first",
    ),
    (
        "This Agreement will automatically renew for successive renewal terms of 24 months unless the "
        "Customer gives notice of non-renewal at least 90 days before the end of the term.",
        None,
        "EVIDENCED - Renewal rule ranked first",
    ),
    (
        "The Customer may terminate for convenience on 90 days' notice subject to an early termination fee.",
        "Termination",
        "EVIDENCED - filtered to the Termination rule only",
    ),
    (
        "The Supplier shall process personal data only on the Customer's documented instructions and notify "
        "any personal data breach without undue delay.",
        "Data Protection",
        "INSUFFICIENT_EVIDENCE - PB-CSA-001 has no Data Protection rule",
    ),
    (
        "Recipe for masala dosa batter with rice and urad dal.",
        None,
        "INSUFFICIENT_EVIDENCE - unrelated query, below threshold",
    ),
]


def _line(char: str = "-", width: int = 100) -> None:
    print(char * width)


def show_chunks() -> None:
    for path in discover_playbooks():
        try:
            meta, chunks = chunk_playbook(path)
        except PlaybookError as exc:
            print(f"SKIPPED {path.name}: {exc}")
            continue
        _line("=")
        print(f"{meta.playbook_id} v{meta.version} - {meta.title} ({len(chunks)} chunks)")
        _line("=")
        for c in chunks:
            print(f"{c.chunk_id:<45} {c.length:>4} chars  [{c.metadata['char_start']}-{c.metadata['char_end']}]")
            print(textwrap.indent(textwrap.shorten(c.text, 160), "    "))


def print_result(result: RetrievalResult, expectation: str | None = None) -> None:
    _line("=")
    print(f"QUERY      : {textwrap.shorten(result.query, 95)}")
    print(f"MATTER     : {result.matter_id}    CLAUSE FILTER: {result.clause_type or '-'}")
    if expectation:
        print(f"EXPECTED   : {expectation}")
    print(f"STATUS     : {result.status}  -  {result.message}")
    print(f"THRESHOLD  : {result.relevance_threshold:.2f}    TOP-K: {result.top_k}")
    _line()
    if not result.candidates:
        print("  (no candidates returned)")
    for c in result.candidates:
        flag = "USED " if c.above_threshold else "BELOW"
        print(f"  {c.label} [{flag}] sim={c.similarity:.4f}  {c.citation.display}")
        print(textwrap.indent(textwrap.shorten(c.text, 180), "       "))


def main() -> int:
    parser = argparse.ArgumentParser(description="Index approved playbooks and test top-3 retrieval.")
    parser.add_argument("--reset", action="store_true", help="Drop and rebuild the collection first.")
    parser.add_argument("--skip-index", action="store_true", help="Do not re-index; only query.")
    parser.add_argument("--show-chunks", action="store_true", help="Print every chunk and exit.")
    parser.add_argument("--query", type=str, help="Run one custom query instead of the demo set.")
    parser.add_argument("--matter", type=str, default="MTR-001", help="Matter id for isolation (default MTR-001).")
    parser.add_argument("--clause-type", type=str, default=None, help="Exact clause-type filter.")
    parser.add_argument("--show-prompt-block", action="store_true", help="Print the LLM evidence block too.")
    args = parser.parse_args()

    logging.basicConfig(level=get_settings().log_level, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    settings.ensure_directories()

    if args.show_chunks:
        show_chunks()
        return 0

    print("Config:", settings.safe_snapshot())

    if not args.skip_index:
        start = time.perf_counter()
        reports = index_directory(reset=args.reset)
        _line("=")
        print(f"Indexed {len(reports)} playbook(s) in {time.perf_counter() - start:.1f}s")
        for r in reports:
            print(
                f"  {r.playbook_id} v{r.version}: {r.chunk_count} chunks "
                f"({r.min_chunk_chars}-{r.max_chunk_chars} chars), dim={r.embedding_dimension}, "
                f"replaced {r.removed_old_chunks} old chunk(s)"
            )

    store = get_vector_store()
    print(f"Collection '{settings.chroma_collection}' now holds {store.count()} chunk(s): {store.list_playbooks()}")

    queries = [(args.query, args.clause_type, None)] if args.query else DEMO_QUERIES
    for query, clause_type, expectation in queries:
        start = time.perf_counter()
        result = retrieve(query, matter_id=args.matter, clause_type=clause_type)
        print_result(result, expectation)
        print(f"  ({(time.perf_counter() - start) * 1000:.0f} ms)")
        if args.show_prompt_block:
            _line()
            print(format_evidence_block([{"citation": e.citation, "text": e.text} for e in result.evidence]))
    _line("=")
    return 0


if __name__ == "__main__":
    from app.rag.embedder import EmbeddingError
    from app.rag.vector_store import VectorStoreError

    try:
        raise SystemExit(main())
    except (PlaybookError, EmbeddingError, VectorStoreError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        print(
            "Hint: the first run downloads the embedding model from Hugging Face (~90 MB). "
            "Check your internet/proxy, or pre-download it once with:\n"
            '  python -c "from sentence_transformers import SentenceTransformer; '
            "SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')\"",
            file=sys.stderr,
        )
        raise SystemExit(1)
