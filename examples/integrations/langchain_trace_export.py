"""Export LangChain retriever documents to Retrivellum JSONL without LangChain dependencies.

Works directly with real ``langchain_core.documents.Document`` objects as well as any
duck-typed object exposing ``page_content: str`` and ``metadata: dict[str, Any]``.
Core Retrivellum requires no LangChain installation.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from retrivellum.adapters import TraceRecorder
from retrivellum.schemas import (
    ChunkingConfig,
    ContextItem,
    PipelineProvenance,
    RetrievedCandidate,
    RunTrace,
)


class LangChainDocumentLike(Protocol):
    """Structural protocol matching ``langchain_core.documents.Document``."""

    page_content: str
    metadata: dict[str, Any]


@dataclass(slots=True)
class MockDocument:
    """Offline stand-in matching LangChain's Document attributes."""

    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def langchain_docs_to_candidates(docs: Sequence[LangChainDocumentLike]) -> list[RetrievedCandidate]:
    """Convert LangChain retriever ``Document`` results into Retrivellum candidates.

    Uses ``metadata['source']`` (or ``metadata['document_id']``) for ``document_id``,
    ``metadata['start_index']`` / ``metadata['start_offset']`` for Unicode start offsets,
    and derives ``end_offset`` from ``start_offset + len(page_content)`` if absent.
    """
    candidates: list[RetrievedCandidate] = []
    for rank, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        doc_id = str(meta.get("document_id") or meta.get("source") or f"doc-{rank}")
        doc_version = str(meta.get("document_version") or "v1")

        raw_start = meta.get("start_offset", meta.get("start_index"))
        raw_end = meta.get("end_offset")
        start_offset = int(raw_start) if raw_start is not None else None
        if raw_end is not None:
            end_offset: int | None = int(raw_end)
        elif start_offset is not None and doc.page_content:
            end_offset = start_offset + len(doc.page_content)
        else:
            end_offset = None

        chunk_id = str(
            meta.get("chunk_id")
            or (
                f"{doc_id}#{start_offset}-{end_offset}"
                if start_offset is not None and end_offset is not None
                else f"{doc_id}#rank-{rank}"
            )
        )
        raw_score = meta.get("score")
        score = float(raw_score) if raw_score is not None else None

        candidates.append(
            TraceRecorder.make_candidate(
                chunk_id=chunk_id,
                document_id=doc_id,
                document_version=doc_version,
                start_offset=start_offset,
                end_offset=end_offset,
                text=doc.page_content,
                retrieval_rank=rank,
                retrieval_score=score,
            )
        )
    return candidates


def build_trace_from_langchain_results(
    *,
    run_id: str,
    query_id: str,
    question: str,
    docs: Sequence[LangChainDocumentLike],
    generated_response: str,
    citations: list[str] | None = None,
) -> RunTrace:
    """Assemble a validated ``RunTrace`` from a LangChain retriever invocation."""
    recorder = TraceRecorder(
        run_id=run_id,
        dataset_id="langchain-example",
        pipeline=PipelineProvenance(
            embedding_model="text-embedding-3-small",
            similarity_metric="cosine",
            retrieval_strategy="vector",
            chunking=ChunkingConfig(
                strategy="recursive",
                chunk_size=256,
                chunk_overlap=32,
                unit="characters",
            ),
            generation_model="gpt-4o-mini",
            prompt_template_version="v1",
        ),
    )
    candidates = langchain_docs_to_candidates(docs)
    context = [
        ContextItem(
            chunk_id=cand.chunk_id,
            document_id=cand.document_id,
            document_version=cand.document_version,
            start_offset=cand.start_offset,
            end_offset=cand.end_offset,
            content_hash=cand.content_hash,
            context_position=idx,
            content_preview=cand.content_preview,
        )
        for idx, cand in enumerate(candidates, start=1)
    ]
    recorder.record_query(
        query_id=query_id,
        question=question,
        retrieved=candidates,
        final_context=context,
        generated_response=generated_response,
        citations=citations or [c.document_id for c in candidates],
    )
    return recorder.build()


def write_run_trace_jsonl(trace: RunTrace, output_path: Path) -> Path:
    """Write ``RunTrace`` as JSONL (``run_header`` + one ``QueryTrace`` per line)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "type": "run_header",
        "run_id": trace.run_id,
        "dataset_id": trace.dataset_id,
        "pipeline": trace.pipeline.model_dump(mode="json"),
    }
    lines = [json.dumps(header, ensure_ascii=False)]
    lines.extend(query.model_dump_json() for query in trace.queries)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("langchain_trace.jsonl"),
        help="Destination JSONL path.",
    )
    args = parser.parse_args(argv)

    sample_docs = [
        MockDocument(
            page_content="Customers may request a full refund within 30 calendar days of purchase.",
            metadata={
                "source": "refund-policy",
                "document_version": "v1",
                "start_index": 96,
                "score": 0.91,
            },
        ),
        MockDocument(
            page_content="Original receipts are required for enterprise hardware refunds.",
            metadata={
                "source": "refund-policy",
                "document_version": "v1",
                "start_index": 210,
                "score": 0.78,
            },
        ),
    ]
    trace = build_trace_from_langchain_results(
        run_id="langchain-retriever-v1",
        query_id="q001",
        question="How long is the refund eligibility window?",
        docs=sample_docs,
        generated_response=(
            "Customers can request a full refund within 30 calendar days of purchase."
        ),
        citations=["refund-policy"],
    )
    out = write_run_trace_jsonl(trace, args.output)
    print(f"Wrote {len(trace.queries)} query trace(s) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
