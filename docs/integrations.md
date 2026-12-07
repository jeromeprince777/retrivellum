# Integrating External RAG Pipelines with Retrivellum

Retrivellum is framework-independent. You do not need to replace your vector database, orchestrator, or LLM SDK to run regression comparisons and quality gates.

## 1. Python SDK (`TraceRecorder`)

Emit a canonical `RunTrace` directly from any Python pipeline:

```python
from pathlib import Path
from retrivellum.adapters import TraceRecorder
from retrivellum.schemas import ChunkingConfig, ContextItem, PipelineProvenance

recorder = TraceRecorder(
    run_id="prod-hybrid-v2",
    dataset_id="cloudstore-eval",
    pipeline=PipelineProvenance(
        embedding_model="bge-small-en-v1.5",
        similarity_metric="cosine",
        retrieval_strategy="hybrid",
        chunking=ChunkingConfig(strategy="recursive", chunk_size=256, chunk_overlap=40),
        generation_model="gpt-4o-mini",
        prompt_template_version="v2",
    ),
)

cand = TraceRecorder.make_candidate(
    chunk_id="chunk-42",
    document_id="refund-policy",
    document_version="v1",
    start_offset=96,
    end_offset=185,
    text="request a full refund within 30 calendar days of initial purchase",
    retrieval_rank=1,
    retrieval_score=0.89,
)

recorder.record_query(
    query_id="q001",
    question="What is the refund eligibility period?",
    retrieved=[cand],
    final_context=[
        ContextItem(
            chunk_id=cand.chunk_id,
            document_id=cand.document_id,
            start_offset=cand.start_offset,
            end_offset=cand.end_offset,
            context_position=1,
        )
    ],
    generated_response="30 calendar days.",
    citations=["refund-policy"],
)

recorder.save(Path("candidate.json"))
```

## 2. JSONL Trace Import (Non-Python / Custom Services)

Any service (Node, Go, Rust, Python) can emit JSONL traces and import them via CLI:

```bash
retrivellum import candidate_traces.jsonl --output candidate.json
retrivellum compare baseline.json candidate.json --dataset dataset.jsonl
```

Export formal JSON Schemas for cross-language validation:

```python
from pathlib import Path
from retrivellum.schemas import export_all_json_schemas

export_all_json_schemas(Path("schemas/"))
```

## 3. LangChain Retriever Trace Export

LangChain `Document` objects expose `page_content` and `metadata` (`source`, `start_index` when text splitters run with `add_start_index=True`). You can map retrieved documents directly into `RetrievedCandidate` and JSONL traces without installing `langchain` inside Retrivellum:

- Complete runnable script: [langchain_trace_export.py](../examples/integrations/langchain_trace_export.py)

```bash
uv run python examples/integrations/langchain_trace_export.py --output candidate.jsonl
retrivellum import candidate.jsonl --output candidate.json
```

When `start_index` (or `start_offset`) and `source` (or `document_id`) are recorded on each `Document.metadata`, Retrivellum preserves exact half-open `[start_offset, end_offset)` spans across chunker rewrites.

## 4. Optional Reference Stack (`retrivellum[rag,eval]`)

Install optional adapters only when needed:

```bash
uv pip install "retrivellum[rag]"   # rank-bm25, sentence-transformers, qdrant-client, litellm
uv pip install "retrivellum[eval]"  # ragas
```

External paid inference calls (`LiteLLMOptionalGenerator`) are **blocked by default** unless `RETRIVELLUM_OFFLINE=false`, `RETRIVELLUM_ALLOW_PAID_INFERENCE=true`, and `explicit_opt_in=True` are all set.
