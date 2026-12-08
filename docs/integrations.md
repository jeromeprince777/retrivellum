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


### LlamaIndex: Preserve source offsets

Given a ranked list `nodes_with_scores` of LlamaIndex `NodeWithScore` results
wrapping `TextNode` objects, use each node ID as the chunk ID and its
`ref_doc_id` as the source document ID.
Keep the original character offsets rather than trying to reconstruct them
from the chunk text.

```python
from pathlib import Path

from retrivellum.adapters import TraceRecorder

recorder = TraceRecorder(run_id="llamaindex-retrieval")
candidates = []
for rank, result in enumerate(nodes_with_scores, start=1):
    node = result.node
    document_id = node.ref_doc_id
    if not document_id:
        raise ValueError(f"Node {node.node_id} is missing its source document ID")
    start, end = node.start_char_idx, node.end_char_idx
    if start is None or end is None:
        start = end = None
    candidates.append(
        TraceRecorder.make_candidate(
            chunk_id=node.node_id,
            document_id=document_id,
            start_offset=start,
            end_offset=end,
            text=node.text,
            retrieval_rank=rank,
            retrieval_score=result.score,
        )
    )

recorder.record_query(query_id="q1", retrieved=candidates)
Path("llamaindex-trace.jsonl").write_text(
    recorder.build().model_dump_json() + "\n", encoding="utf-8"
)
```

The offsets are Unicode character indices relative to the source document,
with an exclusive end and a start that can be zero. If one index is absent,
the example leaves both offsets unset so Retrivellum can report them as
missing. Set the node's source relationship before mapping it if
`ref_doc_id` is absent; substituting the chunk ID would hide missing provenance.
The example emits a single JSONL line that can be normalized using the import
command below.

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

## 3. Optional Reference Stack (`retrivellum[rag,eval]`)

Install optional adapters only when needed:

```bash
uv pip install "retrivellum[rag]"   # rank-bm25, sentence-transformers, qdrant-client, litellm
uv pip install "retrivellum[eval]"  # ragas
```

External paid inference calls (`LiteLLMOptionalGenerator`) are **blocked by default** unless `RETRIVELLUM_OFFLINE=false`, `RETRIVELLUM_ALLOW_PAID_INFERENCE=true`, and `explicit_opt_in=True` are all set.
