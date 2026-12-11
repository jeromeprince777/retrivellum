<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/branding/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/branding/hero-light.svg" />
  <img alt="Retrivellum — Every retrieval change. Explained." src="assets/branding/hero-dark.svg" width="100%" />
</picture>

<br /><br />

<p>
  <a href="https://github.com/jeromeprince777/retrivellum/actions/workflows/ci.yml"><img src="https://github.com/jeromeprince777/retrivellum/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
  <a href="https://github.com/jeromeprince777/retrivellum/actions/workflows/regression.yml"><img src="https://github.com/jeromeprince777/retrivellum/actions/workflows/regression.yml/badge.svg" alt="RAG Regression Gate" /></a>
  <a href="https://github.com/jeromeprince777/retrivellum/actions/workflows/security.yml"><img src="https://github.com/jeromeprince777/retrivellum/actions/workflows/security.yml/badge.svg" alt="Security Audit" /></a>
  <a href="https://pypi.org/project/retrivellum/"><img src="https://img.shields.io/pypi/v/retrivellum?color=2563EB&label=PyPI" alt="PyPI Version" /></a>
  <a href="https://github.com/jeromeprince777/retrivellum/releases/tag/v0.1.0"><img src="https://img.shields.io/github/v/release/jeromeprince777/retrivellum?color=0D9488&label=Release" alt="Latest Release" /></a>
</p>

<p>
  <a href="https://pypi.org/project/retrivellum/"><img src="https://img.shields.io/pypi/pyversions/retrivellum?color=334155" alt="Python Versions" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/jeromeprince777/retrivellum?color=0D9488" alt="MIT License" /></a>
  <a href="https://github.com/jeromeprince777/retrivellum/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-334155" alt="Supported Platforms" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/code%20style-ruff-09090B" alt="Code Style: Ruff" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/types-pyright-2563EB" alt="Type Checked: Pyright" /></a>
</p>

<p>
  <strong>Compare retrieval traces, align source evidence across chunk boundaries, diagnose stage regressions, and gate RAG deployments in CI — with zero API keys required.</strong>
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#live-demonstration">Live Demo</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#cli-and-api-reference">CLI &amp; API</a> ·
  <a href="#performance-and-benchmarks">Benchmarks</a> ·
  <a href="#comparison">Comparison</a> ·
  <a href="docs/getting-started.md">Docs</a>
</p>

</div>

---

## Overview

**Retrivellum** is an open-source, framework-independent regression testing and debugging toolkit for Retrieval-Augmented Generation (RAG) pipelines. Built for AI engineers, RAG developers, ML infrastructure teams, and LLMOps pipelines, it inspects portable execution traces across pipeline stages (`retrieval` → `rerank` → `final_context` → `generation`) and explains *exactly* what evidence changed between an accepted baseline and a candidate change.

The core product runs **100% offline and deterministically** — no paid LLM credentials, no cloud dashboard lock-in, and no mandatory vector database.

---

## The Problem

Consider a routine RAG update: you reduce `chunk_size` from `260` to `120` characters, switch from hybrid search to dense vector retrieval, and tighten your reranker cutoff from `top_k=4` to `top_k=2`.

Two painful failures immediately break conventional evaluation:

1. **Chunk IDs Become Incomparable:** Every chunker change regenerates `chunk_id` values (`doc#c0-0-260` becomes `doc#c0-0-120` and `doc#c1-105-225`). Chunk-ID diffing reports 100% churn even when the exact same source sentence was retrieved.
2. **Aggregate Scores Hide *Where* Evidence Disappeared:** An LLM-judge score drops from `0.86` to `0.64`, leaving engineers guessing whether the retriever missed the document, chunk boundaries split the answer span, the reranker dropped the right chunk, or prompt context truncation cut it off.

---

## The Solution

Retrivellum decouples evidence verification from ephemeral chunk IDs and evaluates every pipeline stage independently:

1. **Unicode Half-Open Source-Span Alignment:** Maps retrieved candidates back to `(document_id, document_version, start_offset, end_offset)` in Python/Unicode code-point coordinates `[start, end)` and computes **union-interval coverage** so overlapping chunks never inflate scores above `1.0`.
2. **Stage-by-Stage Regression Attribution:** Diffs `retrieved_candidates`, `reranked_candidates`, `final_context`, and `generated_response` across 15 diagnostic categories — separating **observed stage transitions** from **hypothesized causes**.
3. **Deterministic CI Quality Gates:** Enforces YAML threshold policies (`retrivellum.yaml`) with documented exit codes (`0` PASS, `1` FAIL, `2` INCONCLUSIVE, `3` INVALID_CONFIG, `4` OPERATIONAL_FAILURE) and generates standalone, XSS-escaped, zero-CDN HTML reports.

---

## Why Retrivellum?

- **Chunk-ID-Independent Alignment (`1-to-many` & `many-to-1`):** Explicitly detects split chunks, merged chunks, moved/partially retained spans, and refuses false exact offset claims when `document_version` changes without an explicit offset mapping.
- **Zero-API Deterministic Core:** Retrieval metrics (`Precision@K`, `Recall@K`, `Hit Rate@K`, `MRR`, `MAP`, `nDCG@K`, `Evidence Coverage`, `Duplicate Retrieval Rate`), deterministic generation checks (`Exact Match`, `Token F1`, `Citation Validity`, `Abstention Accuracy`), paired bootstrap CIs, and HTML/Markdown reports require zero network calls.
- **No Silent Failure Drops:** Missing baseline/candidate queries, pipeline stage errors, and evaluation errors are surfaced explicitly in `case_coverage` and never silently omitted from a `PASS` verdict.
- **Truthful Score Guardrails:** Refuses to compare raw similarity scores from differing embedding models, versions, or similarity metrics as though they share a unit scale.
- **Controlled Single-Variable Replay:** Replays generation, reranking removal, or top-K sweeps over cached upstream stages to test hypotheses cleanly.

---

## Live Demonstration

Running `retrivellum demo` in an isolated environment executes a 32-case synthetic regression comparison (`hybrid` baseline vs. `vector` + tightened reranker + context truncation candidate) completely offline:

<div align="center">
  <img src="assets/animations/terminal-demo.gif" alt="Retrivellum CLI running dataset validation, offline demo, and q001 regression explanation" width="920" />
</div>

### Standalone Offline HTML Report

`retrivellum demo` also produces a self-contained, zero-CDN HTML report (`retrivellum-demo-report.html`) with interactive status filtering, span coverage bars, and stage diagnostics:

| Quality Gate & Aggregate Diff Overview | Per-Query Stage Diagnostics (`q001`) |
|---|---|
| <img src="assets/screenshots/html-report-overview.png" alt="Retrivellum HTML Report Overview showing FAIL verdict, 8 policy violations, 32/32 coverage, and pipeline config diff" width="520" /> | <img src="assets/screenshots/html-report-query.png" alt="Retrivellum HTML Report Per-Query Inspection showing reranker_induced_evidence_removal on q001" width="520" /> |

---

## Key Features

- **Versioned Portable Contracts:** Pydantic v2 JSON/JSONL schemas (`EvaluationCase`, `RunTrace`, `QueryTrace`, `RunManifest`) with formal JSON Schema export (`export_all_json_schemas`).
- **Dataset & Corpus Offset Validation:** Streaming JSONL validator catching duplicate `query_id`s, malformed spans, out-of-bounds Unicode offsets, and distinguishing `answerable=False` from `relevance_labeled=False`.
- **Multi-Tier Evidence Alignment:** Matches across `offset_overlap`, `version_mapped_offset`, `content_hash`, `exact_normalized_text`, and marked `unverified` approximate matches.
- **15 Diagnostic Categories:** Covers `expected_source_document_missing`, `relevant_evidence_span_missing`, `chunk_boundary_displacement`, `retrieval_rank_degradation`, `reranker_induced_evidence_removal`, `context_truncation`, `duplicate_context_crowding`, `irrelevant_context_introduction`, `generation_correctness_degradation`, `unsupported_generated_claims`, `citation_mismatch`, `latency_regression`, `cost_regression`, `evaluator_inconsistency`, and `insufficient_evidence`.
- **Four Report Formats + Local SQLite History:** Standalone HTML (strict Jinja2 autoescaping + secret/PII redaction), concise PR Markdown, structured JSON, Rich terminal tables, and zero-server SQLite tracking (`HistoryStore`).
- **Lazy Optional Extras:** Plug in `rank-bm25`, `sentence-transformers`, `qdrant-client`, `litellm`, or `ragas` only when needed via `retrivellum[rag,eval]`.

---

## Installation

Retrivellum `0.1.0` is published on [PyPI](https://pypi.org/project/retrivellum/) and supports Python `3.11`, `3.12`, and `3.13` on Linux and Windows.

```bash
# Recommended: install CLI globally with uv
uv tool install retrivellum

# Or add to a Python project
uv add retrivellum
# Or using pip
pip install retrivellum
```

Optional integrations (excluded from core dependencies):

```bash
uv pip install "retrivellum[rag]"   # rank-bm25, sentence-transformers, qdrant-client, litellm
uv pip install "retrivellum[eval]"  # ragas model-judged adapter
```

Docker:

```bash
docker build -t retrivellum:0.1.0 .
docker run --rm retrivellum:0.1.0 --version
```

See [docs/getting-started.md](docs/getting-started.md) for full setup options.

### Shell completion

In Bash, Zsh, or Fish, run `retrivellum --install-completion`, then restart your shell.
In PowerShell, run `retrivellum --show-completion` and add the printed block to your
PowerShell profile (`$PROFILE`) if you want completion in new sessions. Typer’s built-in
PowerShell installer also changes the current user's execution policy.

---

## Quick Start

Run the bundled 32-case offline demo from any directory in under a minute:

```bash
retrivellum demo --output-dir ./demo-out
```

Inspect the generated report at `./demo-out/retrivellum-demo-report.html`, or run the full workflow on your own dataset and traces:

```bash
# 1. Generate starter retrivellum.yaml policy
retrivellum init

# 2. Validate dataset and Unicode corpus offsets
retrivellum dataset validate datasets/synthetic/dataset.jsonl --corpus datasets/synthetic/corpus.jsonl

# 3. Compare baseline and candidate traces
retrivellum compare baseline.json candidate.json --dataset datasets/synthetic/dataset.jsonl --output comparison.json

# 4. Explain a regressed query stage-by-stage
retrivellum explain --query q001 --comparison comparison.json

# 5. Run CI quality gate and emit reports
retrivellum gate --policy retrivellum.example.yaml --comparison comparison.json --report-html report.html --report-md summary.md
```

---

## Usage Examples

### Python SDK (`TraceRecorder`)

Emit canonical Retrivellum traces from any RAG framework without changing your vector database:

```python
from pathlib import Path
from retrivellum.adapters import TraceRecorder
from retrivellum.schemas import ChunkingConfig, ContextItem, PipelineProvenance

recorder = TraceRecorder(
    run_id="candidate-v2",
    dataset_id="cloudstore-eval",
    pipeline=PipelineProvenance(
        embedding_model="bge-small-en-v1.5",
        similarity_metric="cosine",
        retrieval_strategy="hybrid",
        chunking=ChunkingConfig(strategy="sliding_window", chunk_size=260, chunk_overlap=60),
    ),
)

cand = TraceRecorder.make_candidate(
    chunk_id="chunk-42",
    document_id="refund-policy",
    start_offset=96,
    end_offset=185,
    text="request a full refund within 30 calendar days of initial purchase",
    retrieval_rank=1,
    retrieval_score=0.91,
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

### Controlled Single-Variable Replay

Isolate whether a regression stems from reranking or generation without re-running your entire pipeline:

```python
from retrivellum.replay import ReplayExperimentConfig, run_controlled_replay

result = run_controlled_replay(
    baseline_trace,
    candidate_trace,
    cases,
    ReplayExperimentConfig(mode="without_reranker", seed=42),
)
print(result.comparison.aggregate_deltas["recall_at_5"].absolute_delta)
```

### GitHub Actions CI Quality Gate

See [.github/workflows/regression.yml](.github/workflows/regression.yml) for a ready-to-use workflow that validates datasets, runs `retrivellum gate`, appends Markdown summaries to `$GITHUB_STEP_SUMMARY`, and uploads sanitized HTML report artifacts with `permissions: contents: read`.

---

## Architecture

<div align="center">
  <img src="assets/animations/architecture.svg" alt="Retrivellum Architecture Data Flow" width="100%" />
</div>

```mermaid
flowchart LR
    DS["Dataset (JSONL)"] --> VAL["Validator & Manifests"]
    TR["Baseline / Candidate Traces"] --> VAL
    VAL --> MET["Deterministic IR & Gen Metrics"]
    VAL --> ALN["Unicode Span Alignment"]
    MET --> CMP["Comparison & Bootstrap CIs"]
    ALN --> CMP
    CMP --> DIAG["15 Stage Diagnostics"]
    DIAG --> GATE["YAML Quality Gate (Exit 0-4)"]
    DIAG --> REP["HTML / Markdown / JSON / Rich"]
    GATE --> HIST["SQLite HistoryStore"]
```

Module layout and architectural decisions are documented in [docs/architecture.md](docs/architecture.md) and [ADR 0001](docs/decisions/0001-core-architecture.md).

---

## How It Works

<div align="center">
  <img src="assets/animations/pipeline.svg" alt="Stage-by-stage baseline vs candidate trace diagnostic flow" width="100%" />
</div>

1. **Ingestion & Compatibility Pre-Checks:** `compare_runs` verifies trace schema major versions, `dataset_hash`, `corpus_hash`, question text consistency, and evaluator provenance before aggregating metrics.
2. **Union-Interval Evidence Coverage:** Expected spans `[start_offset, end_offset)` are intersected with merged retrieved intervals per `(document_id, document_version)`, preventing duplicate chunks from inflating coverage.
3. **4-Tier Alignment Fallback:** Chunks align first via exact same-version offset overlap, then `content_hash`, then normalized text containment, and finally marked `unverified` approximate lexical/semantic similarity.
4. **Observed vs. Hypothesized Attribution:** Each diagnostic finding explicitly separates what was observed in the trace (e.g., `refund-policy` present in `retrieved_candidates` and absent in `reranked_candidates`) from hypothesized causes and next investigation actions.

See [docs/evaluation-methodology.md](docs/evaluation-methodology.md) and [docs/trace-schema.md](docs/trace-schema.md).

---

## Configuration

| Environment Variable | Default | Purpose |
|---|---|---|
| `RETRIVELLUM_OFFLINE` | `true` | Blocks external paid LLM/judge calls by default. |
| `RETRIVELLUM_ALLOW_PAID_INFERENCE` | `false` | Required second opt-in before calling external inference providers. |
| `RETRIVELLUM_REDACT_SECRETS` | `true` | Redacts API keys, private keys, Bearer tokens, emails, and SSNs in reports. |
| `RETRIVELLUM_MAX_INPUT_MB` | `50` | Maximum allowed file size for dataset/trace/policy loaders. |
| `RETRIVELLUM_HISTORY_DB` | `.retrivellum/history.db` | Local SQLite evaluation history path. |

Full YAML policy (`retrivellum.yaml`) and `PipelineRunConfig` options are documented in [docs/configuration.md](docs/configuration.md).

---

## CLI and API Reference

| Command | Purpose |
|---|---|
| `retrivellum init` | Create starter `retrivellum.yaml` policy configuration. |
| `retrivellum dataset validate` | Validate JSONL cases and corpus Unicode offsets. |
| `retrivellum run` | Execute offline deterministic pipeline config and emit `RunTrace`. |
| `retrivellum import` | Normalize external JSON/JSONL traces into `RunTrace`. |
| `retrivellum compare` | Compare baseline and candidate runs with alignment & diagnostics. |
| `retrivellum explain` | Inspect stage-level evidence diff and findings for one `--query`. |
| `retrivellum report` | Render `html`, `markdown`, `json`, or `terminal` reports. |
| `retrivellum gate` | Enforce YAML regression policy and return exit codes `0`–`4`. |
| `retrivellum history` | Query persisted runs and verdicts from SQLite `HistoryStore`. |
| `retrivellum demo` | Run the bundled 32-case offline demonstration and generate HTML report. |

See [docs/cli-reference.md](docs/cli-reference.md) and [docs/api-reference.md](docs/api-reference.md).

---

## Technology Stack

- **Core Runtime:** Python `>=3.11`, Pydantic v2, Typer, Rich, NumPy, SciPy, Jinja2, PyYAML, SQLite (`stdlib`)
- **Optional Extras:** `rank-bm25`, `sentence-transformers`, `qdrant-client`, `litellm` (`[rag]`); `ragas` (`[eval]`)
- **Tooling & Quality:** `uv`, Ruff, Pyright, Pytest, `pytest-cov`, GitHub Actions, Docker

---

## Performance and Benchmarks

Measured offline on the **synthetic 12-document, 32-case corpus** (`datasets/synthetic/corpus.jsonl` & `dataset.jsonl`) via `uv run python scripts/run_benchmark.py` (using deterministic feature-hashing vectors rather than neural embeddings):

| Reference Configuration | Recall@5 | MRR | nDCG@5 | Evidence Coverage | Run Time |
|---|---:|---:|---:|---:|---:|
| 1. Keyword (BM25-style) | `1.0000` | `0.9833` | `0.9636` | `0.9745` | `115.80 ms` |
| 2. Vector (64-dim Hash Cosine) | `0.8500` | `0.7511` | `0.7683` | `0.8273` | `90.36 ms` |
| 3. Hybrid (Keyword + Vector) | `1.0000` | `0.9833` | `0.9632` | `0.9745` | `89.13 ms` |
| 4. Hybrid + Reranker (`rerank_top_k=4`) | `0.9778` | `0.9833` | `0.9508` | `0.9509` | `95.16 ms` |
| 5. Deliberately Degraded | `0.6667` | `0.7000` | `0.6517` | `0.4847` | `74.85 ms` |

- **Identical-run self-check:** `PASS`, `0 / 32` regressed queries (`0.0%` false-positive rate), comparison `45.41 ms`.
- **Degraded vs. baseline detection:** `FAIL`, `26 / 32` regressed queries flagged, `126` diagnostic findings, `8` policy violations, comparison `49.12 ms`, standalone HTML report (`295,081` bytes) rendered in `46.01 ms`.

Full methodology and limitations are documented in [docs/benchmark.md](docs/benchmark.md).

---

## Comparison

| Capability | Retrivellum | Ragas | DeepEval | Promptfoo | Phoenix / Langfuse |
|---|---|---|---|---|---|
| **Primary Focus** | Retrieval regression & evidence diffing | RAG metric library | Pytest LLM unit tests | Prompt & red-team runner | Production OTel observability |
| **Zero-API Offline Core** | **Yes** | Judge-heavy | Judge-heavy | Partial | Local/Docker server |
| **Chunk-ID-Independent Span Alignment** | **Yes (Unicode `[start, end)`)** | No | No | No | Span tracing only |
| **Stage Drop Attribution (`rerank` / `context`)** | **Yes (15 categories)** | No | Agent trajectory | No | Manual span inspection |
| **Zero-CDN Escaped HTML Report** | **Yes** | No | Cloud oriented | Local web UI | Server UI |
| **Deterministic CI Exit Codes (`0`–`4`)** | **Yes** | Custom scripts | `pytest` exit | `--fail-on-error` | Post-hoc / SDK hooks |

See the full analysis in [docs/competitive-analysis.md](docs/competitive-analysis.md).

---

## Development Setup & Testing

```bash
git clone https://github.com/jeromeprince777/retrivellum.git
cd retrivellum
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest --cov=retrivellum
```

CI runs across `ubuntu-latest` (Python `3.11`, `3.12`, `3.13`) and `windows-latest` (Python `3.12`), executing linting, formatting, Pyright type checking, `52` automated tests (`87%` coverage on `main`), distribution builds, `pip-audit` dependency audits, and the offline RAG regression gate.

---

## Security and Privacy

- **Local-First & Zero Telemetry:** No telemetry or automatic outbound document transmission.
- **Offline Paid-Provider Blocks:** External LLMs/judges require `RETRIVELLUM_OFFLINE=false`, `RETRIVELLUM_ALLOW_PAID_INFERENCE=true`, and `explicit_opt_in=True`.
- **Untrusted-Data Defense:** Jinja2 `autoescape=True` HTML escaping, default secret/PII redaction, `yaml.safe_load` only, path-traversal and file-size bounds, and parameterized SQLite queries.

See [SECURITY.md](SECURITY.md) for vulnerability reporting and residual risks.

---

## Roadmap

- **Released (`v0.1.0`):** Deterministic schemas, validation, IR/generation metrics, Unicode span alignment, 15 stage diagnostics, YAML gates, standalone HTML/MD/JSON/Rich reports, CLI + offline demo, `TraceRecorder` SDK, lazy optional adapters, replay engine, SQLite history, and CI workflows.
- **Planned (`v0.2.x`):** OpenTelemetry trace ingestion, custom evaluator plugins, and community integration recipes ([#22](https://github.com/jeromeprince777/retrivellum/issues/22), [#23](https://github.com/jeromeprince777/retrivellum/issues/23), [#24](https://github.com/jeromeprince777/retrivellum/issues/24)).

See [ROADMAP.md](ROADMAP.md).

---

## Contributing, License & Support

- **Maintainer:** Jerome Prince ([@jeromeprince777](https://github.com/jeromeprince777)) — [GOVERNANCE.md](GOVERNANCE.md)
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- **Third-Party Notices & Citation:** [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [CITATION.cff](CITATION.cff)
- **Support & Troubleshooting:** [SUPPORT.md](SUPPORT.md) · [docs/troubleshooting.md](docs/troubleshooting.md)
- **License:** [MIT License](LICENSE)
