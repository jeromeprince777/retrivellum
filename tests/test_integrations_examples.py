"""Tests for standalone framework integration examples."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from retrivellum.schemas.trace import RunTrace
from retrivellum.traces.loader import load_run_trace

_EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "examples" / "integrations" / "langchain_trace_export.py"
)


def _load_example_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("langchain_trace_export", _EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_langchain_trace_export_validates_against_run_trace(tmp_path: Path) -> None:
    module = _load_example_module()
    output_jsonl = tmp_path / "langchain_trace.jsonl"

    rc = module.main(["--output", str(output_jsonl)])
    assert rc == 0
    assert output_jsonl.is_file()

    loaded = load_run_trace(output_jsonl, base_dir=tmp_path)
    assert isinstance(loaded, RunTrace)
    assert loaded.run_id == "langchain-retriever-v1"
    assert len(loaded.queries) == 1

    query = loaded.queries[0]
    assert query.query_id == "q001"
    assert len(query.retrieved_candidates) == 2

    first = query.retrieved_candidates[0]
    assert first.document_id == "refund-policy"
    assert first.start_offset == 96
    assert first.end_offset == 96 + len(first.content_preview or "")
    assert "source_offsets" not in first.missing_fields


def test_langchain_mapping_handles_missing_offsets() -> None:
    module = _load_example_module()
    doc = module.MockDocument(
        page_content="Support hours are 09:00-18:00 UTC.",
        metadata={"document_id": "support-handbook", "score": 0.64},
    )
    candidates = module.langchain_docs_to_candidates([doc])
    assert len(candidates) == 1
    assert candidates[0].document_id == "support-handbook"
    assert candidates[0].start_offset is None
    assert candidates[0].end_offset is None
    assert "source_offsets" in candidates[0].missing_fields
