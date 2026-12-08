"""Execute the documented mapping without adding LlamaIndex to the test dependencies."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from retrivellum.traces.loader import load_run_trace


def test_llamaindex_recipe_preserves_source_offsets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = Path(__file__).resolve().parents[2] / "docs" / "integrations.md"
    _, recipe_header, recipe = docs.read_text(encoding="utf-8").partition(
        "### LlamaIndex: Preserve source offsets"
    )
    assert recipe_header, "The integration guide needs an executable LlamaIndex mapping"
    snippet = recipe.split("```python\n", 1)[1].split("```", 1)[0]
    text = "café"
    nodes_with_scores = [
        SimpleNamespace(
            node=SimpleNamespace(
                node_id="chunk-a",
                ref_doc_id="article-a",
                start_char_idx=0,
                end_char_idx=len(text),
                text=text,
            ),
            score=0.0,
        ),
        SimpleNamespace(
            node=SimpleNamespace(
                node_id="chunk-b",
                ref_doc_id="article-b",
                start_char_idx=3,
                end_char_idx=None,
                text="excerpt",
            ),
            score=None,
        ),
    ]
    monkeypatch.chdir(tmp_path)
    exec(compile(snippet, str(docs), "exec"), {"nodes_with_scores": nodes_with_scores})

    trace = load_run_trace(tmp_path / "llamaindex-trace.jsonl")
    first, second = trace.queries[0].retrieved_candidates
    assert (first.chunk_id, first.document_id, first.start_offset, first.end_offset) == (
        "chunk-a",
        "article-a",
        0,
        4,
    )
    assert first.retrieval_score == 0.0
    assert "source_offsets" not in first.missing_fields
    assert (second.start_offset, second.end_offset) == (None, None)
    assert "source_offsets" in second.missing_fields
