"""Unit tests for the YAML/JSON evaluation dataset loader and span resolver."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from chunkxray.eval import load_eval_dataset, resolve_dataset_against_documents
from chunkxray.models import DocFormat, Document, PageSpan


def _make_doc(doc_id: str, text: str) -> Document:
    return Document(
        doc_id=doc_id,
        source_path=f"D:/synthetic/{doc_id}",
        format=DocFormat.MARKDOWN,
        text=text,
        char_count=len(text),
        line_count=len(text.splitlines()),
        word_count=len(text.split()),
        pages=[PageSpan(page_number=1, start_char=0, end_char=len(text))],
        blocks=[],
    )


def test_load_yaml_and_json_eval_datasets(tmp_path: Path) -> None:
    """Dataset loader parses valid .yaml and .json files cleanly."""
    yaml_path = tmp_path / "eval.yaml"
    yaml_path.write_text(
        "name: rag-bench\n"
        "queries:\n"
        "  - query_id: q1\n"
        "    question: What triggers ERR_4092?\n"
        "    category: exact_keyword\n"
        "    evidence:\n"
        "      - doc_id: guide\\runbook.md\n"
        "        text: ERR_4092 happens on queue overflow\n"
        "        relevance: 2\n",
        encoding="utf-8",
    )
    ds_yaml = load_eval_dataset(yaml_path)
    assert ds_yaml.name == "rag-bench"
    assert len(ds_yaml.queries) == 1
    assert ds_yaml.queries[0].evidence[0].doc_id == "guide/runbook.md"
    assert ds_yaml.queries[0].evidence[0].relevance == 2

    json_path = tmp_path / "eval.json"
    json_path.write_text(
        json.dumps(
            {
                "name": "rag-bench-json",
                "queries": [
                    {
                        "query_id": "q2",
                        "question": "Default port?",
                        "evidence": [{"doc_id": "db.md", "start_char": 0, "end_char": 12}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ds_json = load_eval_dataset(json_path)
    assert ds_json.name == "rag-bench-json"
    assert ds_json.queries[0].category == "general"


def test_eval_dataset_rejects_unknown_fields_duplicates_and_bad_locators(tmp_path: Path) -> None:
    """Validation rejects extra keys, duplicate query_id, empty evidence, and partial spans."""
    bad_extra = tmp_path / "extra.yaml"
    bad_extra.write_text(
        "name: bad\n"
        "typo_key: true\n"
        "queries:\n"
        "  - query_id: q1\n"
        "    question: Q?\n"
        "    evidence:\n"
        "      - doc_id: a.md\n"
        "        text: hello\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_eval_dataset(bad_extra)

    bad_dup = tmp_path / "dup.yaml"
    bad_dup.write_text(
        "name: dup\n"
        "queries:\n"
        "  - query_id: q1\n"
        "    question: Q1?\n"
        "    evidence:\n"
        "      - doc_id: a.md\n"
        "        text: alpha\n"
        "  - query_id: q1\n"
        "    question: Q2?\n"
        "    evidence:\n"
        "      - doc_id: a.md\n"
        "        text: beta\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="Duplicate query_id"):
        load_eval_dataset(bad_dup)

    bad_partial = tmp_path / "partial.yaml"
    bad_partial.write_text(
        "name: partial\n"
        "queries:\n"
        "  - query_id: q1\n"
        "    question: Q?\n"
        "    evidence:\n"
        "      - doc_id: a.md\n"
        "        start_char: 5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="start_char and end_char"):
        load_eval_dataset(bad_partial)


def test_resolve_dataset_snippets_whitespace_fallback_and_warnings(tmp_path: Path) -> None:
    """Resolver finds exact/whitespace-normalized snippets and warns on missing docs/texts."""
    doc = _make_doc(
        "docs/spec.md",
        "Intro text.\n\nSet   max_retries=5\nwhen   HTTP 503 occurs.\n\nRepeated tag.",
    )
    eval_path = tmp_path / "resolve.yaml"
    eval_path.write_text(
        "name: resolve-test\n"
        "queries:\n"
        "  - query_id: q_exact\n"
        "    question: Intro?\n"
        "    evidence:\n"
        "      - doc_id: docs/spec.md\n"
        "        text: Intro text.\n"
        "  - query_id: q_ws\n"
        "    question: Retries?\n"
        "    evidence:\n"
        "      - doc_id: docs/spec.md\n"
        "        text: Set max_retries=5 when HTTP 503 occurs.\n"
        "  - query_id: q_missing_doc\n"
        "    question: Missing doc?\n"
        "    evidence:\n"
        "      - doc_id: docs/nope.md\n"
        "        text: anything\n"
        "  - query_id: q_missing_text\n"
        "    question: Missing snippet?\n"
        "    evidence:\n"
        "      - doc_id: docs/spec.md\n"
        "        text: completely absent sentence\n",
        encoding="utf-8",
    )

    dataset = load_eval_dataset(eval_path)
    resolved, warnings = resolve_dataset_against_documents(dataset, [doc])

    assert [q.query_id for q in resolved] == ["q_exact", "q_ws"]
    ev_exact = resolved[0].evidence[0]
    assert doc.text[ev_exact.start_char : ev_exact.end_char] == "Intro text."

    ev_ws = resolved[1].evidence[0]
    assert (
        doc.text[ev_ws.start_char : ev_ws.end_char]
        == "Set   max_retries=5\nwhen   HTTP 503 occurs."
    )

    assert any("nope.md" in w for w in warnings)
    assert any("not found in 'docs/spec.md'" in w for w in warnings)
