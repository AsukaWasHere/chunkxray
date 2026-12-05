"""Strict Pydantic evaluation dataset loader and exact document span resolver."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from chunkxray.models import Document


class ExpectedEvidence(BaseModel):
    """Ground-truth answer evidence anchored by text snippet or exact char offsets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(..., min_length=1)
    text: str | None = None
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, ge=0)
    relevance: int = Field(default=1, ge=1)

    @field_validator("doc_id")
    @classmethod
    def _normalize_doc_id(cls, value: str) -> str:
        normalized = value.replace("\\", "/").strip()
        if not normalized:
            raise ValueError("doc_id must be a non-empty path.")
        return normalized

    @model_validator(mode="after")
    def _validate_locator(self) -> ExpectedEvidence:
        has_text = self.text is not None and len(self.text.strip()) > 0
        has_start = self.start_char is not None
        has_end = self.end_char is not None

        if has_start != has_end:
            raise ValueError("start_char and end_char must both be provided together.")

        if self.start_char is not None and self.end_char is not None:
            if self.start_char >= self.end_char:
                raise ValueError(
                    f"ExpectedEvidence start_char ({self.start_char}) must be "
                    f"< end_char ({self.end_char})."
                )
        elif not has_text:
            raise ValueError(
                "ExpectedEvidence must define either non-empty 'text' or 'start_char'/'end_char'."
            )

        return self


class EvalQuery(BaseModel):
    """A single evaluation question paired with ground-truth evidence spans."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    category: str = Field(default="general", min_length=1)
    evidence: list[ExpectedEvidence] = Field(..., min_length=1)


class EvalDataset(BaseModel):
    """Top-level validated evaluation dataset loaded from YAML or JSON."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., min_length=1)
    queries: list[EvalQuery] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_unique_query_ids(self) -> EvalDataset:
        seen: set[str] = set()
        for query in self.queries:
            if query.query_id in seen:
                raise ValueError(f"Duplicate query_id detected in EvalDataset: '{query.query_id}'.")
            seen.add(query.query_id)
        return self


class ResolvedEvidence(BaseModel):
    """Ground-truth evidence resolved to exact character offsets inside a Document."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    start_char: int = Field(..., ge=0)
    end_char: int = Field(..., ge=1)
    relevance: int = Field(default=1, ge=1)
    text_preview: str

    @model_validator(mode="after")
    def _validate_span(self) -> ResolvedEvidence:
        if self.start_char >= self.end_char:
            raise ValueError(
                f"ResolvedEvidence start_char ({self.start_char}) must be "
                f"< end_char ({self.end_char})."
            )
        return self


class ResolvedEvalQuery(BaseModel):
    """Evaluation query whose ground-truth evidence spans are resolved against documents."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    question: str
    category: str
    evidence: list[ResolvedEvidence]


def load_eval_dataset(path: Path) -> EvalDataset:
    """Load and validate an EvalDataset from a `.yaml`, `.yml`, or `.json` file."""
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset file does not exist: {path}")

    raw_text = path.read_text(encoding="utf-8-sig")
    suffix = path.suffix.lower()

    if suffix in {".yaml", ".yml"}:
        try:
            parsed: object = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML syntax in evaluation dataset {path}: {exc}") from exc
    elif suffix == ".json":
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON syntax in evaluation dataset {path}: {exc}") from exc
    else:
        raise ValueError(
            f"Unsupported evaluation file extension '{suffix or '<none>'}'. "
            "Use .yaml, .yml, or .json."
        )

    if not isinstance(parsed, dict):
        raise ValueError(f"Evaluation dataset in {path} must be a mapping/object at top level.")

    return EvalDataset.model_validate(parsed)


def _collapse_whitespace_with_map(text: str) -> tuple[str, list[int], list[int]]:
    """Collapse whitespace runs into single spaces while tracking start/end char maps."""
    collapsed_chars: list[str] = []
    start_map: list[int] = []
    end_map: list[int] = []
    in_space = False

    for idx, ch in enumerate(text):
        if ch.isspace():
            if not in_space and collapsed_chars:
                collapsed_chars.append(" ")
                start_map.append(idx)
                end_map.append(idx + 1)
            elif in_space and end_map:
                end_map[-1] = idx + 1
            in_space = True
        else:
            collapsed_chars.append(ch)
            start_map.append(idx)
            end_map.append(idx + 1)
            in_space = False

    if collapsed_chars and collapsed_chars[-1] == " ":
        collapsed_chars.pop()
        start_map.pop()
        end_map.pop()

    return "".join(collapsed_chars), start_map, end_map


def _find_snippet_span(
    doc_text: str,
    snippet: str,
) -> tuple[int, int, bool] | None:
    """Locate *snippet* in *doc_text* -> (start, end, is_ambiguous), with whitespace fallback."""
    exact_idx = doc_text.find(snippet)
    if exact_idx != -1:
        ambiguous = doc_text.find(snippet, exact_idx + 1) != -1
        return exact_idx, exact_idx + len(snippet), ambiguous

    norm_snippet = " ".join(snippet.split())
    if not norm_snippet:
        return None

    collapsed, start_map, end_map = _collapse_whitespace_with_map(doc_text)
    norm_idx = collapsed.find(norm_snippet)
    if norm_idx == -1:
        return None

    ambiguous = collapsed.find(norm_snippet, norm_idx + 1) != -1
    orig_start = start_map[norm_idx]
    orig_end = end_map[norm_idx + len(norm_snippet) - 1]
    return orig_start, orig_end, ambiguous


def resolve_dataset_against_documents(
    dataset: EvalDataset,
    documents: Sequence[Document],
) -> tuple[list[ResolvedEvalQuery], list[str]]:
    """Resolve all query evidence snippets/offsets against ingested *documents*."""
    docs_by_id = {doc.doc_id: doc for doc in documents}
    resolved_queries: list[ResolvedEvalQuery] = []
    warnings: list[str] = []

    for query in dataset.queries:
        resolved_evidence: list[ResolvedEvidence] = []
        for ev in query.evidence:
            doc = docs_by_id.get(ev.doc_id)
            if doc is None:
                warnings.append(
                    f"Query '{query.query_id}': doc_id '{ev.doc_id}' not found "
                    "in ingested documents."
                )
                continue

            if ev.start_char is not None and ev.end_char is not None:
                if ev.end_char > len(doc.text):
                    warnings.append(
                        f"Query '{query.query_id}': explicit span [{ev.start_char}, {ev.end_char}) "
                        f"exceeds document '{ev.doc_id}' length {len(doc.text)}."
                    )
                    continue
                preview = doc.text[ev.start_char : ev.end_char][:120]
                resolved_evidence.append(
                    ResolvedEvidence(
                        doc_id=ev.doc_id,
                        start_char=ev.start_char,
                        end_char=ev.end_char,
                        relevance=ev.relevance,
                        text_preview=preview,
                    )
                )
                continue

            assert ev.text is not None
            located = _find_snippet_span(doc.text, ev.text)
            if located is None:
                warnings.append(
                    f"Query '{query.query_id}': expected text snippet not found in '{ev.doc_id}'."
                )
                continue

            start_char, end_char, is_ambiguous = located
            if is_ambiguous:
                warnings.append(
                    f"Query '{query.query_id}': snippet matched multiple times in '{ev.doc_id}'; "
                    f"resolved first match at char {start_char}."
                )
            resolved_evidence.append(
                ResolvedEvidence(
                    doc_id=ev.doc_id,
                    start_char=start_char,
                    end_char=end_char,
                    relevance=ev.relevance,
                    text_preview=doc.text[start_char:end_char][:120],
                )
            )

        if resolved_evidence:
            resolved_queries.append(
                ResolvedEvalQuery(
                    query_id=query.query_id,
                    question=query.question,
                    category=query.category,
                    evidence=resolved_evidence,
                )
            )
        else:
            warnings.append(
                f"Query '{query.query_id}': skipped because zero evidence spans resolved."
            )

    return resolved_queries, warnings
