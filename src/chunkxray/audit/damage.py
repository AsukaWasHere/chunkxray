"""Deterministic structural damage auditor for ChunkXRay."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import median

from chunkxray.chunkers import ChunkerConfig, get_chunker
from chunkxray.ingest.blocks import find_sentence_spans, scan_structural_blocks
from chunkxray.models import (
    BlockKind,
    Chunk,
    DamageEvent,
    DamageKind,
    DamageSeverity,
    Document,
    StrategyAuditReport,
    StructuralBlock,
)

WEIGHT_BROKEN_TABLE = 10.0
WEIGHT_SPLIT_CODE_BLOCK = 8.0
WEIGHT_ORPHANED_HEADING = 5.0
WEIGHT_MID_SENTENCE_CUT = 2.0
WEIGHT_OVERSIZED_CHUNK = 2.0
WEIGHT_TINY_CHUNK = 1.0


def compute_damage_score(
    *,
    broken_tables: int,
    split_code_blocks: int,
    orphaned_headings: int,
    mid_sentence_cuts: int,
    tiny_chunks: int,
    oversized_chunks: int,
) -> float:
    """Compute transparent composite structural damage score (0.0 = zero damage)."""
    return (
        broken_tables * WEIGHT_BROKEN_TABLE
        + split_code_blocks * WEIGHT_SPLIT_CODE_BLOCK
        + orphaned_headings * WEIGHT_ORPHANED_HEADING
        + mid_sentence_cuts * WEIGHT_MID_SENTENCE_CUT
        + oversized_chunks * WEIGHT_OVERSIZED_CHUNK
        + tiny_chunks * WEIGHT_TINY_CHUNK
    )


def _first_internal_cut(
    block_start: int,
    block_end: int,
    overlapping: Sequence[Chunk],
) -> int:
    """Return earliest chunk boundary strictly inside (block_start, block_end)."""
    cuts: list[int] = []
    for chunk in overlapping:
        if block_start < chunk.start_char < block_end:
            cuts.append(chunk.start_char)
        if block_start < chunk.end_char < block_end:
            cuts.append(chunk.end_char)
    return min(cuts) if cuts else block_start


def _is_clean_table_row_split(
    doc_text: str,
    block: StructuralBlock,
    overlapping: Sequence[Chunk],
) -> bool:
    """Return True if an oversized table was cleanly row-split with preserved headers."""
    if len(overlapping) < 2:
        return False
    if not all(chunk.split_table_with_header for chunk in overlapping[1:]):
        return False
    for chunk in overlapping:
        if chunk.start_char > block.start_char and doc_text[chunk.start_char - 1] != "\n":
            return False
        if chunk.end_char < block.end_char and doc_text[chunk.end_char] != "\n":
            return False
    return True


def audit_document_chunks(
    doc: Document,
    chunks: Sequence[Chunk],
    config: ChunkerConfig,
    *,
    min_healthy_chars: int = 80,
) -> list[DamageEvent]:
    """Audit *chunks* against *doc* structural blocks and sentence boundaries."""
    if not doc.text.strip():
        return []

    blocks = doc.blocks if doc.blocks else scan_structural_blocks(doc.text, doc.pages)
    events: list[DamageEvent] = []
    strategy_name = chunks[0].strategy if chunks else "unknown"
    max_healthy_chars = config.resolved_max_atomic_chars

    # 1. Broken tables & 2. Split code blocks
    for block in blocks:
        if block.kind not in (BlockKind.TABLE, BlockKind.CODE_FENCE):
            continue

        overlapping = [
            c for c in chunks if c.start_char < block.end_char and c.end_char > block.start_char
        ]
        is_contained = any(
            c.start_char <= block.start_char and c.end_char >= block.end_char for c in overlapping
        )
        if is_contained:
            continue

        if block.kind is BlockKind.TABLE:
            if _is_clean_table_row_split(doc.text, block, overlapping):
                continue
            cut_char = _first_internal_cut(block.start_char, block.end_char, overlapping)
            affected_ids = [c.chunk_id for c in overlapping]
            events.append(
                DamageEvent(
                    doc_id=doc.doc_id,
                    strategy=strategy_name,
                    kind=DamageKind.BROKEN_TABLE,
                    severity=DamageSeverity.HIGH,
                    cut_char=cut_char,
                    block_start=block.start_char,
                    block_end=block.end_char,
                    chunk_ids=affected_ids,
                    explanation=(
                        f"Table (chars {block.start_char}..{block.end_char}) sliced at char "
                        f"{cut_char} across {', '.join(affected_ids) or 'no chunks'}."
                    ),
                )
            )
        else:
            cut_char = _first_internal_cut(block.start_char, block.end_char, overlapping)
            affected_ids = [c.chunk_id for c in overlapping]
            events.append(
                DamageEvent(
                    doc_id=doc.doc_id,
                    strategy=strategy_name,
                    kind=DamageKind.SPLIT_CODE_BLOCK,
                    severity=DamageSeverity.HIGH,
                    cut_char=cut_char,
                    block_start=block.start_char,
                    block_end=block.end_char,
                    chunk_ids=affected_ids,
                    explanation=(
                        f"Code fence (chars {block.start_char}..{block.end_char}) split at char "
                        f"{cut_char} across {', '.join(affected_ids) or 'no chunks'}."
                    ),
                )
            )

    # 3. Orphaned headings (skip only if heading is the final block of the document)
    for block_idx, block in enumerate(blocks):
        if block.kind is not BlockKind.HEADING or block_idx == len(blocks) - 1:
            continue

        overlapping = [
            c for c in chunks if c.start_char < block.end_char and c.end_char > block.start_char
        ]
        stranded_chunks: list[Chunk] = []
        for chunk in overlapping:
            tail_start = min(block.end_char, chunk.end_char)
            if doc.text[tail_start : chunk.end_char].strip() == "":
                stranded_chunks.append(chunk)

        if stranded_chunks:
            cut_char = stranded_chunks[0].end_char
            affected_ids = [c.chunk_id for c in stranded_chunks]
            heading_preview = " ".join(doc.text[block.start_char : block.end_char].split())
            events.append(
                DamageEvent(
                    doc_id=doc.doc_id,
                    strategy=strategy_name,
                    kind=DamageKind.ORPHANED_HEADING,
                    severity=DamageSeverity.MEDIUM,
                    cut_char=cut_char,
                    block_start=block.start_char,
                    block_end=block.end_char,
                    chunk_ids=affected_ids,
                    explanation=(
                        f"Heading '{heading_preview}' stranded at end of "
                        f"{', '.join(affected_ids)} (char {cut_char}) with no trailing body."
                    ),
                )
            )

    # 4. Mid-sentence cuts inside prose (excluding tables, code fences, and headings)
    protected_ranges = [
        (b.start_char, b.end_char)
        for b in blocks
        if b.kind in (BlockKind.TABLE, BlockKind.CODE_FENCE, BlockKind.HEADING)
    ]
    prose_sentences = [
        (s_start, s_end)
        for s_start, s_end in find_sentence_spans(doc.text)
        if not any(p_start <= s_start and s_end <= p_end for p_start, p_end in protected_ranges)
    ]

    cuts_by_offset: dict[int, tuple[int, int, list[str]]] = {}
    for chunk in chunks:
        for boundary in (chunk.start_char, chunk.end_char):
            for s_start, s_end in prose_sentences:
                if s_start < boundary < s_end:
                    if boundary not in cuts_by_offset:
                        cuts_by_offset[boundary] = (s_start, s_end, [chunk.chunk_id])
                    else:
                        existing_ids = cuts_by_offset[boundary][2]
                        if chunk.chunk_id not in existing_ids:
                            existing_ids.append(chunk.chunk_id)
                    break

    for cut_char in sorted(cuts_by_offset):
        s_start, s_end, affected_ids = cuts_by_offset[cut_char]
        events.append(
            DamageEvent(
                doc_id=doc.doc_id,
                strategy=strategy_name,
                kind=DamageKind.MID_SENTENCE_CUT,
                severity=DamageSeverity.MEDIUM,
                cut_char=cut_char,
                block_start=s_start,
                block_end=s_end,
                chunk_ids=affected_ids,
                explanation=(
                    f"Sentence (chars {s_start}..{s_end}) cut mid-sentence at char "
                    f"{cut_char} ({', '.join(affected_ids)})."
                ),
            )
        )

    # 5. Tiny & oversized chunks
    allow_tiny_check = doc.char_count >= min_healthy_chars
    for chunk in chunks:
        if allow_tiny_check and chunk.char_count < min_healthy_chars:
            events.append(
                DamageEvent(
                    doc_id=doc.doc_id,
                    strategy=strategy_name,
                    kind=DamageKind.TINY_CHUNK,
                    severity=DamageSeverity.LOW,
                    cut_char=chunk.start_char,
                    block_start=chunk.start_char,
                    block_end=chunk.end_char,
                    chunk_ids=[chunk.chunk_id],
                    explanation=(
                        f"Chunk {chunk.chunk_id} has only {chunk.char_count} chars "
                        f"(< {min_healthy_chars} healthy minimum)."
                    ),
                )
            )
        if chunk.char_count > max_healthy_chars:
            events.append(
                DamageEvent(
                    doc_id=doc.doc_id,
                    strategy=strategy_name,
                    kind=DamageKind.OVERSIZED_CHUNK,
                    severity=DamageSeverity.MEDIUM,
                    cut_char=chunk.end_char,
                    block_start=chunk.start_char,
                    block_end=chunk.end_char,
                    chunk_ids=[chunk.chunk_id],
                    explanation=(
                        f"Chunk {chunk.chunk_id} has {chunk.char_count} chars "
                        f"(> {max_healthy_chars} healthy maximum)."
                    ),
                )
            )

    return events


def audit_corpus(
    documents: Sequence[Document],
    strategies: Sequence[str],
    config: ChunkerConfig,
    *,
    min_healthy_chars: int = 80,
) -> list[StrategyAuditReport]:
    """Run structural damage audit across *strategies* and rank lowest damage first."""
    reports: list[StrategyAuditReport] = []

    total_tables = 0
    total_code_blocks = 0
    total_headings = 0
    for doc in documents:
        blocks = doc.blocks if doc.blocks else scan_structural_blocks(doc.text, doc.pages)
        total_tables += sum(1 for b in blocks if b.kind is BlockKind.TABLE)
        total_code_blocks += sum(1 for b in blocks if b.kind is BlockKind.CODE_FENCE)
        total_headings += sum(1 for b in blocks if b.kind is BlockKind.HEADING)

    for strategy_name in strategies:
        chunker = get_chunker(strategy_name, config=config)
        all_chunks: list[Chunk] = []
        all_events: list[DamageEvent] = []

        for doc in documents:
            doc_chunks = chunker.chunk(doc)
            all_chunks.extend(doc_chunks)
            all_events.extend(
                audit_document_chunks(
                    doc,
                    doc_chunks,
                    config,
                    min_healthy_chars=min_healthy_chars,
                )
            )

        char_lengths = [c.char_count for c in all_chunks]
        total_chunks = len(all_chunks)
        avg_chars = round(sum(char_lengths) / total_chunks, 2) if total_chunks else 0.0
        min_chars = min(char_lengths) if char_lengths else 0
        max_chars = max(char_lengths) if char_lengths else 0
        median_chars = float(median(char_lengths)) if char_lengths else 0.0
        avg_est_tokens = (
            round(sum(c.est_tokens for c in all_chunks) / total_chunks, 2) if total_chunks else 0.0
        )

        broken_tables = sum(1 for e in all_events if e.kind is DamageKind.BROKEN_TABLE)
        split_code_blocks = sum(1 for e in all_events if e.kind is DamageKind.SPLIT_CODE_BLOCK)
        orphaned_headings = sum(1 for e in all_events if e.kind is DamageKind.ORPHANED_HEADING)
        mid_sentence_cuts = sum(1 for e in all_events if e.kind is DamageKind.MID_SENTENCE_CUT)
        tiny_chunks = sum(1 for e in all_events if e.kind is DamageKind.TINY_CHUNK)
        oversized_chunks = sum(1 for e in all_events if e.kind is DamageKind.OVERSIZED_CHUNK)

        score = compute_damage_score(
            broken_tables=broken_tables,
            split_code_blocks=split_code_blocks,
            orphaned_headings=orphaned_headings,
            mid_sentence_cuts=mid_sentence_cuts,
            tiny_chunks=tiny_chunks,
            oversized_chunks=oversized_chunks,
        )

        reports.append(
            StrategyAuditReport(
                strategy=chunker.name,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                total_docs=len(documents),
                total_chunks=total_chunks,
                avg_chars=avg_chars,
                min_chars=min_chars,
                max_chars=max_chars,
                median_chars=median_chars,
                avg_est_tokens=avg_est_tokens,
                broken_tables=broken_tables,
                total_tables=total_tables,
                split_code_blocks=split_code_blocks,
                total_code_blocks=total_code_blocks,
                orphaned_headings=orphaned_headings,
                total_headings=total_headings,
                mid_sentence_cuts=mid_sentence_cuts,
                tiny_chunks=tiny_chunks,
                oversized_chunks=oversized_chunks,
                damage_score=score,
                events=all_events,
            )
        )

    reports.sort(key=lambda r: (r.damage_score, r.total_chunks, r.strategy))
    return reports
