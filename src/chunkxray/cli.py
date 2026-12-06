"""Typer CLI entrypoint for ChunkXRay."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from chunkxray import APP_TAGLINE, version_banner
from chunkxray.audit import audit_corpus, audit_document_chunks
from chunkxray.chunkers import ChunkerConfig, get_chunker
from chunkxray.eval import (
    ExperimentConfig,
    XRayDocumentContext,
    diagnose_queries,
    evaluate_ci_gates,
    load_eval_dataset,
    resolve_dataset_against_documents,
    run_experiment,
    run_experiment_with_context,
)
from chunkxray.ingest.loader import load_documents
from chunkxray.models import BlockKind, Chunk, DamageEvent, RetrievedHit
from chunkxray.report import (
    format_experiment_json,
    render_experiment_leaderboard,
    write_experiment_json,
    write_web_bundle_json,
    write_xray_html,
)
from chunkxray.retrieval import (
    DEFAULT_CACHE_DIR,
    DEFAULT_FASTEMBED_MODEL,
    DEFAULT_RERANKER_MODEL,
    Bm25Retriever,
    DenseRetriever,
    EmbeddingBackend,
    EmbeddingCache,
    FastEmbedBackend,
    FastEmbedRerankerBackend,
    HashEmbedder,
    HybridRetriever,
    MockRerankerBackend,
    RerankedRetriever,
    RerankerBackend,
)

app = typer.Typer(
    name="chunkxray",
    help=f"ChunkXRay — {APP_TAGLINE}",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(version_banner())
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the ChunkXRay version and exit.",
        ),
    ] = False,
) -> None:
    """ChunkXRay command-line interface."""
    _ = version


@app.command("inspect")
def inspect_cmd(
    path: Annotated[Path, typer.Argument(help="File or directory path to inspect.")],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit strictly valid JSON to stdout."),
    ] = False,
    max_file_mb: Annotated[
        int,
        typer.Option("--max-file-mb", min=1, help="Maximum size per file in MiB."),
    ] = 50,
) -> None:
    """Inspect supported documents and report normalized metrics."""
    try:
        bundle = load_documents(path, max_file_mb=max_file_mb)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        print(bundle.model_dump_json(indent=2))
        return

    console = Console()
    if bundle.documents:
        table = Table(title=f"ChunkXRay Inspect: {path.as_posix()}")
        table.add_column("Document ID", style="cyan", no_wrap=True)
        table.add_column("Format", style="magenta")
        table.add_column("Chars", justify="right")
        table.add_column("Words", justify="right")
        table.add_column("Lines", justify="right")
        table.add_column("Pages", justify="right")
        table.add_column("Headings", justify="right")
        table.add_column("Tables", justify="right")
        table.add_column("Code Blocks", justify="right")

        for doc in bundle.documents:
            headings = sum(1 for b in doc.blocks if b.kind is BlockKind.HEADING)
            tables = sum(1 for b in doc.blocks if b.kind is BlockKind.TABLE)
            code_blocks = sum(1 for b in doc.blocks if b.kind is BlockKind.CODE_FENCE)
            table.add_row(
                doc.doc_id,
                doc.format.value,
                str(doc.char_count),
                str(doc.word_count),
                str(doc.line_count),
                str(len(doc.pages)),
                str(headings),
                str(tables),
                str(code_blocks),
            )
        console.print(table)
    else:
        console.print(f"[yellow]No supported documents found at {path.as_posix()}.[/yellow]")

    if bundle.skipped:
        warn_table = Table(title="Skipped / Warnings")
        warn_table.add_column("Path", style="yellow")
        warn_table.add_column("Reason")
        for warning in bundle.skipped:
            warn_table.add_row(warning.path, warning.reason)
        console.print(warn_table)


def _not_implemented(command_name: str) -> None:
    typer.echo(f"'{command_name}' is not yet implemented.", err=True)
    raise typer.Exit(code=2)


@app.command("slice")
def slice_cmd(
    path: Annotated[Path, typer.Argument(help="File or directory path to chunk.")],
    strategy: Annotated[
        str,
        typer.Option(
            "--strategy", help="Chunking strategy (fixed, recursive, sentence, structure)."
        ),
    ] = "recursive",
    chunk_size: Annotated[
        int,
        typer.Option("--chunk-size", min=50, help="Maximum chunk size in characters."),
    ] = 500,
    overlap: Annotated[
        int,
        typer.Option("--overlap", min=0, help="Target overlap between adjacent chunks."),
    ] = 50,
    max_file_mb: Annotated[
        int,
        typer.Option("--max-file-mb", min=1, help="Maximum size per file in MiB."),
    ] = 50,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit strictly valid JSON to stdout."),
    ] = False,
) -> None:
    """Slice documents using a chunking strategy and display exact offset spans."""
    try:
        config = ChunkerConfig(chunk_size=chunk_size, chunk_overlap=overlap)
        chunker = get_chunker(strategy, config=config)
        bundle = load_documents(path, max_file_mb=max_file_mb)
    except (FileNotFoundError, ValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    all_chunks: list[Chunk] = []
    for doc in bundle.documents:
        all_chunks.extend(chunker.chunk(doc))

    if json_output:
        payload = {
            "strategy": chunker.name,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "chunks": [chunk.model_dump() for chunk in all_chunks],
            "skipped": [warning.model_dump() for warning in bundle.skipped],
        }
        print(json.dumps(payload, indent=2))
        return

    console = Console()
    if all_chunks:
        table = Table(
            title=(
                f"ChunkXRay Slice ({chunker.name}, size={config.chunk_size}, "
                f"overlap={config.chunk_overlap})"
            )
        )
        table.add_column("Chunk ID", style="cyan", no_wrap=True)
        table.add_column("Pages", justify="center")
        table.add_column("Offsets", justify="right")
        table.add_column("Chars", justify="right")
        table.add_column("~Tokens", justify="right")
        table.add_column("Preview")

        for chunk in all_chunks:
            preview = " ".join(chunk.text.split())
            if len(preview) > 56:
                preview = f"{preview[:53]}..."
            pages_label = ",".join(str(p) for p in chunk.page_numbers) or "-"
            table.add_row(
                chunk.chunk_id,
                pages_label,
                f"{chunk.start_char}..{chunk.end_char}",
                str(chunk.char_count),
                str(chunk.est_tokens),
                preview,
            )
        console.print(table)
    else:
        console.print(f"[yellow]No chunks produced for {path.as_posix()}.[/yellow]")

    if bundle.skipped:
        warn_table = Table(title="Skipped / Warnings")
        warn_table.add_column("Path", style="yellow")
        warn_table.add_column("Reason")
        for warning in bundle.skipped:
            warn_table.add_row(warning.path, warning.reason)
        console.print(warn_table)


def _score_style(score: float) -> str:
    if score == 0.0:
        return "bold green"
    if score < 15.0:
        return "yellow"
    return "bold red"


def _count_style(value: int) -> str:
    return "green" if value == 0 else "red"


@app.command("audit")
def audit_cmd(
    path: Annotated[Path, typer.Argument(help="File or directory path to audit.")],
    strategies: Annotated[
        str,
        typer.Option(
            "--strategies",
            help="Comma-separated chunking strategies to compare.",
        ),
    ] = "fixed,recursive,sentence,structure",
    chunk_size: Annotated[
        int,
        typer.Option("--chunk-size", min=50, help="Maximum chunk size in characters."),
    ] = 500,
    overlap: Annotated[
        int,
        typer.Option("--overlap", min=0, help="Target overlap between adjacent chunks."),
    ] = 50,
    min_healthy_chars: Annotated[
        int,
        typer.Option("--min-healthy-chars", min=1, help="Minimum healthy chunk size in chars."),
    ] = 80,
    max_file_mb: Annotated[
        int,
        typer.Option("--max-file-mb", min=1, help="Maximum size per file in MiB."),
    ] = 50,
    show_events: Annotated[
        bool,
        typer.Option("--show-events", help="Print detailed structural damage events."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit strictly valid JSON to stdout."),
    ] = False,
) -> None:
    """Audit structural chunking damage across multiple chunking strategies."""
    strategy_list = [part.strip() for part in strategies.split(",") if part.strip()]
    if not strategy_list:
        typer.echo("Error: --strategies must contain at least one strategy name.", err=True)
        raise typer.Exit(code=1)

    try:
        config = ChunkerConfig(chunk_size=chunk_size, chunk_overlap=overlap)
        bundle = load_documents(path, max_file_mb=max_file_mb)
        reports = audit_corpus(
            bundle.documents,
            strategy_list,
            config,
            min_healthy_chars=min_healthy_chars,
        )
    except (FileNotFoundError, ValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        payload = {
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "min_healthy_chars": min_healthy_chars,
            "reports": [report.model_dump() for report in reports],
            "skipped": [warning.model_dump() for warning in bundle.skipped],
        }
        print(json.dumps(payload, indent=2))
        return

    console = Console()
    table = Table(
        title=(
            f"ChunkXRay Structural Audit: {path.as_posix()} "
            f"(size={config.chunk_size}, overlap={config.chunk_overlap})"
        )
    )
    table.add_column("Strategy", style="cyan", no_wrap=True)
    table.add_column("Chunks", justify="right")
    table.add_column("Avg Chars", justify="right")
    table.add_column("Broken Tables", justify="right")
    table.add_column("Split Code", justify="right")
    table.add_column("Orphan Headings", justify="right")
    table.add_column("Mid-Sent Cuts", justify="right")
    table.add_column("Tiny", justify="right")
    table.add_column("Oversized", justify="right")
    table.add_column("Damage Score", justify="right")

    for report in reports:
        table.add_row(
            report.strategy,
            str(report.total_chunks),
            f"{report.avg_chars:.1f}",
            f"[{_count_style(report.broken_tables)}]{report.broken_tables}[/]",
            f"[{_count_style(report.split_code_blocks)}]{report.split_code_blocks}[/]",
            f"[{_count_style(report.orphaned_headings)}]{report.orphaned_headings}[/]",
            f"[{_count_style(report.mid_sentence_cuts)}]{report.mid_sentence_cuts}[/]",
            f"[{_count_style(report.tiny_chunks)}]{report.tiny_chunks}[/]",
            f"[{_count_style(report.oversized_chunks)}]{report.oversized_chunks}[/]",
            f"[{_score_style(report.damage_score)}]{report.damage_score:.1f}[/]",
        )
    console.print(table)

    if show_events:
        all_events = [event for report in reports for event in report.events]
        if all_events:
            ev_table = Table(title="Damage Events (Top 30)")
            ev_table.add_column("Strategy", style="cyan", no_wrap=True)
            ev_table.add_column("Doc ID", no_wrap=True)
            ev_table.add_column("Kind", style="magenta")
            ev_table.add_column("Severity")
            ev_table.add_column("Cut Char", justify="right")
            ev_table.add_column("Explanation")
            for event in all_events[:30]:
                ev_table.add_row(
                    event.strategy,
                    event.doc_id,
                    event.kind.value,
                    event.severity.value,
                    str(event.cut_char),
                    event.explanation,
                )
            console.print(ev_table)
        else:
            console.print("[green]Zero structural damage events detected.[/green]")

    if bundle.skipped:
        warn_table = Table(title="Skipped / Warnings")
        warn_table.add_column("Path", style="yellow")
        warn_table.add_column("Reason")
        for warning in bundle.skipped:
            warn_table.add_row(warning.path, warning.reason)
        console.print(warn_table)


@app.command("search")
def search_cmd(
    path: Annotated[Path, typer.Argument(help="File or directory path to search.")],
    query: Annotated[str, typer.Argument(help="Search query.")],
    strategy: Annotated[
        str,
        typer.Option(
            "--strategy",
            help="Chunking strategy (fixed, recursive, sentence, structure).",
        ),
    ] = "structure",
    retriever_name: Annotated[
        str,
        typer.Option("--retriever", help="Retrieval engine (bm25, dense, hybrid, or rerank)."),
    ] = "bm25",
    model: Annotated[
        str,
        typer.Option(
            "--model",
            help="Dense embedding model (e.g. BAAI/bge-small-en-v1.5 or hash).",
        ),
    ] = DEFAULT_FASTEMBED_MODEL,
    reranker_model: Annotated[
        str,
        typer.Option(
            "--reranker-model",
            help="Stage-2 reranker model (e.g. Xenova/ms-marco-MiniLM-L-6-v2 or mock).",
        ),
    ] = DEFAULT_RERANKER_MODEL,
    cache_dir: Annotated[
        Path,
        typer.Option("--cache-dir", help="Disk directory for SQLite embedding cache."),
    ] = DEFAULT_CACHE_DIR,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Disable disk embedding cache for dense search."),
    ] = False,
    chunk_size: Annotated[
        int,
        typer.Option("--chunk-size", min=50, help="Maximum chunk size in characters."),
    ] = 500,
    overlap: Annotated[
        int,
        typer.Option("--overlap", min=0, help="Target overlap between adjacent chunks."),
    ] = 50,
    top_k: Annotated[
        int,
        typer.Option("--top-k", min=1, help="Maximum number of ranked hits to return."),
    ] = 5,
    max_file_mb: Annotated[
        int,
        typer.Option("--max-file-mb", min=1, help="Maximum size per file in MiB."),
    ] = 50,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit strictly valid JSON to stdout."),
    ] = False,
) -> None:
    """Search chunked documents offline with BM25S, dense, hybrid RRF, or reranked retrieval."""
    selected_retriever = retriever_name.strip().lower()
    if selected_retriever not in {"bm25", "dense", "hybrid", "rerank"}:
        typer.echo(
            f"Error: Unknown retriever '{retriever_name}'. "
            "Expected 'bm25', 'dense', 'hybrid', or 'rerank'.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        config = ChunkerConfig(chunk_size=chunk_size, chunk_overlap=overlap)
        chunker = get_chunker(strategy, config=config)
        bundle = load_documents(path, max_file_mb=max_file_mb)
    except (FileNotFoundError, ValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    all_chunks: list[Chunk] = []
    for doc in bundle.documents:
        all_chunks.extend(chunker.chunk(doc))

    hits: list[RetrievedHit]
    index_ms: float
    search_ms: float
    active_retriever_name: str

    if selected_retriever == "bm25":
        bm25 = Bm25Retriever()
        bm25.index(all_chunks)
        hits = bm25.search(query, top_k=top_k)
        index_ms = bm25.last_index_ms
        search_ms = bm25.last_search_ms
        active_retriever_name = bm25.name
    else:
        backend: EmbeddingBackend = (
            HashEmbedder() if model.strip().lower() == "hash" else FastEmbedBackend(model)
        )
        disk_cache: EmbeddingCache | None = None if no_cache else EmbeddingCache(cache_dir)
        try:
            dense = DenseRetriever(backend=backend, cache=disk_cache)
            if selected_retriever == "dense":
                dense.index(all_chunks)
                hits = dense.search(query, top_k=top_k)
                index_ms = dense.last_index_ms
                search_ms = dense.last_search_ms
                active_retriever_name = dense.name
            elif selected_retriever == "hybrid":
                hybrid = HybridRetriever(bm25=Bm25Retriever(), dense=dense)
                hybrid.index(all_chunks)
                hits = hybrid.search(query, top_k=top_k)
                index_ms = hybrid.last_index_ms
                search_ms = hybrid.last_search_ms
                active_retriever_name = hybrid.name
            else:
                hybrid_stage1 = HybridRetriever(bm25=Bm25Retriever(), dense=dense)
                reranker_backend: RerankerBackend = (
                    MockRerankerBackend()
                    if reranker_model.strip().lower() == "mock"
                    else FastEmbedRerankerBackend(reranker_model)
                )
                reranked = RerankedRetriever(stage1=hybrid_stage1, reranker=reranker_backend)
                reranked.index(all_chunks)
                hits = reranked.search(query, top_k=top_k)
                index_ms = reranked.last_index_ms
                search_ms = reranked.last_search_ms
                active_retriever_name = reranked.name
        finally:
            if disk_cache is not None:
                disk_cache.close()

    if json_output:
        payload = {
            "query": query,
            "strategy": chunker.name,
            "retriever": active_retriever_name,
            "top_k": top_k,
            "index_ms": round(index_ms, 3),
            "search_ms": round(search_ms, 3),
            "hits": [hit.model_dump() for hit in hits],
            "skipped": [warning.model_dump() for warning in bundle.skipped],
        }
        print(json.dumps(payload, indent=2))
        return

    console = Console()
    if hits:
        chunks_by_id = {c.chunk_id: c for c in all_chunks}
        table = Table(
            title=(
                f"ChunkXRay Search ({active_retriever_name}, strategy={chunker.name}, "
                f"top_k={top_k}, query={query!r})"
            )
        )
        table.add_column("Rank", justify="right", style="bold cyan")
        table.add_column("Score", justify="right", style="green")
        table.add_column("Chunk ID", style="cyan", no_wrap=True)
        table.add_column("Doc ID", no_wrap=True)
        table.add_column("Offsets", justify="right")
        table.add_column("Preview")

        for hit in hits:
            matched_chunk = chunks_by_id[hit.chunk_id]
            preview = " ".join(matched_chunk.text.split())
            if len(preview) > 64:
                preview = f"{preview[:61]}..."
            table.add_row(
                str(hit.rank),
                f"{hit.score:.4f}",
                hit.chunk_id,
                hit.doc_id,
                f"{hit.start_char}..{hit.end_char}",
                preview,
            )
        console.print(table)
    else:
        console.print(f"[yellow]No matching hits found for {query!r}.[/yellow]")

    if bundle.skipped:
        warn_table = Table(title="Skipped / Warnings")
        warn_table.add_column("Path", style="yellow")
        warn_table.add_column("Reason")
        for warning in bundle.skipped:
            warn_table.add_row(warning.path, warning.reason)
        console.print(warn_table)


@app.command("compare")
def compare_cmd(
    docs_path: Annotated[Path, typer.Argument(help="Documents file or directory path.")],
    eval_path: Annotated[Path, typer.Argument(help="Evaluation YAML or JSON file path.")],
    strategies: Annotated[
        str,
        typer.Option("--strategies", help="Comma-separated chunking strategies."),
    ] = "fixed,recursive,sentence,structure",
    retrievers: Annotated[
        str,
        typer.Option("--retrievers", help="Comma-separated retrievers (bm25,dense,hybrid,rerank)."),
    ] = "bm25,dense,hybrid",
    chunk_size: Annotated[
        int,
        typer.Option("--chunk-size", min=50, help="Maximum chunk size in characters."),
    ] = 500,
    overlap: Annotated[
        int,
        typer.Option("--overlap", min=0, help="Target overlap between adjacent chunks."),
    ] = 50,
    top_k: Annotated[
        int,
        typer.Option("--top-k", min=1, help="Target top-K cutoff for primary evaluation."),
    ] = 5,
    min_coverage: Annotated[
        float,
        typer.Option("--min-coverage", help="Minimum evidence span overlap in (0.0, 1.0]."),
    ] = 0.5,
    model: Annotated[
        str,
        typer.Option("--model", help="Dense embedding model name."),
    ] = DEFAULT_FASTEMBED_MODEL,
    reranker_model: Annotated[
        str,
        typer.Option("--reranker-model", help="Cross-Encoder reranker model name."),
    ] = DEFAULT_RERANKER_MODEL,
    cache_dir: Annotated[
        Path,
        typer.Option("--cache-dir", help="Disk directory for SQLite embedding cache."),
    ] = DEFAULT_CACHE_DIR,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Disable SQLite embedding cache."),
    ] = False,
    mock_embeddings: Annotated[
        bool,
        typer.Option(
            "--mock-embeddings",
            help="Use deterministic HashEmbedder and MockRerankerBackend.",
        ),
    ] = False,
    min_recall: Annotated[
        float | None,
        typer.Option("--min-recall", help="CI gate minimum Recall@top_k threshold."),
    ] = None,
    min_mrr: Annotated[
        float | None,
        typer.Option("--min-mrr", help="CI gate minimum MRR threshold."),
    ] = None,
    max_damage: Annotated[
        float | None,
        typer.Option("--max-damage", help="CI gate maximum allowed structural damage score."),
    ] = None,
    gate_target: Annotated[
        str | None,
        typer.Option("--gate-target", help="Optional cell '<strategy>+<retriever>' to gate."),
    ] = None,
    max_file_mb: Annotated[
        int,
        typer.Option("--max-file-mb", min=1, help="Maximum size per file in MiB."),
    ] = 50,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit strictly valid JSON ExperimentReport to stdout."),
    ] = False,
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Write full ExperimentReport JSON to disk."),
    ] = None,
    html_out: Annotated[
        Path | None,
        typer.Option("--html-out", help="Write standalone interactive HTML X-Ray report to disk."),
    ] = None,
    web_json_out: Annotated[
        Path | None,
        typer.Option(
            "--web-json-out",
            help="Write combined report + X-Ray context JSON bundle for the Next.js viewer.",
        ),
    ] = None,
) -> None:
    """Run full Chunker x Retriever matrix benchmark with leaderboard and CI gates."""
    strategy_list = [part.strip() for part in strategies.split(",") if part.strip()]
    retriever_list = [part.strip() for part in retrievers.split(",") if part.strip()]
    err_console = Console(stderr=True)

    try:
        config = ExperimentConfig(
            strategies=strategy_list,
            retrievers=retriever_list,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            top_k=top_k,
            min_coverage=min_coverage,
            embedding_model=model,
            reranker_model=reranker_model,
            use_mock_models=mock_embeddings,
            cache_dir=None if no_cache else cache_dir,
        )
        # Validate requested strategies up front before loading files/models
        for strat_name in config.strategies:
            get_chunker(strat_name)
    except (ValidationError, ValueError) as exc:
        err_console.print(f"[red]Invalid configuration:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    try:
        bundle = load_documents(docs_path, max_file_mb=max_file_mb)
        dataset = load_eval_dataset(eval_path)
    except FileNotFoundError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except (ValidationError, ValueError) as exc:
        err_console.print(f"[red]Invalid input:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    err_console.print(
        f"Running matrix ({len(config.strategies)} strategies x "
        f"{len(config.retrievers)} retrievers)..."
    )
    xray_context: XRayDocumentContext | None = None
    if html_out is not None or web_json_out is not None:
        report, xray_context = run_experiment_with_context(bundle.documents, dataset, config)
    else:
        report = run_experiment(bundle.documents, dataset, config)

    has_gates = any(v is not None for v in (min_recall, min_mrr, max_damage, gate_target))
    if has_gates:
        gate_res = evaluate_ci_gates(
            report,
            min_recall=min_recall,
            min_mrr=min_mrr,
            max_damage=max_damage,
            gate_target=gate_target,
        )
        report = report.model_copy(update={"gate": gate_res})

    if json_out is not None:
        write_experiment_json(report, json_out)
        err_console.print(f"Saved JSON report to {json_out.as_posix()}")

    if html_out is not None:
        write_xray_html(html_out, report, xray_context)
        err_console.print(f"Saved HTML X-Ray report to {html_out.as_posix()}")

    if web_json_out is not None:
        write_web_bundle_json(web_json_out, report, xray_context)
        err_console.print(f"Saved Web X-Ray bundle JSON to {web_json_out.as_posix()}")

    if json_output:
        print(format_experiment_json(report))
    else:
        render_experiment_leaderboard(report, Console())

    if report.gate is not None and not report.gate.passed:
        raise typer.Exit(code=3)


@app.command("diagnose")
def diagnose_cmd(
    docs_path: Annotated[Path, typer.Argument(help="Documents file or directory path.")],
    eval_path: Annotated[Path, typer.Argument(help="Evaluation YAML or JSON file path.")],
    strategy: Annotated[
        str,
        typer.Option(
            "--strategy",
            help="Chunking strategy (fixed, recursive, sentence, structure).",
        ),
    ] = "fixed",
    retriever_name: Annotated[
        str,
        typer.Option("--retriever", help="Retrieval engine (bm25, dense, hybrid, or rerank)."),
    ] = "bm25",
    top_k: Annotated[
        int,
        typer.Option("--top-k", min=1, help="Target top-K cutoff for pass/fail diagnosis."),
    ] = 3,
    chunk_size: Annotated[
        int,
        typer.Option("--chunk-size", min=50, help="Maximum chunk size in characters."),
    ] = 500,
    overlap: Annotated[
        int,
        typer.Option("--overlap", min=0, help="Target overlap between adjacent chunks."),
    ] = 50,
    mock_embeddings: Annotated[
        bool,
        typer.Option(
            "--mock-embeddings",
            help="Use zero-download HashEmbedder and MockRerankerBackend.",
        ),
    ] = False,
    cache_dir: Annotated[
        Path,
        typer.Option("--cache-dir", help="Disk directory for SQLite embedding cache."),
    ] = DEFAULT_CACHE_DIR,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Disable disk embedding cache."),
    ] = False,
    max_file_mb: Annotated[
        int,
        typer.Option("--max-file-mb", min=1, help="Maximum size per file in MiB."),
    ] = 50,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit strictly valid JSON to stdout."),
    ] = False,
) -> None:
    """Diagnose per-query retrieval failures with verifiable root causes and fixes."""
    selected_retriever = retriever_name.strip().lower()
    if selected_retriever not in {"bm25", "dense", "hybrid", "rerank"}:
        typer.echo(
            f"Error: Unknown retriever '{retriever_name}'. "
            "Expected 'bm25', 'dense', 'hybrid', or 'rerank'.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        config = ChunkerConfig(chunk_size=chunk_size, chunk_overlap=overlap)
        chunker = get_chunker(strategy, config=config)
        bundle = load_documents(docs_path, max_file_mb=max_file_mb)
        dataset = load_eval_dataset(eval_path)
    except (FileNotFoundError, ValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    resolved_queries, resolve_warnings = resolve_dataset_against_documents(
        dataset, bundle.documents
    )
    resolved_ids = {q.query_id for q in resolved_queries}
    unresolved_queries = [q for q in dataset.queries if q.query_id not in resolved_ids]

    all_chunks: list[Chunk] = []
    all_damage: list[DamageEvent] = []
    for doc in bundle.documents:
        doc_chunks = chunker.chunk(doc)
        all_chunks.extend(doc_chunks)
        all_damage.extend(audit_document_chunks(doc, doc_chunks, config))

    probe_k = max(top_k, 20)
    questions = [q.question for q in resolved_queries]

    bm25_probe = Bm25Retriever()
    bm25_probe.index(all_chunks)
    bm25_results = bm25_probe.batch_search(questions, top_k=probe_k) if questions else []
    bm25_hits_by_query = {
        q.query_id: hits for q, hits in zip(resolved_queries, bm25_results, strict=True)
    }

    dense_hits_by_query: dict[str, list[RetrievedHit]] | None = None
    probe_hits_by_query: dict[str, list[RetrievedHit]]
    active_retriever_name: str

    if selected_retriever == "bm25":
        active_retriever_name = bm25_probe.name
        probe_hits_by_query = bm25_hits_by_query
        if mock_embeddings and questions:
            dense_mock = DenseRetriever(backend=HashEmbedder(), cache=None)
            dense_mock.index(all_chunks)
            dense_res = dense_mock.batch_search(questions, top_k=probe_k)
            dense_hits_by_query = {
                q.query_id: hits for q, hits in zip(resolved_queries, dense_res, strict=True)
            }
    else:
        emb_backend: EmbeddingBackend = HashEmbedder() if mock_embeddings else FastEmbedBackend()
        disk_cache: EmbeddingCache | None = None if no_cache else EmbeddingCache(cache_dir)
        try:
            dense_ret = DenseRetriever(backend=emb_backend, cache=disk_cache)
            if selected_retriever == "dense":
                dense_ret.index(all_chunks)
                res_list = dense_ret.batch_search(questions, top_k=probe_k) if questions else []
                probe_hits_by_query = {
                    q.query_id: hits for q, hits in zip(resolved_queries, res_list, strict=True)
                }
                dense_hits_by_query = probe_hits_by_query
                active_retriever_name = dense_ret.name
            elif selected_retriever == "hybrid":
                hybrid_ret = HybridRetriever(bm25=bm25_probe, dense=dense_ret)
                hybrid_ret.index(all_chunks)
                res_list = hybrid_ret.batch_search(questions, top_k=probe_k) if questions else []
                probe_hits_by_query = {
                    q.query_id: hits for q, hits in zip(resolved_queries, res_list, strict=True)
                }
                dense_res = dense_ret.batch_search(questions, top_k=probe_k) if questions else []
                dense_hits_by_query = {
                    q.query_id: hits for q, hits in zip(resolved_queries, dense_res, strict=True)
                }
                active_retriever_name = hybrid_ret.name
            else:
                hybrid_s1 = HybridRetriever(bm25=bm25_probe, dense=dense_ret)
                rerank_backend: RerankerBackend = (
                    MockRerankerBackend() if mock_embeddings else FastEmbedRerankerBackend()
                )
                rerank_ret = RerankedRetriever(stage1=hybrid_s1, reranker=rerank_backend)
                rerank_ret.index(all_chunks)
                res_list = rerank_ret.batch_search(questions, top_k=probe_k) if questions else []
                probe_hits_by_query = {
                    q.query_id: hits for q, hits in zip(resolved_queries, res_list, strict=True)
                }
                dense_res = dense_ret.batch_search(questions, top_k=probe_k) if questions else []
                dense_hits_by_query = {
                    q.query_id: hits for q, hits in zip(resolved_queries, dense_res, strict=True)
                }
                active_retriever_name = rerank_ret.name
        finally:
            if disk_cache is not None:
                disk_cache.close()

    report = diagnose_queries(
        strategy=chunker.name,
        retriever_name=active_retriever_name,
        top_k=top_k,
        documents=bundle.documents,
        chunks=all_chunks,
        damage_events=all_damage,
        resolved_queries=resolved_queries,
        probe_hits_by_query=probe_hits_by_query,
        bm25_hits_by_query=bm25_hits_by_query,
        dense_hits_by_query=dense_hits_by_query,
        unresolved_queries=unresolved_queries,
        probe_k=probe_k,
    )

    if json_output:
        print(report.model_dump_json(indent=2))
        return

    console = Console()
    summary_table = Table(
        title=(
            f"ChunkXRay Diagnose (strategy={report.strategy}, "
            f"retriever={report.retriever}, top_k={report.top_k})"
        )
    )
    summary_table.add_column("Outcome / Root Cause", style="cyan")
    summary_table.add_column("Count", justify="right")
    summary_table.add_row("[green]Passed[/]", str(report.passed_count))
    summary_table.add_row("[yellow]Degraded[/]", str(report.degraded_count))
    summary_table.add_row("[red]Failed[/]", str(report.failed_count))
    for cause_name, count in report.cause_counts.items():
        summary_table.add_row(f"Cause: {cause_name}", str(count))
    console.print(summary_table)

    for diag in report.diagnoses:
        if diag.status == "pass":
            continue
        border = "yellow" if diag.status == "degraded" else "red"
        secondary_str = (
            ", ".join(c.value for c in diag.secondary_causes) if diag.secondary_causes else "none"
        )
        body = (
            f"[bold]Question:[/bold] {diag.question}\n"
            f"[bold]Status:[/bold] {diag.status.upper()} | "
            f"[bold]Primary Cause:[/bold] {diag.primary_cause.value} | "
            f"[bold]Secondary:[/bold] {secondary_str}\n"
            f"[bold]Evidence:[/bold] {diag.evidence_summary}\n"
            f"[bold]Recommendation:[/bold] {diag.recommendation}"
        )
        console.print(
            Panel(
                body,
                title=f"{diag.query_id} ({diag.category})",
                border_style=border,
            )
        )

    if resolve_warnings or bundle.skipped:
        warn_table = Table(title="Dataset & Ingest Warnings")
        warn_table.add_column("Source", style="yellow")
        warn_table.add_column("Detail")
        for msg in resolve_warnings:
            warn_table.add_row("eval", msg)
        for warning in bundle.skipped:
            warn_table.add_row(warning.path, warning.reason)
        console.print(warn_table)


def _resolve_serve_port(port: int | None) -> int:
    """Resolve the TCP port from --port, the PORT env var, or default 8000."""
    if port is not None:
        return port
    raw = os.environ.get("PORT", "").strip()
    if not raw:
        return 8000
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise typer.BadParameter(f"Invalid PORT environment variable: '{raw}'.") from exc
    if not 1 <= parsed <= 65535:
        raise typer.BadParameter(f"PORT environment variable out of range (1-65535): {parsed}.")
    return parsed


@app.command("serve")
def serve_cmd(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind address (defaults strictly to local 127.0.0.1)."),
    ] = "127.0.0.1",
    port: Annotated[
        int | None,
        typer.Option(
            "--port",
            min=1,
            max=65535,
            help="TCP port to listen on (defaults to PORT env var or 8000).",
        ),
    ] = None,
) -> None:
    """Start the FastAPI backend powering Live Lab in the web UI."""
    import uvicorn

    from chunkxray.server import create_app

    resolved_port = _resolve_serve_port(port)
    console = Console()
    console.print(
        f"[bold cyan]ChunkXRay Engine[/] starting on [bold]http://{host}:{resolved_port}[/]"
    )
    console.print("[dim]100% local & private — uploaded files never leave your machine.[/dim]")
    uvicorn.run(create_app(), host=host, port=resolved_port, log_level="info")
