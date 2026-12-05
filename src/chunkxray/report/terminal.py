"""Rich terminal leaderboard, delta summary, and CI gate renderer."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from chunkxray.eval.runner import ExperimentReport


def render_experiment_leaderboard(report: ExperimentReport, console: Console) -> None:
    """Render the Chunker x Retriever comparison leaderboard and summary to *console*."""
    top_k = report.config.top_k
    table = Table(
        title=(
            f"ChunkXRay Matrix Leaderboard: {report.dataset_name} "
            f"(docs={report.doc_count}, queries={report.query_count}, top_k={top_k})"
        )
    )
    table.add_column("Rank", justify="right", style="cyan", no_wrap=True)
    table.add_column("Strategy", no_wrap=True)
    table.add_column("Retriever", no_wrap=True)
    table.add_column("Recall@1", justify="right")
    table.add_column(f"Recall@{top_k}", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column(f"NDCG@{top_k}", justify="right")
    table.add_column("Span Cov", justify="right")
    table.add_column("Frag%", justify="right")
    table.add_column("Damage", justify="right")
    table.add_column("Query ms", justify="right")

    for idx, cell in enumerate(report.cells, start=1):
        row_style = "bold green" if idx == 1 else ""
        r1 = cell.metrics.mean_recall_at.get(1, 0.0)
        rk = cell.metrics.mean_recall_at.get(top_k, 0.0)
        nk = cell.metrics.mean_ndcg_at.get(top_k, 0.0)
        frag_pct = cell.metrics.answer_fragmentation_rate * 100.0
        table.add_row(
            str(idx),
            cell.strategy,
            cell.retriever,
            f"{r1:.3f}",
            f"{rk:.3f}",
            f"{cell.metrics.mrr:.3f}",
            f"{nk:.3f}",
            f"{cell.metrics.mean_span_coverage_at_5:.1%}",
            f"{frag_pct:.1f}%",
            f"{cell.audit.damage_score:.1f}",
            f"{cell.timing.mean_query_ms:.2f}",
            style=row_style,
        )

    console.print(table)

    if report.cells:
        best = report.cells[0]
        worst = report.cells[-1]
        mrr_delta = best.metrics.mrr - worst.metrics.mrr
        recall_delta = best.metrics.mean_recall_at.get(
            top_k, 0.0
        ) - worst.metrics.mean_recall_at.get(top_k, 0.0)
        broken_tables_saved = worst.audit.broken_tables - best.audit.broken_tables
        split_code_saved = worst.audit.split_code_blocks - best.audit.split_code_blocks

        best_rk = best.metrics.mean_recall_at.get(top_k, 0.0)
        summary_lines = [
            f"[bold]Winner:[/bold] {best.strategy} + {best.retriever} "
            f"(MRR={best.metrics.mrr:.3f}, Recall@{top_k}={best_rk:.3f}, "
            f"Damage={best.audit.damage_score:.1f})",
            f"[bold]Delta vs Bottom ({worst.strategy} + {worst.retriever}):[/bold] "
            f"MRR {mrr_delta:+.3f}, Recall@{top_k} {recall_delta:+.3f}, "
            f"broken tables delta={broken_tables_saved:+d}, "
            f"split code delta={split_code_saved:+d}.",
        ]
        if report.cache_hits + report.cache_misses > 0:
            summary_lines.append(
                f"[bold]Embedding Cache:[/bold] {report.cache_hits} hits / "
                f"{report.cache_misses} misses."
            )
        console.print(Panel("\n".join(summary_lines), title="Root-Cause & Delta Summary"))

    if report.gate is not None:
        if report.gate.passed:
            console.print("[bold green]CI REGRESSION GATE: PASSED[/bold green]")
        else:
            detail = "\n".join(f"- {msg}" for msg in report.gate.failures)
            console.print(
                Panel(detail, title="CI REGRESSION GATE: FAILED", border_style="bold red")
            )
