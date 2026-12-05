"""Generate the compact 3-page synthetic OrbitKV PDF for examples/demo_corpus/docs/."""

from __future__ import annotations

from pathlib import Path

import pymupdf


def build_demo_pdf(output_path: Path) -> None:
    """Write a deterministic 3-page synthetic PDF with headings, body prose, and a table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as pdf:
        page1 = pdf.new_page()
        page1.insert_text((72, 72), "OrbitKV v2.4 Architecture Brief", fontsize=18)
        page1.insert_text((72, 108), "1. Consistent Hash Ring and Epoch Gossip", fontsize=13)
        page1.insert_text(
            (72, 134),
            "OrbitKV maps 4,096 virtual token slots across physical storage nodes using",
            fontsize=11,
        )
        page1.insert_text(
            (72, 150),
            "XXHash64 rendezvous hashing. Every slot assignment carries a 64-bit",
            fontsize=11,
        )
        page1.insert_text(
            (72, 166),
            "epoch counter propagated over UDP gossip every 200 milliseconds.",
            fontsize=11,
        )

        page2 = pdf.new_page()
        page2.insert_text((72, 72), "2. Replication Topologies Matrix", fontsize=16)
        page2.insert_text(
            (72, 98),
            "Select the durability mode that matches cross-region RPO and RTO SLAs:",
            fontsize=11,
        )
        rows = [
            ["Mode", "Ack Quorum", "RPO Target", "RTO Target"],
            ["Sync-Quorum", "Majority", "0 sec", "15 sec"],
            ["Async-Edge", "Local Primary", "5 sec", "45 sec"],
            ["Hybrid-DR", "Zone + Witness", "0 sec", "20 sec"],
        ]
        x0, y0, col_w, row_h = 72, 122, 115, 24
        for r_idx, row in enumerate(rows):
            for c_idx, cell in enumerate(row):
                rect = pymupdf.Rect(
                    x0 + c_idx * col_w,
                    y0 + r_idx * row_h,
                    x0 + (c_idx + 1) * col_w,
                    y0 + (r_idx + 1) * row_h,
                )
                page2.draw_rect(rect)
                page2.insert_text((rect.x0 + 6, rect.y0 + 16), cell, fontsize=10)

        page3 = pdf.new_page()
        page3.insert_text((72, 72), "3. Cold-Start Bootstrap Recovery", fontsize=16)
        page3.insert_text(
            (72, 106),
            "During peer replacement, error code ORB_ERR_6301 signals snapshot stream",
            fontsize=11,
        )
        page3.insert_text(
            (72, 122),
            "backpressure when inbound bandwidth exceeds 400 MB/s. Set",
            fontsize=11,
        )
        page3.insert_text(
            (72, 138),
            "ORB_BOOTSTRAP_WINDOW=45s to pace peer chunk hydration cleanly.",
            fontsize=11,
        )

        pdf.save(output_path)


if __name__ == "__main__":
    target = (
        Path(__file__).resolve().parent.parent
        / "examples"
        / "demo_corpus"
        / "docs"
        / "architecture_brief.pdf"
    )
    build_demo_pdf(target)
    print(f"Generated {target} ({target.stat().st_size} bytes)")
