"use client";

import React, { useMemo, useRef, useState } from "react";
import { motion } from "motion/react";
import type {
  DamageEvent,
  MatrixCellResult,
  StrategyAuditReport,
  XRayChunk,
  XRayDocument,
} from "@/lib/xray-types";
import { EXPO, Segmented, Switch } from "@/components/ui/corbel-primitives";

export type ChartMetricKey = "mrr" | "recall" | "ndcg" | "damage";

function formatShortRetriever(name: string): string {
  if (name === "hybrid_rrf") return "hybrid";
  if (name === "hybrid_rerank") return "rerank";
  return name;
}

function cellMetricValue(cell: MatrixCellResult, key: ChartMetricKey, topK: number): number {
  const kKey = String(topK);
  if (key === "mrr") return cell.metrics.mrr;
  if (key === "recall") return cell.metrics.mean_recall_at[kKey] ?? 0;
  if (key === "ndcg") return cell.metrics.mean_ndcg_at[kKey] ?? 0;
  return cell.audit.damage_score;
}

/** Corbel Travelling-Lens Bar Chart with hatched baseline bars & gliding lens highlight. */
export function TravellingLensChart({
  cells,
  topK,
  onSelectCell,
}: {
  cells: MatrixCellResult[];
  topK: number;
  onSelectCell: (cell: MatrixCellResult) => void;
}) {
  const [metric, setMetric] = useState<ChartMetricKey>("mrr");
  const [activeIdx, setActiveIdx] = useState(0);

  const boundedIdx = cells.length ? Math.min(activeIdx, cells.length - 1) : 0;
  const activeCell = cells[boundedIdx] ?? null;

  const values = cells.map((c) => cellMetricValue(c, metric, topK));
  const maxVal = metric === "damage" ? Math.max(10, ...values) : 1.0;
  const avgVal = values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0;
  const avgPct = Math.max(0, Math.min(100, (avgVal / maxVal) * 100));

  return (
    <div className="cb-pane p-5 flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold" style={{ color: "var(--ink)" }}>
            Strategy &times; Retriever Comparison
          </h3>
          <p className="text-xs" style={{ color: "var(--ink-3)" }}>
            Hover or step with &larr; / &rarr; to glide the highlight lens &middot; Click any bar to inspect queries
          </p>
        </div>
        <Segmented<ChartMetricKey>
          ariaLabel="Chart metric selector"
          value={metric}
          onChange={setMetric}
          options={[
            { id: "mrr", label: "MRR" },
            { id: "recall", label: `Recall@${topK}` },
            { id: "ndcg", label: `NDCG@${topK}` },
            { id: "damage", label: "Damage" },
          ]}
        />
      </div>

      {cells.length === 0 ? (
        <div className="py-12 text-center text-xs" style={{ color: "var(--ink-3)" }}>
          No matrix cells match the active retriever filter.
        </div>
      ) : (
        <div className="relative pt-10 pb-2">
          {/* Riding dark floating callout */}
          {activeCell && (
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-2xl px-3.5 py-2 text-xs" style={{ background: "var(--dock)", color: "var(--dock-ink)" }}>
              <span className="font-semibold">
                {activeCell.strategy} + {activeCell.retriever}
              </span>
              <span className="font-mono tabular-nums opacity-90">
                MRR {activeCell.metrics.mrr.toFixed(3)} &middot; Recall@{topK}{" "}
                {(activeCell.metrics.mean_recall_at[String(topK)] ?? 0).toFixed(3)} &middot; Damage{" "}
                {activeCell.audit.damage_score.toFixed(1)}
              </span>
            </div>
          )}

          <div className="relative h-48 flex items-end gap-2 sm:gap-3 pt-4">
            {/* Dashed mean reference line */}
            <div
              className="pointer-events-none absolute left-0 right-0 z-10 flex items-center"
              style={{
                bottom: `${Math.max(4, Math.min(96, avgPct))}%`,
                borderTop: "1px dashed var(--ink-3)",
              }}
            >
              <span
                className="ml-auto -mt-5 rounded-full px-2 py-0.5 text-[10px] font-mono"
                style={{ background: "var(--pane-solid)", color: "var(--ink-3)", border: "1px solid var(--hairline)" }}
              >
                avg {metric === "damage" ? avgVal.toFixed(1) : avgVal.toFixed(3)}
              </span>
            </div>

            {cells.map((cell, idx) => {
              const val = cellMetricValue(cell, metric, topK);
              const pct = Math.max(8, Math.round((val / maxVal) * 100));
              const isLens = idx === boundedIdx;
              return (
                <button
                  key={`${cell.strategy}-${cell.retriever}`}
                  type="button"
                  onMouseEnter={() => setActiveIdx(idx)}
                  onFocus={() => setActiveIdx(idx)}
                  onClick={() => onSelectCell(cell)}
                  onKeyDown={(e) => {
                    if (e.key === "ArrowRight") {
                      e.preventDefault();
                      setActiveIdx((idx + 1) % cells.length);
                    } else if (e.key === "ArrowLeft") {
                      e.preventDefault();
                      setActiveIdx((idx - 1 + cells.length) % cells.length);
                    }
                  }}
                  className="group relative flex-1 min-w-[38px] h-full flex flex-col justify-end items-center gap-1.5 cursor-pointer outline-none"
                >
                  <span
                    className="text-[10px] font-mono tabular-nums transition-opacity"
                    style={{ color: isLens ? "var(--ink)" : "var(--ink-3)", fontWeight: isLens ? 700 : 500 }}
                  >
                    {metric === "damage" ? val.toFixed(0) : val.toFixed(2)}
                  </span>
                  <motion.div
                    initial={{ height: "10%" }}
                    animate={{ height: `${pct}%` }}
                    transition={{ duration: 0.48, delay: idx * 0.025, ease: EXPO }}
                    className={`w-full rounded-xl transition-all ${isLens ? "cb-lens shadow-md" : "cb-hatch"}`}
                    style={{
                      border: isLens ? "1px solid transparent" : "1px solid var(--hairline)",
                    }}
                  />
                  <span
                    className="text-[10px] font-medium truncate max-w-full leading-tight"
                    style={{ color: isLens ? "var(--ink)" : "var(--ink-3)" }}
                  >
                    {cell.strategy.slice(0, 5)}
                    <br />
                    <span className="font-mono opacity-80">{formatShortRetriever(cell.retriever)}</span>
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

/** Category x Strategy MRR Heatmap with gliding hover tooltip. */
export function CategoryStrategyHeatmap({ cells }: { cells: MatrixCellResult[] }) {
  const [hoveredCell, setHoveredCell] = useState<{
    category: string;
    strategy: string;
    mrr: number;
    retriever: string;
    queries: number;
  } | null>(null);

  const strategies = useMemo(
    () => Array.from(new Set(cells.map((c) => c.strategy))),
    [cells],
  );
  const categories = useMemo(() => {
    const set = new Set<string>();
    cells.forEach((cell) => {
      cell.query_results.forEach((qr) => set.add(qr.category || "general"));
    });
    return Array.from(set);
  }, [cells]);

  const gridData = useMemo(() => {
    const map: Record<string, { mrr: number; retriever: string; queries: number }> = {};
    categories.forEach((cat) => {
      strategies.forEach((strat) => {
        const matchingCells = cells.filter((c) => c.strategy === strat);
        let bestMrr = -1;
        let bestRetriever = "";
        let qCount = 0;
        matchingCells.forEach((cell) => {
          const catResults = cell.query_results.filter((qr) => (qr.category || "general") === cat);
          if (catResults.length > 0) {
            const catMrr =
              catResults.reduce((sum, item) => sum + item.reciprocal_rank, 0) / catResults.length;
            if (catMrr > bestMrr) {
              bestMrr = catMrr;
              bestRetriever = cell.retriever;
              qCount = catResults.length;
            }
          }
        });
        if (bestMrr >= 0) {
          map[`${cat}|${strat}`] = { mrr: bestMrr, retriever: bestRetriever, queries: qCount };
        }
      });
    });
    return map;
  }, [categories, strategies, cells]);

  return (
    <div className="cb-pane p-5 flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold" style={{ color: "var(--ink)" }}>
            Category &times; Strategy MRR Heatmap
          </h3>
          <p className="text-xs" style={{ color: "var(--ink-3)" }}>
            Best MRR achieved per question category inside the active scope
          </p>
        </div>
        {hoveredCell ? (
          <span className="rounded-full px-3 py-1 text-[11px] font-mono" style={{ background: "var(--dock)", color: "var(--dock-ink)" }}>
            {hoveredCell.category} &middot; {hoveredCell.strategy} ({hoveredCell.retriever}): MRR{" "}
            {hoveredCell.mrr.toFixed(3)} ({hoveredCell.queries}q)
          </span>
        ) : (
          <span className="text-[11px]" style={{ color: "var(--ink-3)" }}>
            Hover a tile for channel breakdown
          </span>
        )}
      </div>

      {categories.length === 0 || strategies.length === 0 ? (
        <div className="py-8 text-center text-xs" style={{ color: "var(--ink-3)" }}>
          No category metrics available.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="cb-heatmap-grid w-full text-xs border-separate border-spacing-1.5">
            <thead>
              <tr>
                <th className="text-left font-medium pb-1" style={{ color: "var(--ink-3)" }}>
                  Category
                </th>
                {strategies.map((s) => (
                  <th key={s} className="text-center font-medium pb-1" style={{ color: "var(--ink-2)" }}>
                    {s}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {categories.map((cat) => (
                <tr key={cat}>
                  <td className="font-mono pr-2 whitespace-nowrap" style={{ color: "var(--ink-2)" }}>
                    {cat}
                  </td>
                  {strategies.map((strat) => {
                    const entry = gridData[`${cat}|${strat}`];
                    const score = entry?.mrr ?? 0;
                    const bg =
                      score >= 0.9
                        ? "var(--good)"
                        : score >= 0.75
                          ? "rgba(16, 185, 129, 0.55)"
                          : score >= 0.55
                            ? "rgba(245, 158, 11, 0.55)"
                            : "rgba(239, 68, 68, 0.55)";
                    const fg = score >= 0.85 ? "#ffffff" : "var(--ink)";
                    return (
                      <td key={strat}>
                        <div
                          onMouseEnter={() =>
                            entry &&
                            setHoveredCell({
                              category: cat,
                              strategy: strat,
                              mrr: entry.mrr,
                              retriever: entry.retriever,
                              queries: entry.queries,
                            })
                          }
                          onMouseLeave={() => setHoveredCell(null)}
                          className="cb-heatmap-cell cb-tap-box cb-stat-card rounded-xl py-2 px-2 text-center font-mono font-semibold tabular-nums cursor-default"
                          style={{
                            background: entry ? bg : "var(--inset)",
                            color: entry ? fg : "var(--ink-3)",
                          }}
                        >
                          {entry ? score.toFixed(2) : "-"}
                        </div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** Interactive SVG Donut Breakdown for Root Causes. */
export function RootCauseDonut({ cells }: { cells: MatrixCellResult[] }) {
  const [inspectBaseline, setInspectBaseline] = useState(true);
  const [hoveredCause, setHoveredCause] = useState<string | null>(null);

  const targetCell =
    cells.length === 0
      ? null
      : inspectBaseline && cells.length > 1
        ? cells[cells.length - 1]
        : cells[0];

  const entries = useMemo(() => {
    if (!targetCell) return [];
    const counts = targetCell.diagnosis.cause_counts || {};
    const total = Math.max(
      1,
      Object.values(counts).reduce((a, b) => a + b, 0),
    );
    const colorMap: Record<string, string> = {
      healthy: "#10b981",
      broken_table_or_code: "#ef4444",
      answer_split_across_chunks: "#f59e0b",
      missing_heading_context: "#8b5cf6",
      lexical_keyword_miss: "#3b82f6",
      semantic_vocabulary_gap: "#06b6d4",
      ranked_just_below_top_k: "#64748b",
    };
    return Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .map(([cause, count], idx) => ({
        cause,
        count,
        pct: (count / total) * 100,
        color: colorMap[cause] ?? ["#3b82f6", "#f59e0b", "#a855f7", "#06b6d4"][idx % 4],
      }));
  }, [targetCell]);

  const activeEntry =
    entries.find((e) => e.cause === hoveredCause) ?? entries[0] ?? null;

  const r = 52;
  const circ = 2 * Math.PI * r;

  return (
    <div className="cb-pane p-5 flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold" style={{ color: "var(--ink)" }}>
            Root-Cause Diagnosis Breakdown
          </h3>
          <p className="text-xs" style={{ color: "var(--ink-3)" }}>
            {targetCell
              ? `${targetCell.strategy} + ${targetCell.retriever}`
              : "No active cell"}
          </p>
        </div>
        {cells.length > 1 && (
          <Segmented<"baseline" | "winner">
            ariaLabel="Donut target cell"
            value={inspectBaseline ? "baseline" : "winner"}
            onChange={(v) => setInspectBaseline(v === "baseline")}
            options={[
              { id: "baseline", label: "Baseline" },
              { id: "winner", label: "Winner #1" },
            ]}
          />
        )}
      </div>

      {entries.length === 0 ? (
        <div className="py-8 text-center text-xs" style={{ color: "var(--ink-3)" }}>
          No diagnoses recorded.
        </div>
      ) : (
        <div className="flex flex-col sm:flex-row items-center gap-5">
          <div className="relative w-36 h-36 shrink-0">
            <svg viewBox="0 0 140 140" className="w-full h-full -rotate-90">
              {entries.reduce<{ offset: number; nodes: React.ReactNode[] }>(
                (acc, entry) => {
                  const len = (entry.pct / 100) * circ;
                  const isActive = hoveredCause === entry.cause;
                  acc.nodes.push(
                    <motion.circle
                      key={entry.cause}
                      cx="70"
                      cy="70"
                      r={r}
                      fill="none"
                      stroke={entry.color}
                      strokeWidth={isActive ? 18 : 14}
                      strokeDasharray={`${Math.max(2, len - 2)} ${circ}`}
                      strokeDashoffset={-acc.offset}
                      strokeLinecap="round"
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      transition={{ duration: 0.45, ease: EXPO }}
                      className="cursor-pointer"
                      onMouseEnter={() => setHoveredCause(entry.cause)}
                      onMouseLeave={() => setHoveredCause(null)}
                    />,
                  );
                  acc.offset += len;
                  return acc;
                },
                { offset: 0, nodes: [] },
              ).nodes}
            </svg>
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center px-2">
              <span className="text-lg font-bold tabular-nums" style={{ color: "var(--ink)" }}>
                {activeEntry ? `${activeEntry.pct.toFixed(0)}%` : "0%"}
              </span>
              <span className="text-[10px] truncate max-w-[84px]" style={{ color: "var(--ink-3)" }}>
                {activeEntry?.cause ?? ""}
              </span>
            </div>
          </div>

          <div className="flex-1 w-full flex flex-col gap-1.5">
            {entries.map((entry) => {
              const isActive = hoveredCause === entry.cause;
              return (
                <button
                  key={entry.cause}
                  type="button"
                  onMouseEnter={() => setHoveredCause(entry.cause)}
                  onMouseLeave={() => setHoveredCause(null)}
                  className="cb-interactive-chip flex items-center justify-between gap-3 rounded-xl px-2.5 py-1.5 text-xs transition-colors cursor-pointer"
                  style={{
                    background: isActive ? "var(--inset)" : "transparent",
                  }}
                >
                  <span className="inline-flex items-center gap-2 min-w-0">
                    <span
                      className="h-2.5 w-2.5 rounded-full shrink-0"
                      style={{ background: entry.color }}
                    />
                    <span className="font-mono truncate" style={{ color: "var(--ink)" }}>
                      {entry.cause}
                    </span>
                  </span>
                  <span className="font-mono shrink-0" style={{ color: "var(--ink-2)" }}>
                    {entry.count} ({entry.pct.toFixed(0)}%)
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

interface TextSegment {
  key: string;
  start: number;
  end: number;
  text: string;
  pageNumber?: number;
  damages: Array<{ event: DamageEvent; dmgIdx: number }>;
  primaryChunk: XRayChunk | null;
  primaryListIdx: number;
  overlapCount: number;
  overlapIds: string;
}

function segmentDocumentSlices(
  doc: XRayDocument | undefined,
  rawChunks: XRayChunk[],
  rawDamages: DamageEvent[],
): TextSegment[] {
  if (!doc || !doc.text) return [];
  const text = doc.text;
  const visibleLen = text.length;
  const visibleChunks = rawChunks
    .filter((c) => c.start_char < visibleLen)
    .map((c, listIdx) => ({
      raw: c,
      listIdx,
      start: Math.max(0, c.start_char),
      end: Math.min(visibleLen, c.end_char),
    }));

  const bpSet = new Set<number>([0, visibleLen]);
  visibleChunks.forEach((vc) => {
    bpSet.add(vc.start);
    bpSet.add(vc.end);
  });
  rawDamages.forEach((d) => {
    if (d.cut_char >= 0 && d.cut_char <= visibleLen) bpSet.add(d.cut_char);
  });
  (doc.pages ?? []).forEach((p) => {
    if (p.start_char >= 0 && p.start_char <= visibleLen) bpSet.add(p.start_char);
  });
  const bps = Array.from(bpSet).sort((a, b) => a - b);

  const pageAt = new Map<number, number>();
  (doc.pages ?? []).forEach((p) => pageAt.set(p.start_char, p.page_number));

  const dmgAt = new Map<number, Array<{ event: DamageEvent; dmgIdx: number }>>();
  rawDamages.forEach((event, dmgIdx) => {
    const arr = dmgAt.get(event.cut_char) ?? [];
    arr.push({ event, dmgIdx });
    dmgAt.set(event.cut_char, arr);
  });

  const out: TextSegment[] = [];
  for (let i = 0; i < bps.length - 1; i++) {
    const a = bps[i];
    const b = bps[i + 1];
    const covering = visibleChunks.filter((vc) => vc.start <= a && vc.end >= b);
    out.push({
      key: `${a}-${b}`,
      start: a,
      end: b,
      text: text.slice(a, b),
      pageNumber: pageAt.get(a),
      damages: dmgAt.get(a) ?? [],
      primaryChunk: covering[0]?.raw ?? null,
      primaryListIdx: covering[0]?.listIdx ?? -1,
      overlapCount: covering.length,
      overlapIds: covering.map((c) => c.raw.chunk_id).join(" + "),
    });
  }
  return out;
}

/** Interactive Document X-Ray Map with Chunk Stepper, Damage Jump-to-Cut, and Synced Side-by-Side. */
export function XRayMapView({
  documents,
  chunksByStrategy,
  damageByStrategy,
  auditByStrategy,
  selectedDocId,
  selectedStrategy,
  selectedChunkIdx,
  onChangeDoc,
  onChangeStrategy,
  onSelectChunkIdx,
}: {
  documents: XRayDocument[];
  chunksByStrategy: Record<string, Record<string, XRayChunk[]>>;
  damageByStrategy: Record<string, Record<string, DamageEvent[]>>;
  auditByStrategy: Record<string, StrategyAuditReport>;
  selectedDocId: string;
  selectedStrategy: string;
  selectedChunkIdx: number;
  onChangeDoc: (docId: string) => void;
  onChangeStrategy: (strategy: string) => void;
  onSelectChunkIdx: (idx: number) => void;
}) {
  const strategies = useMemo(() => Object.keys(chunksByStrategy), [chunksByStrategy]);
  const [compareStrategy, setCompareStrategy] = useState<string>(() =>
    strategies.includes("structure") ? "structure" : strategies[strategies.length - 1] ?? "fixed",
  );
  const [sideBySide, setSideBySide] = useState(false);
  const [syncScroll, setSyncScroll] = useState(true);
  const [showOverlaps, setShowOverlaps] = useState(true);
  const [showDamageBadges, setShowDamageBadges] = useState(true);
  const [activeDamageIdx, setActiveDamageIdx] = useState<number | null>(null);
  const [pulsingDamageIdx, setPulsingDamageIdx] = useState<number | null>(null);

  const rootXRayRef = useRef<HTMLDivElement>(null);
  const pane1Ref = useRef<HTMLDivElement>(null);
  const pane2Ref = useRef<HTMLDivElement>(null);
  const syncingRef = useRef(false);
  const hoveredChunkElsRef = useRef<HTMLElement[]>([]);
  const linkedDmgElsRef = useRef<HTMLElement[]>([]);

  const clearChunkHover = () => {
    for (const el of hoveredChunkElsRef.current) {
      el.removeAttribute("data-chunk-hovered");
    }
    hoveredChunkElsRef.current = [];
  };

  const handlePaneChunkMove = (pane: HTMLDivElement | null, e: React.MouseEvent<HTMLDivElement>) => {
    if (!pane) return;
    const span =
      e.target instanceof Element ? e.target.closest<HTMLElement>("[data-chunk-key]") : null;
    const nextKey = span?.getAttribute("data-chunk-key") ?? null;
    const prevKey = hoveredChunkElsRef.current[0]?.getAttribute("data-chunk-key") ?? null;
    if (nextKey === prevKey) return;
    clearChunkHover();
    if (!nextKey) return;
    const matches = pane.querySelectorAll<HTMLElement>(
      `[data-chunk-key="${CSS.escape(nextKey)}"]`,
    );
    const list: HTMLElement[] = [];
    matches.forEach((el) => {
      el.setAttribute("data-chunk-hovered", "true");
      list.push(el);
    });
    hoveredChunkElsRef.current = list;
  };

  const setLinkedDamage = (idx: number | null) => {
    for (const el of linkedDmgElsRef.current) {
      el.removeAttribute("data-dmg-linked");
    }
    linkedDmgElsRef.current = [];
    if (idx === null || !rootXRayRef.current) return;
    const nodes = rootXRayRef.current.querySelectorAll<HTMLElement>(
      `[data-dmg-badge="${idx}"], [data-dmg-card="${idx}"]`,
    );
    const list: HTMLElement[] = [];
    nodes.forEach((n) => {
      n.setAttribute("data-dmg-linked", "true");
      list.push(n);
    });
    linkedDmgElsRef.current = list;
  };

  const activeDoc = documents.find((d) => d.doc_id === selectedDocId) ?? documents[0];
  const docId = activeDoc?.doc_id ?? "";

  const leftChunks = useMemo(
    () => (chunksByStrategy[selectedStrategy]?.[docId] ?? []),
    [chunksByStrategy, selectedStrategy, docId],
  );
  const leftDamages = useMemo(
    () => (damageByStrategy[selectedStrategy]?.[docId] ?? []),
    [damageByStrategy, selectedStrategy, docId],
  );
  const leftSegments = useMemo(
    () => segmentDocumentSlices(activeDoc, leftChunks, leftDamages),
    [activeDoc, leftChunks, leftDamages],
  );

  const rightChunks = useMemo(
    () => (sideBySide ? (chunksByStrategy[compareStrategy]?.[docId] ?? []) : []),
    [sideBySide, chunksByStrategy, compareStrategy, docId],
  );
  const rightDamages = useMemo(
    () => (sideBySide ? (damageByStrategy[compareStrategy]?.[docId] ?? []) : []),
    [sideBySide, damageByStrategy, compareStrategy, docId],
  );
  const rightSegments = useMemo(
    () => (sideBySide ? segmentDocumentSlices(activeDoc, rightChunks, rightDamages) : []),
    [sideBySide, activeDoc, rightChunks, rightDamages],
  );

  const boundedChunkIdx = leftChunks.length
    ? Math.max(0, Math.min(leftChunks.length - 1, selectedChunkIdx))
    : 0;
  const activeChunk = leftChunks[boundedChunkIdx] ?? null;

  const jumpToDamage = (dmgIdx: number) => {
    setActiveDamageIdx(dmgIdx);
    setPulsingDamageIdx(dmgIdx);
    const pane = pane1Ref.current;
    if (!pane) return;
    const badge = pane.querySelector<HTMLElement>(`[data-dmg-idx="${dmgIdx}"]`);
    if (badge) {
      const pRect = pane.getBoundingClientRect();
      const bRect = badge.getBoundingClientRect();
      const top = bRect.top - pRect.top + pane.scrollTop - pane.clientHeight / 2 + bRect.height / 2;
      pane.scrollTo({ top: Math.max(0, top), behavior: "smooth" });
    }
    window.setTimeout(() => {
      setPulsingDamageIdx((cur) => (cur === dmgIdx ? null : cur));
    }, 850);
  };

  const handlePaneScroll = (src: HTMLDivElement | null, tgt: HTMLDivElement | null) => {
    if (!sideBySide || !syncScroll || syncingRef.current || !src || !tgt) return;
    const maxSrc = src.scrollHeight - src.clientHeight;
    const maxTgt = tgt.scrollHeight - tgt.clientHeight;
    if (maxSrc <= 0 || maxTgt <= 0) return;
    syncingRef.current = true;
    tgt.scrollTop = (src.scrollTop / maxSrc) * maxTgt;
    requestAnimationFrame(() => {
      syncingRef.current = false;
    });
  };

  const a1 = auditByStrategy[selectedStrategy];
  const a2 = auditByStrategy[compareStrategy];

  return (
    <div ref={rootXRayRef} className="flex flex-col gap-3">
      {/* Toolbar */}
      <div className="cb-pane p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <select
            aria-label="Document selector"
            value={docId}
            onChange={(e) => {
              onChangeDoc(e.target.value);
              onSelectChunkIdx(0);
              setActiveDamageIdx(null);
            }}
            className="rounded-xl px-3 py-1.5 text-xs font-medium outline-none"
            style={{ background: "var(--inset)", border: "1px solid var(--hairline)", color: "var(--ink)" }}
          >
            {documents.map((d) => (
              <option key={d.doc_id} value={d.doc_id} style={{ background: "var(--pane-solid)", color: "var(--ink)" }}>
                {d.doc_id} ({d.total_chars} chars &middot; {d.pages.length || 1}p)
              </option>
            ))}
          </select>

          <Segmented<string>
            ariaLabel="Primary chunking strategy"
            value={selectedStrategy}
            onChange={(s) => {
              onChangeStrategy(s);
              onSelectChunkIdx(0);
              setActiveDamageIdx(null);
            }}
            options={strategies.map((s) => ({
              id: s,
              label: s,
              count: auditByStrategy[s] ? auditByStrategy[s].damage_score.toFixed(0) : undefined,
            }))}
          />
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <Switch checked={showOverlaps} onChange={setShowOverlaps} label="Overlaps" />
          <Switch checked={showDamageBadges} onChange={setShowDamageBadges} label="Damage Tags" />
          <Switch checked={sideBySide} onChange={setSideBySide} label="Side-by-Side" />
          {sideBySide && (
            <>
              <select
                aria-label="Right comparison strategy"
                value={compareStrategy}
                onChange={(e) => setCompareStrategy(e.target.value)}
                className="rounded-xl px-2.5 py-1 text-xs font-medium outline-none"
                style={{ background: "var(--inset)", border: "1px solid var(--hairline)", color: "var(--ink)" }}
              >
                {strategies.map((s) => (
                  <option key={s} value={s} style={{ background: "var(--pane-solid)", color: "var(--ink)" }}>
                    vs {s}
                  </option>
                ))}
              </select>
              <Switch checked={syncScroll} onChange={setSyncScroll} label="Sync Scroll" />
            </>
          )}
        </div>
      </div>

      {/* Side-by-side Diff Banner */}
      {sideBySide && a1 && a2 && (
        <div
          className="cb-pane px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs"
          style={{ borderLeft: "3px solid var(--good)" }}
        >
          <span>
            Side-by-Side: <strong>{selectedStrategy}</strong> (Damage {a1.damage_score.toFixed(1)}) &rarr;{" "}
            <strong>{compareStrategy}</strong> (Damage {a2.damage_score.toFixed(1)})
          </span>
          <span
            className="font-mono font-semibold"
            style={{ color: a2.damage_score <= a1.damage_score ? "var(--good)" : "var(--bad)" }}
          >
            Delta {(a2.damage_score - a1.damage_score >= 0 ? "+" : "") + (a2.damage_score - a1.damage_score).toFixed(1)}{" "}
            damage
          </span>
        </div>
      )}

      {activeDoc?.truncated && (
        <div className="rounded-2xl px-4 py-2 text-xs" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
          Viewer preview capped at {activeDoc.text.length.toLocaleString()} of{" "}
          {activeDoc.total_chars.toLocaleString()} characters; metrics ran on 100% of the document.
        </div>
      )}

      <div className={`grid gap-4 items-start ${sideBySide ? "grid-cols-1 lg:grid-cols-2" : "grid-cols-1 lg:grid-cols-[minmax(0,1fr)_350px]"}`}>
        {/* Left / Primary Document Pane */}
        <div className="cb-pane overflow-hidden flex flex-col">
          <div
            className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs"
            style={{ borderBottom: "1px solid var(--hairline)" }}
          >
            <span className="font-semibold">
              {sideBySide ? `Left: ${selectedStrategy}` : `Strategy: ${selectedStrategy}`} &middot;{" "}
              <span style={{ color: leftDamages.length === 0 ? "var(--good)" : "var(--bad)" }}>
                {leftDamages.length} doc defects
              </span>
            </span>
            <span className="font-mono" style={{ color: "var(--ink-3)" }}>
              {leftChunks.length} chunks{a1 ? ` · Damage ${a1.damage_score.toFixed(1)}` : ""}
            </span>
          </div>
          <div
            ref={pane1Ref}
            data-no-tap-squish="true"
            onScroll={() => handlePaneScroll(pane1Ref.current, pane2Ref.current)}
            onMouseMove={(e) => handlePaneChunkMove(pane1Ref.current, e)}
            onMouseLeave={clearChunkHover}
            className="cb-scroll p-4 font-mono text-[12.5px] leading-[1.85] whitespace-pre-wrap break-words max-h-[640px] overflow-y-auto"
          >
            {leftSegments.map((seg) => (
              <React.Fragment key={seg.key}>
                {seg.pageNumber !== undefined && (
                  <div
                    className="my-2 flex items-center gap-2 font-sans text-[10.5px] font-semibold uppercase tracking-wider"
                    style={{ color: "var(--ink-3)" }}
                  >
                    <span>Page {seg.pageNumber}</span>
                    <span className="flex-1 h-px" style={{ background: "var(--hairline)" }} />
                  </div>
                )}
                {showDamageBadges &&
                  seg.damages.map((d) => (
                    <button
                      key={`d-${d.dmgIdx}`}
                      type="button"
                      data-dmg-idx={d.dmgIdx}
                      data-dmg-badge={d.dmgIdx}
                      title={d.event.explanation}
                      onMouseEnter={() => setLinkedDamage(d.dmgIdx)}
                      onMouseLeave={() => setLinkedDamage(null)}
                      onClick={() => jumpToDamage(d.dmgIdx)}
                      className={`cb-dmg-badge cb-interactive-chip inline-flex items-center rounded px-1.5 py-0 mx-1 font-mono text-[10px] font-semibold uppercase cursor-pointer align-middle ${pulsingDamageIdx === d.dmgIdx ? "cb-cut-pulse" : ""}`}
                      style={{
                        background: "var(--bad-bg)",
                        color: "var(--bad)",
                        border: "1px solid rgba(239, 68, 68, 0.38)",
                      }}
                    >
                      {d.event.kind.replace(/_/g, " ")}
                    </button>
                  ))}
                {seg.primaryChunk ? (
                  <span
                    role="button"
                    tabIndex={0}
                    data-chunk-key={seg.primaryChunk.chunk_id}
                    onClick={() => onSelectChunkIdx(seg.primaryListIdx)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelectChunkIdx(seg.primaryListIdx);
                      }
                    }}
                    title={
                      seg.overlapCount > 1
                        ? `${seg.primaryChunk.chunk_id} (${seg.start}..${seg.end}) OVERLAP: ${seg.overlapIds}`
                        : `${seg.primaryChunk.chunk_id} (${seg.start}..${seg.end}, ~${seg.primaryChunk.est_tokens} tok)`
                    }
                    className="cb-xray-chunk cursor-pointer rounded-xs transition-colors"
                    style={{
                      background:
                        seg.primaryListIdx === boundedChunkIdx
                          ? "var(--tint-sel)"
                          : `var(--tint-${seg.primaryChunk.chunk_index % 4})`,
                      borderBottom:
                        showOverlaps && seg.overlapCount > 1
                          ? "2px dashed var(--warn)"
                          : seg.primaryListIdx === boundedChunkIdx
                            ? "2px solid var(--ink)"
                            : undefined,
                    }}
                  >
                    {seg.text}
                  </span>
                ) : (
                  seg.text
                )}
              </React.Fragment>
            ))}
          </div>
        </div>

        {/* Right Side-by-Side Comparison Pane */}
        {sideBySide && (
          <div className="cb-pane overflow-hidden flex flex-col">
            <div
              className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs"
              style={{ borderBottom: "1px solid var(--hairline)" }}
            >
              <span className="font-semibold">
                Right: {compareStrategy} &middot;{" "}
                <span style={{ color: rightDamages.length === 0 ? "var(--good)" : "var(--bad)" }}>
                  {rightDamages.length} doc defects
                </span>
              </span>
              <span className="font-mono" style={{ color: "var(--ink-3)" }}>
                {rightChunks.length} chunks{a2 ? ` · Damage ${a2.damage_score.toFixed(1)}` : ""}
              </span>
            </div>
            <div
              ref={pane2Ref}
              data-no-tap-squish="true"
              onScroll={() => handlePaneScroll(pane2Ref.current, pane1Ref.current)}
              className="cb-scroll p-4 font-mono text-[12.5px] leading-[1.85] whitespace-pre-wrap break-words max-h-[640px] overflow-y-auto"
            >
              {rightSegments.map((seg) => (
                <React.Fragment key={seg.key}>
                  {seg.pageNumber !== undefined && (
                    <div
                      className="my-2 flex items-center gap-2 font-sans text-[10.5px] font-semibold uppercase tracking-wider"
                      style={{ color: "var(--ink-3)" }}
                    >
                      <span>Page {seg.pageNumber}</span>
                      <span className="flex-1 h-px" style={{ background: "var(--hairline)" }} />
                    </div>
                  )}
                  {showDamageBadges &&
                    seg.damages.map((d) => (
                      <span
                        key={`rd-${d.dmgIdx}`}
                        title={d.event.explanation}
                        className="inline-flex items-center rounded px-1.5 py-0 mx-1 font-mono text-[10px] font-semibold uppercase align-middle"
                        style={{
                          background: "var(--bad-bg)",
                          color: "var(--bad)",
                          border: "1px solid rgba(239, 68, 68, 0.38)",
                        }}
                      >
                        {d.event.kind.replace(/_/g, " ")}
                      </span>
                    ))}
                  {seg.primaryChunk ? (
                    <span
                      style={{
                        background: `var(--tint-${seg.primaryChunk.chunk_index % 4})`,
                        borderBottom:
                          showOverlaps && seg.overlapCount > 1
                            ? "2px dashed var(--warn)"
                            : undefined,
                      }}
                    >
                      {seg.text}
                    </span>
                  ) : (
                    seg.text
                  )}
                </React.Fragment>
              ))}
            </div>
          </div>
        )}

        {/* Right Sticky Sidebar: Chunk Inspector + Damage Events */}
        <aside className={`flex flex-col gap-3 ${sideBySide ? "lg:col-span-2 grid grid-cols-1 md:grid-cols-2" : "lg:sticky lg:top-20"}`}>
          <div className="cb-pane p-4 flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2 whitespace-nowrap">
              <h4 className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--ink)" }}>
                Chunk Inspector
              </h4>
              <div className="inline-flex items-center gap-1.5">
                <span className="text-xs font-mono" style={{ color: "var(--ink-3)" }}>
                  {leftChunks.length ? `Chunk ${boundedChunkIdx + 1} / ${leftChunks.length}` : "0 / 0"}
                </span>
                <button
                  type="button"
                  disabled={boundedChunkIdx <= 0}
                  onClick={() => onSelectChunkIdx(boundedChunkIdx - 1)}
                  aria-label="Previous chunk"
                  className="cb-icon-btn rounded-lg px-2 py-0.5 text-sm disabled:opacity-40 cursor-pointer"
                  style={{ background: "var(--inset)", border: "1px solid var(--hairline)" }}
                >
                  &lsaquo;
                </button>
                <button
                  type="button"
                  disabled={boundedChunkIdx >= leftChunks.length - 1}
                  onClick={() => onSelectChunkIdx(boundedChunkIdx + 1)}
                  aria-label="Next chunk"
                  className="cb-icon-btn rounded-lg px-2 py-0.5 text-sm disabled:opacity-40 cursor-pointer"
                  style={{ background: "var(--inset)", border: "1px solid var(--hairline)" }}
                >
                  &rsaquo;
                </button>
              </div>
            </div>

            {activeChunk ? (
              <div className="flex flex-col gap-2 text-xs">
                <div className="flex justify-between gap-2 py-1" style={{ borderBottom: "1px solid var(--hairline)" }}>
                  <span style={{ color: "var(--ink-3)" }}>ID</span>
                  <span className="font-mono" style={{ color: "var(--ink)" }}>
                    {activeChunk.chunk_id}
                  </span>
                </div>
                <div className="flex justify-between gap-2 py-1" style={{ borderBottom: "1px solid var(--hairline)" }}>
                  <span style={{ color: "var(--ink-3)" }}>Offsets</span>
                  <span className="font-mono" style={{ color: "var(--ink)" }}>
                    {activeChunk.start_char}..{activeChunk.end_char} ({activeChunk.char_count}c &middot; ~
                    {activeChunk.est_tokens} tok)
                  </span>
                </div>
                <div className="flex justify-between gap-2 py-1" style={{ borderBottom: "1px solid var(--hairline)" }}>
                  <span style={{ color: "var(--ink-3)" }}>Headings</span>
                  <span className="font-mono text-right" style={{ color: "var(--ink-2)" }}>
                    {activeChunk.heading_path.join(" > ") || "(none)"}
                  </span>
                </div>
                <div className="pt-1">
                  <div className="text-[10.5px] uppercase tracking-wider mb-1" style={{ color: "var(--ink-3)" }}>
                    context_prefix
                  </div>
                  <div
                    className="rounded-xl p-2 font-mono text-[11px] whitespace-pre-wrap"
                    style={{
                      background: "var(--inset)",
                      borderLeft: activeChunk.context_prefix ? "2px solid var(--good)" : "2px solid var(--hairline)",
                    }}
                  >
                    {activeChunk.context_prefix || "(none prepended)"}
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-xs" style={{ color: "var(--ink-3)" }}>
                No chunks in this document.
              </p>
            )}
          </div>

          <div className="cb-pane p-4 flex flex-col gap-2.5">
            <div className="flex items-center justify-between gap-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--ink)" }}>
                Damage Events
              </h4>
              <span
                className="text-xs font-semibold"
                style={{ color: leftDamages.length === 0 ? "var(--good)" : "var(--bad)" }}
              >
                {leftDamages.length === 0 ? "0 events (Clean)" : `${leftDamages.length} events`}
              </span>
            </div>
            <div className="cb-scroll max-h-64 overflow-y-auto flex flex-col gap-2 pr-1">
              {leftDamages.length === 0 ? (
                <p className="text-xs" style={{ color: "var(--ink-3)" }}>
                  Zero structural damage detected under {selectedStrategy}.
                </p>
              ) : (
                leftDamages.map((ev, idx) => (
                  <button
                    key={`${ev.kind}-${ev.cut_char}-${idx}`}
                    type="button"
                    data-dmg-card={idx}
                    onMouseEnter={() => setLinkedDamage(idx)}
                    onMouseLeave={() => setLinkedDamage(null)}
                    onClick={() => jumpToDamage(idx)}
                    className="cb-interactive-chip cb-damage-card cb-spotlight text-left rounded-xl p-2.5 text-xs transition-colors cursor-pointer"
                    style={{
                      background: activeDamageIdx === idx ? "var(--bad-bg)" : "var(--inset)",
                      border: activeDamageIdx === idx ? "1px solid var(--bad)" : "1px solid var(--hairline)",
                    }}
                  >
                    <div className="flex items-center justify-between gap-2 mb-1">
                      <span className="font-mono font-semibold text-[10.5px] uppercase" style={{ color: "var(--bad)" }}>
                        {ev.kind.replace(/_/g, " ")}
                      </span>
                      <span className="font-mono text-[10.5px]" style={{ color: "var(--ink-3)" }}>
                        @{ev.cut_char}
                      </span>
                    </div>
                    <p className="font-mono text-[11px] leading-snug" style={{ color: "var(--ink-2)" }}>
                      {ev.explanation}
                    </p>
                  </button>
                ))
              )}
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
