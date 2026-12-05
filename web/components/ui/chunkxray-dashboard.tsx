"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import {
  Activity,
  ArrowRight,
  Check,
  Download,
  FileCode2,
  FlaskConical,
  LayoutDashboard,
  LayoutGrid,
  ListFilter,
  Moon,
  ScanText,
  Search,
  Settings2,
  Sun,
  Upload,
} from "lucide-react";
import type {
  MatrixCellResult,
  QueryDiagnosis,
  QueryStatus,
  StrategyAuditReport,
  XRayBundlePayload,
} from "@/lib/xray-types";
import { parseXRayBundle } from "@/lib/xray-types";
import {
  CorbelPalette,
  CorbelTheme,
  Count,
  EXPO,
  Equaliser,
  InfoDot,
  Land,
  LiquidGlassContainer,
  LiquidGlassMergeFilter,
  MiniBars,
  MiniRing,
  PalettePicker,
  PillTabs,
  RadialGauge,
  RiseTitle,
  Segmented,
  Sheet,
  Spark,
  Switch,
  wipeTheme,
} from "@/components/ui/corbel-primitives";
import {
  CategoryStrategyHeatmap,
  RootCauseDonut,
  TravellingLensChart,
  XRayMapView,
} from "@/components/ui/corbel-charts";
import { LiveLabView } from "@/components/ui/live-lab-view";

type MainTab = "overview" | "live" | "xray" | "queries" | "settings";
type SettingsSubTab = "appearance" | "upload" | "methodology";
type SortColumn = "rank" | "strategy" | "retriever" | "r1" | "rk" | "mrr" | "nk" | "cov" | "frag" | "damage" | "ms";

const STATUS_WEIGHT: Record<QueryStatus, number> = { fail: 0, degraded: 1, pass: 2 };

function formatUtcDisplay(iso: string): string {
  if (!iso) return "";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const hh = String(dt.getUTCHours()).padStart(2, "0");
  const mm = String(dt.getUTCMinutes()).padStart(2, "0");
  return `${months[dt.getUTCMonth()]} ${dt.getUTCDate()}, ${dt.getUTCFullYear()} · ${hh}:${mm} UTC`;
}

function csvEscape(cell: string | number): string {
  const s = String(cell);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function buildCsvContent(cells: MatrixCellResult[], topK: number): string {
  const kKey = String(topK);
  const header = [
    "Rank",
    "Strategy",
    "Retriever",
    "Recall@1",
    `Recall@${topK}`,
    "MRR",
    `NDCG@${topK}`,
    "Span_Coverage",
    "Frag_Rate",
    "Damage_Score",
    "Query_ms",
  ].join(",");

  const rows = cells.map((c, idx) =>
    [
      idx + 1,
      csvEscape(c.strategy),
      csvEscape(c.retriever),
      (c.metrics.mean_recall_at["1"] ?? 0).toFixed(4),
      (c.metrics.mean_recall_at[kKey] ?? 0).toFixed(4),
      c.metrics.mrr.toFixed(4),
      (c.metrics.mean_ndcg_at[kKey] ?? 0).toFixed(4),
      c.metrics.mean_span_coverage_at_5.toFixed(4),
      c.metrics.answer_fragmentation_rate.toFixed(4),
      c.audit.damage_score.toFixed(1),
      c.timing.mean_query_ms.toFixed(2),
    ].join(","),
  );
  return [header, ...rows].join("\n") + "\n";
}

function computeRagHealthScore(cell: MatrixCellResult | null, topK: number): number {
  if (!cell) return 0;
  const kKey = String(topK);
  const mrr = cell.metrics.mrr;
  const recall = cell.metrics.mean_recall_at[kKey] ?? 0;
  const spanCov = cell.metrics.mean_span_coverage_at_5;
  const dmgPenalty = Math.min(30, cell.audit.damage_score * 0.3);
  const raw = (0.5 * mrr + 0.3 * recall + 0.2 * spanCov) * 100 - dmgPenalty;
  return Math.max(0, Math.min(100, Math.round(raw)));
}

function compareDiagnosisOutcome(
  cur: QueryDiagnosis,
  cmp: QueryDiagnosis | undefined,
): "improved" | "regressed" | "unchanged" {
  if (!cmp) return "unchanged";
  if (STATUS_WEIGHT[cmp.status] > STATUS_WEIGHT[cur.status]) return "improved";
  if (STATUS_WEIGHT[cmp.status] < STATUS_WEIGHT[cur.status]) return "regressed";
  const rCur = cur.observed_rank ?? 9999;
  const rCmp = cmp.observed_rank ?? 9999;
  if (rCmp < rCur) return "improved";
  if (rCmp > rCur) return "regressed";
  if (cmp.best_chunk_coverage > cur.best_chunk_coverage + 0.05) return "improved";
  if (cmp.best_chunk_coverage + 0.05 < cur.best_chunk_coverage) return "regressed";
  return "unchanged";
}

function statusDotColor(status: QueryStatus): string {
  if (status === "pass") return "var(--good)";
  if (status === "degraded") return "var(--warn)";
  return "var(--bad)";
}

export function ChunkXRayDashboard({
  initialData,
}: {
  initialData: XRayBundlePayload;
}) {
  const [bundle, setBundle] = useState<XRayBundlePayload>(initialData);
  const [liveSessionId, setLiveSessionId] = useState<string | null>(null);
  const [isLiveUpload, setIsLiveUpload] = useState<boolean>(false);
  const [theme, setTheme] = useState<CorbelTheme>("dark");
  const [palette, setPalette] = useState<CorbelPalette>("mono");
  const [activeTab, setActiveTab] = useState<MainTab>("overview");
  const [settingsTab, setSettingsTab] = useState<SettingsSubTab>("appearance");

  // Overview state
  const [retrieverScope, setRetrieverScope] = useState<string>("all");
  const [sortCol, setSortCol] = useState<SortColumn>("rank");
  const [sortAsc, setSortAsc] = useState<boolean>(true);

  // Document X-Ray state
  const [xrayDocId, setXrayDocId] = useState<string>(initialData.documents[0]?.doc_id ?? "");
  const [xrayStrategy, setXrayStrategy] = useState<string>(
    Object.keys(initialData.chunks_by_strategy).includes("fixed")
      ? "fixed"
      : Object.keys(initialData.chunks_by_strategy)[0] ?? "structure",
  );
  const [xrayChunkIdx, setXrayChunkIdx] = useState<number>(0);

  // Queries & Slide-over Sheet state
  const allCells = bundle.report.cells;
  const [qCellIdx, setQCellIdx] = useState<number>(allCells.length > 1 ? allCells.length - 1 : 0);
  const [qCompareIdx, setQCompareIdx] = useState<number | "none">(allCells.length > 1 ? 0 : "none");
  const [qStatusFilter, setQStatusFilter] = useState<"all" | QueryStatus>("all");
  const [qCategoryFilter, setQCategoryFilter] = useState<string>("all");
  const [qSearch, setQSearch] = useState<string>("");
  const [qChangedOnly, setQChangedOnly] = useState<boolean>(false);
  const [inspectedQueryId, setInspectedQueryId] = useState<string | null>(null);

  // Upload & Toast feedback state
  const [toast, setToast] = useState<{ msg: string; tone: "good" | "bad" } | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [hoveredDockIdx, setHoveredDockIdx] = useState<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const headerRef = useRef<HTMLElement>(null);
  const dockRef = useRef<HTMLElement>(null);

  const handleGlassPointerMove = (
    ref: React.RefObject<HTMLElement | null>,
    e: React.PointerEvent<HTMLElement>,
  ) => {
    const el = ref.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    el.style.setProperty("--lg-x", `${(e.clientX - rect.left).toFixed(1)}px`);
    el.style.setProperty("--lg-y", `${(e.clientY - rect.top).toFixed(1)}px`);
  };

  const showToast = useCallback((msg: string, tone: "good" | "bad" = "good") => {
    setToast({ msg, tone });
  }, []);

  useEffect(() => {
    if (!toast) return;
    const id = window.setTimeout(() => setToast(null), 3200);
    return () => window.clearTimeout(id);
  }, [toast]);

  // Restore saved Corbel theme & palette safely on mount
  useEffect(() => {
    try {
      const savedTheme = window.localStorage.getItem("chunkxray-web-theme");
      const savedPal = window.localStorage.getItem("chunkxray-web-palette");
      if (savedTheme === "light" || savedTheme === "dark") {
        // eslint-disable-next-line react-hooks/set-state-in-effect
        setTheme(savedTheme);
      }
      if (savedPal === "mono" || savedPal === "pastel" || savedPal === "ocean" || savedPal === "sage") {
        setPalette(savedPal);
      }
    } catch {
      // Ignore storage errors under strict browser policies
    }
  }, []);

  const handleSetTheme = (nextTheme: CorbelTheme, event: React.MouseEvent<HTMLElement> | null) => {
    wipeTheme(event, () => {
      setTheme(nextTheme);
      try {
        window.localStorage.setItem("chunkxray-web-theme", nextTheme);
      } catch {
        // Ignore storage errors
      }
    });
  };

  const handleSetPalette = (nextPal: CorbelPalette) => {
    setPalette(nextPal);
    try {
      window.localStorage.setItem("chunkxray-web-palette", nextPal);
    } catch {
      // Ignore storage errors
    }
  };

  const topK = bundle.report.config.top_k || 5;
  const kKey = String(topK);

  const scopeOptions = useMemo(() => {
    const present = Array.from(new Set(allCells.map((c) => c.retriever)));
    const opts: Array<{ id: string; label: string }> = [{ id: "all", label: "All Retrievers" }];
    if (present.includes("bm25")) opts.push({ id: "bm25", label: "BM25" });
    if (present.includes("dense")) opts.push({ id: "dense", label: "Dense" });
    if (present.includes("hybrid_rrf")) opts.push({ id: "hybrid_rrf", label: "Hybrid" });
    if (present.includes("hybrid_rerank")) opts.push({ id: "hybrid_rerank", label: "Rerank" });
    return opts;
  }, [allCells]);

  const scopedCells = useMemo(() => {
    if (retrieverScope === "all") return allCells;
    return allCells.filter((c) => c.retriever === retrieverScope);
  }, [allCells, retrieverScope]);

  const sortedScopedCells = useMemo(() => {
    const indexed = scopedCells.map((c, idx) => ({ cell: c, origIdx: allCells.indexOf(c), rank: idx + 1 }));
    return indexed.sort((a, b) => {
      const ca = a.cell;
      const cb = b.cell;
      let av: string | number = a.rank;
      let bv: string | number = b.rank;
      if (sortCol === "strategy") { av = ca.strategy; bv = cb.strategy; }
      else if (sortCol === "retriever") { av = ca.retriever; bv = cb.retriever; }
      else if (sortCol === "r1") { av = ca.metrics.mean_recall_at["1"] ?? 0; bv = cb.metrics.mean_recall_at["1"] ?? 0; }
      else if (sortCol === "rk") { av = ca.metrics.mean_recall_at[kKey] ?? 0; bv = cb.metrics.mean_recall_at[kKey] ?? 0; }
      else if (sortCol === "mrr") { av = ca.metrics.mrr; bv = cb.metrics.mrr; }
      else if (sortCol === "nk") { av = ca.metrics.mean_ndcg_at[kKey] ?? 0; bv = cb.metrics.mean_ndcg_at[kKey] ?? 0; }
      else if (sortCol === "cov") { av = ca.metrics.mean_span_coverage_at_5; bv = cb.metrics.mean_span_coverage_at_5; }
      else if (sortCol === "frag") { av = ca.metrics.answer_fragmentation_rate; bv = cb.metrics.answer_fragmentation_rate; }
      else if (sortCol === "damage") { av = ca.audit.damage_score; bv = cb.audit.damage_score; }
      else if (sortCol === "ms") { av = ca.timing.mean_query_ms; bv = cb.timing.mean_query_ms; }

      if (av < bv) return sortAsc ? -1 : 1;
      if (av > bv) return sortAsc ? 1 : -1;
      return 0;
    });
  }, [scopedCells, allCells, sortCol, sortAsc, kKey]);

  const scopeBest = scopedCells[0] ?? null;
  const scopeWorst = scopedCells.length > 1 ? scopedCells[scopedCells.length - 1] : scopeBest;

  const auditByStrategy = useMemo(() => {
    const map: Record<string, StrategyAuditReport> = {};
    allCells.forEach((c) => {
      if (!map[c.strategy]) map[c.strategy] = c.audit;
    });
    return map;
  }, [allCells]);

  const isAuditOnly = bundle.report.query_count === 0;
  const totalCache = bundle.report.cache_hits + bundle.report.cache_misses;
  const cacheHitPct = totalCache > 0 ? (bundle.report.cache_hits / totalCache) * 100 : 100;
  const auditOnlyHealth = scopeBest ? Math.max(20, Math.round(100 - Math.min(75, scopeBest.audit.damage_score * 0.8))) : 0;
  const healthScore = isAuditOnly ? auditOnlyHealth : computeRagHealthScore(scopeBest, topK);
  const zeroDamageCount = useMemo(
    () => new Set(allCells.filter((c) => c.audit.damage_score === 0).map((c) => c.strategy)).size,
    [allCells],
  );

  // Active Query Inspector data
  const boundedQCellIdx = allCells.length ? Math.min(qCellIdx, allCells.length - 1) : 0;
  const qPrimaryCell = allCells[boundedQCellIdx] ?? null;
  const qCompareCell =
    qCompareIdx !== "none" && allCells[qCompareIdx] && qCompareIdx !== boundedQCellIdx
      ? allCells[qCompareIdx]
      : null;

  const cmpDiagById = useMemo(() => {
    const map: Record<string, QueryDiagnosis> = {};
    qCompareCell?.diagnosis.diagnoses.forEach((d) => {
      map[d.query_id] = d;
    });
    return map;
  }, [qCompareCell]);

  const resolvedQueryById = useMemo(() => {
    const map: Record<string, (typeof bundle.resolved_queries)[number]> = {};
    bundle.resolved_queries.forEach((rq) => {
      map[rq.query_id] = rq;
    });
    return map;
  }, [bundle]);

  const queryEvalById = useMemo(() => {
    const map: Record<string, MatrixCellResult["query_results"][number]> = {};
    qPrimaryCell?.query_results.forEach((qr) => {
      map[qr.query_id] = qr;
    });
    return map;
  }, [qPrimaryCell]);

  const qCategories = useMemo(() => {
    const diags = qPrimaryCell?.diagnosis.diagnoses ?? [];
    return Array.from(new Set(diags.map((d) => d.category || "general")));
  }, [qPrimaryCell]);

  const filteredQueries = useMemo(() => {
    const diags = qPrimaryCell?.diagnosis.diagnoses ?? [];
    const term = qSearch.trim().toLowerCase();
    return diags.filter((d) => {
      if (qStatusFilter !== "all" && d.status !== qStatusFilter) return false;
      if (qCategoryFilter !== "all" && (d.category || "general") !== qCategoryFilter) return false;
      if (term) {
        const hay = `${d.query_id} ${d.category} ${d.question} ${d.primary_cause}`.toLowerCase();
        if (!hay.includes(term)) return false;
      }
      if (qCompareCell && qChangedOnly) {
        if (compareDiagnosisOutcome(d, cmpDiagById[d.query_id]) === "unchanged") return false;
      }
      return true;
    });
  }, [qPrimaryCell, qStatusFilter, qCategoryFilter, qSearch, qCompareCell, qChangedOnly, cmpDiagById]);

  const qCounts = useMemo(() => {
    const diags = qPrimaryCell?.diagnosis.diagnoses ?? [];
    let pass = 0;
    let degraded = 0;
    let fail = 0;
    diags.forEach((d) => {
      if (d.status === "pass") pass++;
      else if (d.status === "degraded") degraded++;
      else fail++;
    });
    return { all: diags.length, pass, degraded, fail };
  }, [qPrimaryCell]);

  const issueBadgeCount = useMemo(() => {
    const worst = allCells[allCells.length - 1];
    if (!worst) return 0;
    return worst.diagnosis.degraded_count + worst.diagnosis.failed_count;
  }, [allCells]);

  const inspectedDiagnosis = useMemo(() => {
    if (!inspectedQueryId || !qPrimaryCell) return null;
    return qPrimaryCell.diagnosis.diagnoses.find((d) => d.query_id === inspectedQueryId) ?? null;
  }, [inspectedQueryId, qPrimaryCell]);

  const jumpToQueriesForCell = (cell: MatrixCellResult) => {
    const idx = allCells.indexOf(cell);
    if (idx >= 0) {
      setQCellIdx(idx);
      setQCompareIdx(idx === 0 && allCells.length > 1 ? allCells.length - 1 : 0);
      setActiveTab("queries");
    }
  };

  const openXRayAt = (strategy: string, docId: string, startChar: number, endChar: number) => {
    const validDoc = bundle.documents.some((d) => d.doc_id === docId)
      ? docId
      : (bundle.documents[0]?.doc_id ?? "");
    const docChunks = bundle.chunks_by_strategy[strategy]?.[validDoc] ?? [];
    const hitIdx = Math.max(
      0,
      docChunks.findIndex((c) => c.start_char < endChar && c.end_char > startChar),
    );
    setXrayDocId(validDoc);
    setXrayStrategy(strategy);
    setXrayChunkIdx(hitIdx);
    setInspectedQueryId(null);
    setActiveTab("xray");
  };

  const handleExportCsv = () => {
    const csv = buildCsvContent(scopedCells, topK);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${bundle.report.dataset_name || "chunkxray"}_leaderboard.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    showToast(`Exported ${scopedCells.length} matrix rows to CSV.`);
  };

  const handleJsonUpload = async (file: File) => {
    try {
      const text = await file.text();
      const raw: unknown = JSON.parse(text);
      const parsed = parseXRayBundle(raw);
      setBundle(parsed);
      setLiveSessionId(null);
      setIsLiveUpload(true);
      setRetrieverScope("all");
      setXrayDocId(parsed.documents[0]?.doc_id ?? "");
      setXrayStrategy(Object.keys(parsed.chunks_by_strategy)[0] ?? "structure");
      setXrayChunkIdx(0);
      setQCellIdx(parsed.report.cells.length > 1 ? parsed.report.cells.length - 1 : 0);
      setQCompareIdx(parsed.report.cells.length > 1 ? 0 : "none");
      setInspectedQueryId(null);
      showToast(`Loaded "${parsed.report.dataset_name}" (${parsed.report.cells.length} cells).`);
      setActiveTab("overview");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to parse ChunkXRay JSON bundle.", "bad");
    }
  };

  const handleLiveAnalyzed = (sessionId: string, nextBundle: XRayBundlePayload) => {
    setBundle(nextBundle);
    setLiveSessionId(sessionId);
    setIsLiveUpload(true);
    setRetrieverScope("all");
    const strats = Object.keys(nextBundle.chunks_by_strategy);
    setXrayDocId(nextBundle.documents[0]?.doc_id ?? "");
    setXrayStrategy(strats.includes("fixed") ? "fixed" : (strats[0] ?? "structure"));
    setXrayChunkIdx(0);
    setQCellIdx(nextBundle.report.cells.length > 1 ? nextBundle.report.cells.length - 1 : 0);
    setQCompareIdx(nextBundle.report.cells.length > 1 ? 0 : "none");
    setInspectedQueryId(null);
    showToast(
      `Analyzed ${nextBundle.documents.length} local file(s) — live search session ready!`,
    );
  };

  const handleResetDemo = () => {
    setBundle(initialData);
    setLiveSessionId(null);
    setIsLiveUpload(false);
    setRetrieverScope("all");
    setXrayDocId(initialData.documents[0]?.doc_id ?? "");
    setXrayStrategy(Object.keys(initialData.chunks_by_strategy).includes("fixed") ? "fixed" : "structure");
    setQCellIdx(initialData.report.cells.length > 1 ? initialData.report.cells.length - 1 : 0);
    setQCompareIdx(initialData.report.cells.length > 1 ? 0 : "none");
    setInspectedQueryId(null);
    showToast("Restored bundled OrbitKV v2.4 demo benchmark.");
  };

  const rerankerRan = useMemo(
    () =>
      allCells.some((c) => c.retriever.toLowerCase().includes("rerank")) ||
      (bundle.report.config.retrievers ?? []).some((r) => r.toLowerCase().includes("rerank")),
    [allCells, bundle],
  );
  const rerankerDisplay = !rerankerRan
    ? "Disabled"
    : bundle.report.config.use_mock_models
      ? "MockRerankerBackend"
      : bundle.report.config.reranker_model;

  const lookupChunkSnippet = (strategy: string, docId: string, startChar: number, endChar: number): string => {
    const doc = bundle.documents.find((d) => d.doc_id === docId);
    if (doc && startChar < doc.text.length) {
      return doc.text.slice(startChar, Math.min(doc.text.length, endChar)).slice(0, 260);
    }
    const found = (bundle.chunks_by_strategy[strategy]?.[docId] ?? []).find(
      (c) => c.start_char === startChar && c.end_char === endChar,
    );
    return found?.preview || "(preview unavailable)";
  };

  const toggleSort = (col: SortColumn) => {
    if (sortCol === col) {
      setSortAsc(!sortAsc);
    } else {
      setSortCol(col);
      setSortAsc(col === "rank" || col === "strategy" || col === "retriever" || col === "damage" || col === "ms");
    }
  };

  const hoveredCardRef = useRef<HTMLElement | null>(null);
  const rafMoveRef = useRef<number | null>(null);
  const pendingMoveRef = useRef<{
    target: EventTarget | null;
    clientX: number;
    clientY: number;
  } | null>(null);

  useEffect(() => {
    return () => {
      if (rafMoveRef.current !== null) {
        cancelAnimationFrame(rafMoveRef.current);
      }
    };
  }, []);

  const clearHoveredCard = useCallback(() => {
    const prev = hoveredCardRef.current;
    if (!prev) return;
    prev.removeAttribute("data-hovering");
    prev.style.removeProperty("--tilt-x");
    prev.style.removeProperty("--tilt-y");
    hoveredCardRef.current = null;
  }, []);

  /** RAF-throttled delegated spotlight + micro-3D tilt engine with zero React re-renders. */
  const handleRootPointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.pointerType === "touch") return;
      pendingMoveRef.current = {
        target: e.target,
        clientX: e.clientX,
        clientY: e.clientY,
      };
      if (rafMoveRef.current !== null) return;
      rafMoveRef.current = requestAnimationFrame(() => {
        rafMoveRef.current = null;
        const pending = pendingMoveRef.current;
        pendingMoveRef.current = null;
        if (!pending || !(pending.target instanceof Element)) return;

        const card = pending.target.closest<HTMLElement>(
          ".cb-damage-card, .cb-hit-card, .cb-hover-card, .cb-tile, .cb-ocean, .cb-pane",
        );

        const prev = hoveredCardRef.current;
        if (prev && prev !== card) {
          prev.removeAttribute("data-hovering");
          prev.style.removeProperty("--tilt-x");
          prev.style.removeProperty("--tilt-y");
        }

        if (!card) {
          hoveredCardRef.current = null;
          return;
        }

        hoveredCardRef.current = card;
        const rect = card.getBoundingClientRect();
        const x = pending.clientX - rect.left;
        const y = pending.clientY - rect.top;

        card.setAttribute("data-hovering", "true");
        card.style.setProperty("--hx", `${x.toFixed(1)}px`);
        card.style.setProperty("--hy", `${y.toFixed(1)}px`);

        if (card.classList.contains("cb-tilt-card") && rect.width > 0 && rect.height > 0) {
          const rx = ((0.5 - y / rect.height) * 4.5).toFixed(2);
          const ry = ((x / rect.width - 0.5) * 4.5).toFixed(2);
          card.style.setProperty("--tilt-x", `${rx}deg`);
          card.style.setProperty("--tilt-y", `${ry}deg`);
        }
      });
    },
    [],
  );

  const handleRootPointerOut = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      const prev = hoveredCardRef.current;
      if (!prev) return;
      const related = e.relatedTarget;
      if (related instanceof Node && prev.contains(related)) return;
      clearHoveredCard();
    },
    [clearHoveredCard],
  );

  /** Delegated 60-FPS tactile press + tap-origin glass ripple for every box/card across all tabs. */
  const handleRootPointerDown = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const target = e.target;
    if (!(target instanceof Element)) return;

    // Never interfere with form controls or Document X-Ray selectable code panes
    if (target.closest("input, textarea, select, option, label, [data-no-tap-squish='true']")) {
      return;
    }

    const activeSel = typeof window !== "undefined" ? window.getSelection() : null;
    if (activeSel && !activeSel.isCollapsed) return;

    const tapBox = target.closest<HTMLElement>(
      ".cb-damage-card, .cb-hit-card, .cb-stat-card, .cb-tap-box, .cb-tile, .cb-ocean, .cb-pane, .cb-tap-row",
    );
    if (!tapBox) return;

    // Don't squish an entire outer panel when clicking an embedded action button inside it
    const nestedBtn = target.closest<HTMLElement>(
      "button, a, [role='button'], [role='tab'], [role='switch']",
    );
    if (
      nestedBtn &&
      nestedBtn !== tapBox &&
      !nestedBtn.matches(".cb-damage-card, .cb-hit-card, .cb-stat-card, .cb-tap-box")
    ) {
      return;
    }

    const downAt = performance.now();
    tapBox.setAttribute("data-tapped", "true");

    let released = false;
    const release = () => {
      if (released) return;
      released = true;
      const elapsed = performance.now() - downAt;
      const waitMs = Math.max(0, 95 - elapsed);
      window.setTimeout(() => {
        tapBox.removeAttribute("data-tapped");
      }, waitMs);
    };
    window.addEventListener("pointerup", release, { once: true });
    window.addEventListener("pointercancel", release, { once: true });
    window.setTimeout(release, 320);

    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced || tapBox.matches(".cb-tap-row")) return;

    let layer = tapBox.querySelector<HTMLElement>(":scope > .cb-ripple-layer");
    if (!layer) {
      layer = document.createElement("span");
      layer.className = "cb-ripple-layer";
      layer.setAttribute("aria-hidden", "true");
      tapBox.appendChild(layer);
    }

    const rect = tapBox.getBoundingClientRect();
    const x = e.clientX - rect.left + tapBox.scrollLeft;
    const y = e.clientY - rect.top + tapBox.scrollTop;
    const maxDist = Math.hypot(
      Math.max(e.clientX - rect.left, rect.right - e.clientX),
      Math.max(e.clientY - rect.top, rect.bottom - e.clientY),
    );
    const size = Math.max(96, Math.ceil(maxDist * 2.1));

    const ripple = document.createElement("span");
    ripple.className = "cb-tap-ripple";
    ripple.setAttribute("aria-hidden", "true");
    ripple.style.width = `${size}px`;
    ripple.style.height = `${size}px`;
    ripple.style.left = `${x}px`;
    ripple.style.top = `${y}px`;
    layer.appendChild(ripple);

    let cleaned = false;
    const hostLayer = layer;
    const cleanup = () => {
      if (cleaned) return;
      cleaned = true;
      ripple.remove();
      if (hostLayer.childElementCount === 0) {
        hostLayer.remove();
      }
    };
    ripple.addEventListener("animationend", cleanup, { once: true });
    window.setTimeout(cleanup, 600);
  }, []);

  return (
    <MotionConfig reducedMotion="user">
      <div
        className="cb"
        data-theme={theme}
        data-palette={palette}
        onPointerDown={handleRootPointerDown}
        onPointerMove={handleRootPointerMove}
        onPointerOut={handleRootPointerOut}
        onPointerLeave={clearHoveredCard}
      >
        <LiquidGlassMergeFilter />
        <div className="cb-mesh" aria-hidden="true" />

        {/* Hidden file input triggered from Dock / Topbar / Dropzone */}
        <input
          ref={fileInputRef}
          type="file"
          accept=".json,application/json"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void handleJsonUpload(file);
            e.target.value = "";
          }}
        />

        {/* Desktop Floating Left Dock */}
        <aside
          ref={dockRef}
          onPointerMove={(e) => handleGlassPointerMove(dockRef, e)}
          onMouseLeave={() => setHoveredDockIdx(null)}
          className="cb-liquid-dock hidden lg:flex fixed left-4 top-1/2 -translate-y-1/2 z-30 flex-col items-center gap-2 rounded-full p-2"
        >
          <div aria-hidden="true" className="cb-liquid-optics" />
          <div aria-hidden="true" className="cb-glass-merge-layer">
            <motion.div
              className="cb-glass-merge-blob absolute left-2 top-2 h-10 w-10"
              initial={false}
              animate={{
                y:
                  (["overview", "live", "xray", "queries", "settings"].indexOf(activeTab) *
                    48),
              }}
              transition={{ type: "spring", stiffness: 380, damping: 28 }}
            />
            {hoveredDockIdx !== null && (
              <motion.div
                className="cb-glass-merge-blob absolute left-2 top-2 h-10 w-10"
                initial={{ opacity: 0, scale: 0.8 }}
                animate={{
                  opacity: 1,
                  scale: 1,
                  y:
                    hoveredDockIdx < 5
                      ? hoveredDockIdx * 48
                      : 253 + (hoveredDockIdx - 5) * 48,
                }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.18 }}
              />
            )}
          </div>
          {(
            [
              { id: "overview", label: "Overview", icon: LayoutDashboard },
              { id: "live", label: "Live Lab", icon: FlaskConical },
              { id: "xray", label: "Document X-Ray", icon: FileCode2 },
              { id: "queries", label: "Queries", icon: Search },
              { id: "settings", label: "Settings", icon: Settings2 },
            ] as const
          ).map((item, dockIdx) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-label={item.label}
                onMouseEnter={() => setHoveredDockIdx(dockIdx)}
                onClick={() => setActiveTab(item.id)}
                className="cb-dock-btn relative z-[2] h-10 w-10 rounded-full grid place-items-center cursor-pointer"
                style={{
                  background: active ? "var(--lg-dock-active-bg)" : "transparent",
                  boxShadow: active ? "var(--lg-dock-active-shadow)" : undefined,
                  color: "var(--lg-dock-ink)",
                  opacity: active ? 1 : 0.72,
                }}
              >
                <Icon className="h-4 w-4" />
                <span className="cb-tipr">{item.label}</span>
              </button>
            );
          })}
          <div className="relative z-[2] w-6 h-px my-0.5" style={{ background: "var(--hairline)" }} />
          <button
            type="button"
            aria-label="Load JSON Bundle"
            onMouseEnter={() => setHoveredDockIdx(5)}
            onClick={() => fileInputRef.current?.click()}
            className="cb-dock-btn relative z-[2] h-10 w-10 rounded-full grid place-items-center opacity-75 cursor-pointer"
          >
            <Upload className="h-4 w-4" />
            <span className="cb-tipr">Load JSON Bundle</span>
          </button>
          <button
            type="button"
            aria-label="Toggle theme"
            onMouseEnter={() => setHoveredDockIdx(6)}
            onClick={(e) => handleSetTheme(theme === "dark" ? "light" : "dark", e)}
            className="cb-dock-btn relative z-[2] h-10 w-10 rounded-full grid place-items-center opacity-75 cursor-pointer"
          >
            <span className="cb-theme-icon">
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </span>
            <span className="cb-tipr">
              Switch to {theme === "dark" ? "light" : "dark"} mode
            </span>
          </button>
        </aside>

        {/* Mobile Bottom Pill Dock */}
        <nav className="cb-liquid-dock lg:hidden fixed bottom-3 left-1/2 -translate-x-1/2 z-30 flex items-center gap-1 rounded-full px-3 py-1.5">
          <div aria-hidden="true" className="cb-liquid-optics" />
          {(
            [
              { id: "overview", label: "Overview", icon: LayoutDashboard },
              { id: "live", label: "Live", icon: FlaskConical },
              { id: "xray", label: "X-Ray", icon: FileCode2 },
              { id: "queries", label: "Queries", icon: Search },
              { id: "settings", label: "Settings", icon: Settings2 },
            ] as const
          ).map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className="cb-dock-btn relative z-[2] inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium cursor-pointer"
                style={{
                  background: active ? "var(--lg-dock-active-bg)" : "transparent",
                  boxShadow: active ? "var(--lg-dock-active-shadow)" : undefined,
                  color: "var(--lg-dock-ink)",
                }}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Main Workspace Container */}
        <div className="relative z-10 max-w-[1380px] mx-auto px-4 sm:px-6 lg:pl-20 pb-24 lg:pb-12 pt-4">
          {/* Sticky Floating Liquid Glass Top Bar */}
          <header
            ref={headerRef}
            onPointerMove={(e) => handleGlassPointerMove(headerRef, e)}
            className="cb-liquid-bar sticky top-3 z-30 px-4 sm:px-6 py-3 mb-5 flex flex-wrap items-center justify-between gap-4"
          >
            <div aria-hidden="true" className="cb-liquid-optics" />

            <div className="relative z-[2] flex items-center gap-3 min-w-0">
              <div className="cb-liquid-pill h-9 w-9 rounded-2xl grid place-items-center shrink-0">
                <Activity className="h-4 w-4" />
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="text-sm sm:text-base font-bold tracking-tight truncate" style={{ color: "var(--ink)" }}>
                    {bundle.report.dataset_name}
                  </span>
                  <span
                    className="cb-liquid-well inline-flex items-center rounded-full px-2.5 py-0.5 font-mono text-[10px] font-semibold"
                    style={{ color: "var(--ink-2)" }}
                  >
                    ChunkXRay v{bundle.app_version ?? "0.1.0"}
                  </span>
                </div>
                <p className="text-xs truncate" style={{ color: "var(--ink-3)" }}>
                  {bundle.app_tagline ?? "Slice. Measure. Diagnose."}
                </p>
              </div>
            </div>

            <div className="relative z-[2] hidden md:flex items-center">
              <PillTabs<MainTab>
                value={activeTab}
                onChange={setActiveTab}
                tabs={[
                  { id: "overview", label: "Overview", icon: LayoutGrid },
                  { id: "live", label: "Live Lab", icon: FlaskConical },
                  { id: "xray", label: "Document X-Ray", icon: ScanText },
                  { id: "queries", label: "Queries", badge: issueBadgeCount, icon: ListFilter },
                  { id: "settings", label: "Settings", icon: Settings2 },
                ]}
              />
            </div>

            <LiquidGlassContainer className="relative z-[2]">
              <span
                className="cb-liquid-well inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-mono"
                style={{ color: "var(--ink-2)" }}
              >
                <span className="h-2 w-2 rounded-full" style={{ background: "var(--good)" }} />
                {bundle.report.doc_count} docs &middot; {bundle.report.query_count} queries
              </span>
              {isLiveUpload && (
                <button
                  type="button"
                  onClick={handleResetDemo}
                  className="cb-btn cb-glass-btn rounded-full px-3 py-1 text-xs font-medium cursor-pointer"
                >
                  Live Upload &middot; Reset Demo
                </button>
              )}
              <button
                type="button"
                onClick={() => {
                  setSettingsTab("upload");
                  setActiveTab("settings");
                }}
                className="cb-btn-ink cb-btn-up cb-liquid-pill rounded-full px-3.5 py-1.5 text-xs font-semibold cursor-pointer inline-flex items-center gap-1.5"
              >
                <span className="cb-up-glyph">
                  <Upload className="h-3.5 w-3.5" />
                </span>
                <span>Load JSON</span>
              </button>
            </LiquidGlassContainer>
          </header>

          {/* OVERVIEW VIEW */}
          {activeTab === "overview" && (
            <div className="flex flex-col gap-5">
              {/* Header + Scope Row */}
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h1 className="text-xl sm:text-2xl font-bold tracking-tight" style={{ color: "var(--ink)" }}>
                    <RiseTitle text="Retrieval & Structural X-Ray Overview" />
                  </h1>
                  <p className="text-xs font-mono mt-0.5" style={{ color: "var(--ink-3)" }}>
                    Generated {formatUtcDisplay(bundle.report.generated_at_utc)} &middot; top_k={topK} &middot;{" "}
                    {bundle.report.cells.length} matrix cells
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2.5">
                  <Segmented<string>
                    ariaLabel="Retriever channel filter"
                    value={retrieverScope}
                    onChange={setRetrieverScope}
                    options={scopeOptions}
                  />
                  <button
                    type="button"
                    onClick={() => setActiveTab("queries")}
                    className="cb-btn rounded-full px-3.5 py-1.5 text-xs font-medium cursor-pointer"
                  >
                    Inspect Queries
                  </button>
                  <button
                    type="button"
                    onClick={handleExportCsv}
                    className="cb-btn-ink cb-btn-down rounded-full px-3.5 py-1.5 text-xs font-semibold cursor-pointer inline-flex items-center gap-1.5"
                    style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
                  >
                    <span className="cb-down-glyph">
                      <Download className="h-3.5 w-3.5" />
                    </span>
                    <span>Export CSV</span>
                  </button>
                </div>
              </div>

              {/* 4 KPI Tiles + Ocean Gauge Grid */}
              {isAuditOnly ? (
                <div className="flex flex-col gap-4">
                  <div
                    className="cb-pane p-4 flex flex-wrap items-center justify-between gap-3 text-xs"
                    style={{ borderLeft: "3px solid var(--good)" }}
                  >
                    <div>
                      <strong style={{ color: "var(--ink)" }}>Audit-Only Live Session: </strong>
                      <span style={{ color: "var(--ink-2)" }}>
                        All documents were chunked, audited, and indexed with zero static eval queries. Test ad-hoc questions side-by-side or add test questions in Live Lab.
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setActiveTab("live")}
                      className="cb-btn-ink cb-btn-arrow rounded-full px-4 py-1.5 font-semibold cursor-pointer inline-flex items-center gap-1"
                      style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
                    >
                      <span>Open Live Search Playground</span>
                      <span className="cb-arrow-glyph">
                        <ArrowRight className="h-3.5 w-3.5" />
                      </span>
                    </button>
                  </div>

                  <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_310px] gap-4 items-stretch">
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <Land index={0} className="cb-tile cb-tilt-card cb-spotlight cb-sky p-5 flex flex-col justify-between gap-3">
                        <div>
                          <div className="text-xs font-medium uppercase tracking-wider opacity-70">Lowest Damage Strategy</div>
                          <div className="text-2xl font-bold mt-1">{scopeBest?.strategy ?? "N/A"}</div>
                          <div className="text-xs opacity-75 mt-1">
                            Score {scopeBest ? scopeBest.audit.damage_score.toFixed(1) : "0.0"} vs{" "}
                            {scopeWorst ? scopeWorst.audit.damage_score.toFixed(1) : "0.0"} worst
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => setActiveTab("xray")}
                          className="cb-action-link cb-btn-arrow text-xs font-semibold inline-flex items-center gap-1 cursor-pointer w-fit"
                        >
                          <span>Inspect in X-Ray Map</span>
                          <span className="cb-arrow-glyph">
                            <ArrowRight className="h-3.5 w-3.5" />
                          </span>
                        </button>
                      </Land>

                      <Land index={1} className="cb-tile cb-tilt-card cb-spotlight cb-mint p-5 flex flex-col justify-between gap-3">
                        <div>
                          <div className="text-xs font-medium uppercase tracking-wider opacity-70">Zero-Damage Strategies</div>
                          <div className="text-3xl font-bold mt-1">
                            <Count value={zeroDamageCount} decimals={0} />
                          </div>
                          <div className="text-xs opacity-75 mt-1">Strategies preserving all tables &amp; code fences</div>
                        </div>
                      </Land>

                      <Land index={2} className="cb-tile cb-tilt-card cb-spotlight cb-lemon p-5 flex flex-col justify-between gap-3">
                        <div>
                          <div className="text-xs font-medium uppercase tracking-wider opacity-70">Worst Baseline Defects</div>
                          <div className="text-3xl font-bold mt-1">
                            <Count
                              value={
                                scopeWorst
                                  ? scopeWorst.audit.broken_tables +
                                    scopeWorst.audit.split_code_blocks +
                                    scopeWorst.audit.mid_sentence_cuts
                                  : 0
                              }
                              decimals={0}
                            />
                          </div>
                          <div className="text-xs opacity-75 mt-1">
                            {scopeWorst?.strategy ?? "baseline"}: {scopeWorst?.audit.broken_tables ?? 0} tbl &middot;{" "}
                            {scopeWorst?.audit.split_code_blocks ?? 0} code &middot; {scopeWorst?.audit.mid_sentence_cuts ?? 0} cuts
                          </div>
                        </div>
                      </Land>

                      <Land index={3} className="cb-tile cb-tilt-card cb-spotlight cb-coral p-5 flex flex-col justify-between gap-3">
                        <div className="flex items-start justify-between gap-3">
                          <div>
                            <div className="text-xs font-medium uppercase tracking-wider opacity-70">SQLite Cache Hit Rate</div>
                            <div className="text-3xl font-bold mt-1">
                              <Count value={cacheHitPct} decimals={1} suffix="%" />
                            </div>
                            <div className="text-xs opacity-75 mt-1">
                              {bundle.report.cache_hits} hits / {bundle.report.cache_misses} misses
                            </div>
                          </div>
                          <div className="cb-kpi-viz">
                            <Equaliser ratio={cacheHitPct / 100} />
                          </div>
                        </div>
                      </Land>
                    </div>

                    <Land index={4} className="cb-ocean cb-spotlight p-5 flex flex-col justify-between gap-4">
                      <span className="text-xs font-semibold uppercase tracking-wider opacity-80">
                        Structural Health Score
                      </span>
                      <RadialGauge score={healthScore} />
                      <div className="text-xs leading-relaxed opacity-85">
                        Best strategy <strong>{scopeBest?.strategy ?? "N/A"}</strong> scored{" "}
                        <strong>{scopeBest ? scopeBest.audit.damage_score.toFixed(1) : "0.0"}</strong> structural damage across{" "}
                        {bundle.report.doc_count} document(s).
                      </div>
                    </Land>
                  </div>
                </div>
              ) : (
              <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_310px] gap-4 items-stretch">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {/* KPI 1: Best MRR */}
                  <Land index={0} className="cb-tile cb-tilt-card cb-spotlight cb-sky p-5 flex flex-col justify-between gap-3">
                    <div className="flex items-start justify-between gap-3">
                      <div>
                        <div className="text-xs font-medium uppercase tracking-wider opacity-70">Best MRR</div>
                        <div className="text-3xl font-bold mt-1">
                          <Count value={scopeBest ? scopeBest.metrics.mrr : 0} decimals={3} />
                        </div>
                        <div className="text-xs opacity-75 mt-1">
                          {scopeBest ? `${scopeBest.strategy} + ${scopeBest.retriever}` : "N/A"}
                          {scopeBest && scopeWorst && scopeBest !== scopeWorst
                            ? ` (+${(scopeBest.metrics.mrr - scopeWorst.metrics.mrr).toFixed(3)} vs bottom)`
                            : ""}
                        </div>
                      </div>
                      <div className="cb-kpi-viz">
                        <MiniBars values={scopedCells.map((c) => c.metrics.mrr)} />
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => scopeBest && jumpToQueriesForCell(scopeBest)}
                      className="cb-action-link cb-btn-arrow text-xs font-semibold inline-flex items-center gap-1 opacity-85 cursor-pointer w-fit"
                    >
                      <span>Inspect queries</span>
                      <span className="cb-arrow-glyph">
                        <ArrowRight className="h-3.5 w-3.5" />
                      </span>
                    </button>
                  </Land>

                  {/* KPI 2: Best Recall@K */}
                  <Land index={1} className="cb-tile cb-tilt-card cb-spotlight cb-mint p-5 flex flex-col justify-between gap-3">
                    <div className="flex items-start justify-between gap-3">
                      <div>
                        <div className="text-xs font-medium uppercase tracking-wider opacity-70">
                          Best Recall@{topK}
                        </div>
                        <div className="text-3xl font-bold mt-1">
                          <Count
                            value={(scopeBest?.metrics.mean_recall_at[kKey] ?? 0) * 100}
                            decimals={1}
                            suffix="%"
                          />
                        </div>
                        <div className="text-xs opacity-75 mt-1">
                          Ground-truth span hit rate inside top {topK}
                        </div>
                      </div>
                      <div className="cb-kpi-viz">
                        <Spark values={scopedCells.map((c) => c.metrics.mean_recall_at[kKey] ?? 0)} />
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => scopeBest && jumpToQueriesForCell(scopeBest)}
                      className="cb-action-link cb-btn-arrow text-xs font-semibold inline-flex items-center gap-1 opacity-85 cursor-pointer w-fit"
                    >
                      <span>View span recall</span>
                      <span className="cb-arrow-glyph">
                        <ArrowRight className="h-3.5 w-3.5" />
                      </span>
                    </button>
                  </Land>

                  {/* KPI 3: Intact Answer Rate */}
                  <Land index={2} className="cb-tile cb-tilt-card cb-spotlight cb-lemon p-5 flex flex-col justify-between gap-3">
                    <div className="flex items-start justify-between gap-3">
                      <div>
                        <div className="text-xs font-medium uppercase tracking-wider opacity-70">
                          Answer Intact Rate
                        </div>
                        <div className="text-3xl font-bold mt-1">
                          <Count
                            value={(1 - (scopeBest?.metrics.answer_fragmentation_rate ?? 0)) * 100}
                            decimals={1}
                            suffix="%"
                          />
                        </div>
                        <div className="text-xs opacity-75 mt-1">
                          Damage {scopeBest ? scopeBest.audit.damage_score.toFixed(1) : "0.0"} on winner vs{" "}
                          {scopeWorst ? scopeWorst.audit.damage_score.toFixed(1) : "0.0"} worst
                        </div>
                      </div>
                      <div className="cb-kpi-viz">
                        <MiniRing pct={(1 - (scopeBest?.metrics.answer_fragmentation_rate ?? 0)) * 100} />
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        if (scopeBest) setXrayStrategy(scopeBest.strategy);
                        setActiveTab("xray");
                      }}
                      className="cb-action-link cb-btn-arrow text-xs font-semibold inline-flex items-center gap-1 opacity-85 cursor-pointer w-fit"
                    >
                      <span>Open Document X-Ray</span>
                      <span className="cb-arrow-glyph">
                        <ArrowRight className="h-3.5 w-3.5" />
                      </span>
                    </button>
                  </Land>

                  {/* KPI 4: Embedding Cache Hit Rate */}
                  <Land index={3} className="cb-tile cb-tilt-card cb-spotlight cb-coral p-5 flex flex-col justify-between gap-3">
                    <div className="flex items-start justify-between gap-3">
                      <div>
                        <div className="text-xs font-medium uppercase tracking-wider opacity-70">
                          SQLite Cache Hit Rate
                        </div>
                        <div className="text-3xl font-bold mt-1">
                          <Count value={cacheHitPct} decimals={1} suffix="%" />
                        </div>
                        <div className="text-xs opacity-75 mt-1">
                          {bundle.report.cache_hits} hits / {bundle.report.cache_misses} misses
                        </div>
                      </div>
                      <div className="cb-kpi-viz">
                        <Equaliser ratio={cacheHitPct / 100} />
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setSettingsTab("methodology");
                        setActiveTab("settings");
                      }}
                      className="cb-action-link cb-btn-arrow text-xs font-semibold inline-flex items-center gap-1 opacity-85 cursor-pointer w-fit"
                    >
                      <span>Methodology &amp; Settings</span>
                      <span className="cb-arrow-glyph">
                        <ArrowRight className="h-3.5 w-3.5" />
                      </span>
                    </button>
                  </Land>
                </div>

                {/* Ocean Semicircular Health Gauge */}
                <Land index={4} className="cb-ocean cb-spotlight p-5 flex flex-col justify-between gap-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wider opacity-80">
                      Pipeline Integrity Score
                    </span>
                    <InfoDot text="Computed as round((0.5 * MRR + 0.3 * Recall@K + 0.2 * SpanCov) * 100 - min(30, Damage * 0.3)) for the leading config in this scope." />
                  </div>

                  <RadialGauge score={healthScore} />

                  <div className="text-xs leading-relaxed opacity-85">
                    {scopeBest ? (
                      <>
                        <strong>{scopeBest.strategy}</strong> + <strong>{scopeBest.retriever}</strong> keeps{" "}
                        {((1 - scopeBest.metrics.answer_fragmentation_rate) * 100).toFixed(0)}% of answers unbroken with{" "}
                        <strong>{scopeBest.audit.damage_score.toFixed(1)}</strong> structural damage.
                      </>
                    ) : (
                      "No active cells."
                    )}
                  </div>

                  <button
                    type="button"
                    onClick={() => scopeWorst && jumpToQueriesForCell(scopeWorst)}
                    className="cb-action-link cb-btn-arrow text-xs font-semibold inline-flex items-center gap-1 opacity-90 cursor-pointer w-fit"
                  >
                    <span>Inspect failure modes</span>
                    <span className="cb-arrow-glyph">
                      <ArrowRight className="h-3.5 w-3.5" />
                    </span>
                  </button>
                </Land>
              </div>
              )}

              {/* Travelling Lens Comparison Chart */}
              {!isAuditOnly && (
                <>
                  <Land index={5}>
                    <TravellingLensChart
                      cells={scopedCells}
                      topK={topK}
                      onSelectCell={jumpToQueriesForCell}
                    />
                  </Land>

                  {/* Category Heatmap + Root Cause Donut */}
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    <Land index={6}>
                      <CategoryStrategyHeatmap cells={scopedCells} />
                    </Land>
                    <Land index={7}>
                      <RootCauseDonut cells={scopedCells} />
                    </Land>
                  </div>
                </>
              )}

              {/* Full Interactive Leaderboard Table */}
              <Land index={8} className="cb-pane p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <div>
                    <h3 className="text-sm font-semibold" style={{ color: "var(--ink)" }}>
                      Full Chunker &times; Retriever Matrix
                    </h3>
                    <p className="text-xs" style={{ color: "var(--ink-3)" }}>
                      Click any column header to sort &middot; Click any row to inspect per-query root causes
                    </p>
                  </div>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr style={{ borderBottom: "1px solid var(--hairline)", color: "var(--ink-3)" }}>
                        {(
                          [
                            { col: "rank", label: "#" },
                            { col: "strategy", label: "Strategy" },
                            { col: "retriever", label: "Retriever" },
                            { col: "r1", label: "Recall@1" },
                            { col: "rk", label: `Recall@${topK}` },
                            { col: "mrr", label: "MRR" },
                            { col: "nk", label: `NDCG@${topK}` },
                            { col: "cov", label: "Span Cov" },
                            { col: "frag", label: "Frag%" },
                            { col: "damage", label: "Damage" },
                            { col: "ms", label: "Query ms" },
                          ] as const
                        ).map((h) => (
                          <th
                            key={h.col}
                            onClick={() => toggleSort(h.col)}
                            className="text-left font-medium py-2.5 px-2.5 cursor-pointer select-none whitespace-nowrap hover:opacity-100"
                            style={{ color: sortCol === h.col ? "var(--ink)" : "var(--ink-3)" }}
                          >
                            {h.label}
                            {sortCol === h.col ? (sortAsc ? " ▲" : " ▼") : ""}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {sortedScopedCells.map(({ cell, rank }) => {
                        const isWinner = rank === 1;
                        return (
                          <tr
                            key={`${cell.strategy}-${cell.retriever}`}
                            onClick={() => jumpToQueriesForCell(cell)}
                            className="cb-row cb-tap-row cursor-pointer"
                            style={{
                              borderBottom: "1px solid var(--hairline)",
                              boxShadow: isWinner ? "inset 3px 0 0 var(--good)" : undefined,
                            }}
                          >
                            <td className="cb-rank-cell py-2.5 px-2.5 font-mono font-semibold">{rank}</td>
                            <td className="py-2.5 px-2.5 font-medium">{cell.strategy}</td>
                            <td className="py-2.5 px-2.5 font-mono" style={{ color: "var(--ink-2)" }}>
                              {cell.retriever}
                            </td>
                            <td className="py-2.5 px-2.5 font-mono">
                              {(cell.metrics.mean_recall_at["1"] ?? 0).toFixed(3)}
                            </td>
                            <td className="py-2.5 px-2.5 font-mono">
                              {(cell.metrics.mean_recall_at[kKey] ?? 0).toFixed(3)}
                            </td>
                            <td className="py-2.5 px-2.5 font-mono font-semibold">
                              {cell.metrics.mrr.toFixed(3)}
                            </td>
                            <td className="py-2.5 px-2.5 font-mono">
                              {(cell.metrics.mean_ndcg_at[kKey] ?? 0).toFixed(3)}
                            </td>
                            <td className="py-2.5 px-2.5 font-mono">
                              {(cell.metrics.mean_span_coverage_at_5 * 100).toFixed(1)}%
                            </td>
                            <td className="py-2.5 px-2.5 font-mono">
                              {(cell.metrics.answer_fragmentation_rate * 100).toFixed(1)}%
                            </td>
                            <td
                              className="py-2.5 px-2.5 font-mono font-semibold"
                              style={{ color: cell.audit.damage_score === 0 ? "var(--good)" : "var(--bad)" }}
                            >
                              {cell.audit.damage_score.toFixed(1)}
                            </td>
                            <td className="py-2.5 px-2.5 font-mono" style={{ color: "var(--ink-3)" }}>
                              {cell.timing.mean_query_ms.toFixed(2)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </Land>
            </div>
          )}

          {/* LIVE LAB VIEW */}
          {activeTab === "live" && (
            <LiveLabView
              activeSessionId={liveSessionId}
              activeBundle={bundle}
              onAnalyzed={handleLiveAnalyzed}
              onJumpToXRay={openXRayAt}
              onOpenOverview={() => setActiveTab("overview")}
              onToast={showToast}
            />
          )}

          {/* DOCUMENT X-RAY VIEW */}
          {activeTab === "xray" && (
            <XRayMapView
              documents={bundle.documents}
              chunksByStrategy={bundle.chunks_by_strategy}
              damageByStrategy={bundle.damage_by_strategy}
              auditByStrategy={auditByStrategy}
              selectedDocId={xrayDocId}
              selectedStrategy={xrayStrategy}
              selectedChunkIdx={xrayChunkIdx}
              onChangeDoc={setXrayDocId}
              onChangeStrategy={setXrayStrategy}
              onSelectChunkIdx={setXrayChunkIdx}
            />
          )}

          {/* QUERIES VIEW + SLIDE-OVER SHEET */}
          {activeTab === "queries" && (
            isAuditOnly ? (
              <div className="cb-pane p-8 flex flex-col items-center text-center gap-3">
                <h2 className="text-base font-semibold" style={{ color: "var(--ink)" }}>
                  Audit-Only Live Session &mdash; No Evaluation Queries Yet
                </h2>
                <p className="text-xs max-w-lg" style={{ color: "var(--ink-3)" }}>
                  Your documents were chunked, structurally audited, and indexed cleanly. Run ad-hoc side-by-side queries in the Live Search Playground or attach quick inline test questions to populate Recall, MRR, and Root-Cause Diagnoses.
                </p>
                <div className="flex flex-wrap gap-2 mt-1">
                  <button
                    type="button"
                    onClick={() => setActiveTab("live")}
                    className="cb-btn-ink cb-btn-arrow rounded-full px-4 py-2 text-xs font-semibold cursor-pointer inline-flex items-center gap-1.5"
                    style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
                  >
                    <span>Use Live Search Playground or Add Test Questions in Live Lab</span>
                    <span className="cb-arrow-glyph">
                      <ArrowRight className="h-3.5 w-3.5" />
                    </span>
                  </button>
                </div>
              </div>
            ) : (
            <div className="flex flex-col gap-4">
              {/* 4 Summary Tiles */}
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                <div className="cb-pane cb-tilt-card cb-stat-card cb-spotlight p-4">
                  <div className="text-[11px] uppercase tracking-wider" style={{ color: "var(--ink-3)" }}>
                    Passed
                  </div>
                  <div className="text-2xl font-bold mt-1" style={{ color: "var(--good)" }}>
                    {qCounts.pass}
                  </div>
                </div>
                <div className="cb-pane cb-tilt-card cb-stat-card cb-spotlight p-4">
                  <div className="text-[11px] uppercase tracking-wider" style={{ color: "var(--ink-3)" }}>
                    Degraded
                  </div>
                  <div className="text-2xl font-bold mt-1" style={{ color: "var(--warn)" }}>
                    {qCounts.degraded}
                  </div>
                </div>
                <div className="cb-pane cb-tilt-card cb-stat-card cb-spotlight p-4">
                  <div className="text-[11px] uppercase tracking-wider" style={{ color: "var(--ink-3)" }}>
                    Failed
                  </div>
                  <div className="text-2xl font-bold mt-1" style={{ color: "var(--bad)" }}>
                    {qCounts.fail}
                  </div>
                </div>
                <div className="cb-pane cb-tilt-card cb-stat-card cb-spotlight p-4">
                  <div className="text-[11px] uppercase tracking-wider" style={{ color: "var(--ink-3)" }}>
                    Active Cell MRR
                  </div>
                  <div className="text-2xl font-bold mt-1 font-mono" style={{ color: "var(--ink)" }}>
                    {qPrimaryCell ? qPrimaryCell.metrics.mrr.toFixed(3) : "0.000"}
                  </div>
                </div>
              </div>

              {/* Toolbar */}
              <div className="cb-pane p-4 flex flex-col gap-3">
                <div className="flex flex-wrap items-center gap-3">
                  <label className="inline-flex items-center gap-2 text-xs" style={{ color: "var(--ink-3)" }}>
                    <span>Primary</span>
                    <select
                      value={boundedQCellIdx}
                      onChange={(e) => setQCellIdx(Number(e.target.value))}
                      className="rounded-xl px-2.5 py-1.5 text-xs outline-none"
                      style={{ background: "var(--inset)", border: "1px solid var(--hairline)", color: "var(--ink)" }}
                    >
                      {allCells.map((c, idx) => (
                        <option key={`${c.strategy}-${c.retriever}`} value={idx} style={{ background: "var(--pane-solid)", color: "var(--ink)" }}>
                          #{idx + 1} {c.strategy} + {c.retriever} (MRR {c.metrics.mrr.toFixed(3)})
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="inline-flex items-center gap-2 text-xs" style={{ color: "var(--ink-3)" }}>
                    <span>Compare vs</span>
                    <select
                      value={qCompareIdx}
                      onChange={(e) => setQCompareIdx(e.target.value === "none" ? "none" : Number(e.target.value))}
                      className="rounded-xl px-2.5 py-1.5 text-xs outline-none"
                      style={{ background: "var(--inset)", border: "1px solid var(--hairline)", color: "var(--ink)" }}
                    >
                      <option value="none" style={{ background: "var(--pane-solid)", color: "var(--ink)" }}>
                        (none)
                      </option>
                      {allCells.map((c, idx) => (
                        <option key={`${c.strategy}-${c.retriever}`} value={idx} style={{ background: "var(--pane-solid)", color: "var(--ink)" }}>
                          #{idx + 1} {c.strategy} + {c.retriever} (MRR {c.metrics.mrr.toFixed(3)})
                        </option>
                      ))}
                    </select>
                  </label>

                  <button
                    type="button"
                    onClick={() => setQCompareIdx(qCompareIdx === 0 ? "none" : 0)}
                    className="cb-interactive-chip rounded-full px-3 py-1.5 text-xs font-medium cursor-pointer"
                    style={{
                      background: qCompareIdx === 0 ? "var(--pill-bg)" : "var(--inset)",
                      color: qCompareIdx === 0 ? "var(--pill-fg)" : "var(--ink-2)",
                      border: "1px solid var(--hairline)",
                    }}
                  >
                    Compare with Winner
                  </button>

                  <div className="relative flex-1 min-w-[230px]">
                    <Search className="h-3.5 w-3.5 absolute left-3 top-1/2 -translate-y-1/2 opacity-50" />
                    <input
                      type="search"
                      value={qSearch}
                      onChange={(e) => setQSearch(e.target.value)}
                      placeholder="Filter by query ID, question, or cause..."
                      className="w-full rounded-full pl-8 pr-3 py-1.5 text-xs outline-none"
                      style={{ background: "var(--inset)", border: "1px solid var(--hairline)", color: "var(--ink)" }}
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2">
                  <Segmented<"all" | QueryStatus>
                    ariaLabel="Query status filter"
                    value={qStatusFilter}
                    onChange={setQStatusFilter}
                    options={[
                      { id: "all", label: "All", count: qCounts.all },
                      { id: "pass", label: "Passed", count: qCounts.pass },
                      { id: "degraded", label: "Degraded", count: qCounts.degraded },
                      { id: "fail", label: "Failed", count: qCounts.fail },
                    ]}
                  />

                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => setQCategoryFilter("all")}
                      className="cb-interactive-chip rounded-full px-2.5 py-1 text-[11px] font-medium cursor-pointer"
                      style={{
                        background: qCategoryFilter === "all" ? "var(--pill-bg)" : "var(--inset)",
                        color: qCategoryFilter === "all" ? "var(--pill-fg)" : "var(--ink-2)",
                      }}
                    >
                      All Categories
                    </button>
                    {qCategories.map((cat) => (
                      <button
                        key={cat}
                        type="button"
                        onClick={() => setQCategoryFilter(cat)}
                        className="cb-interactive-chip rounded-full px-2.5 py-1 text-[11px] font-mono cursor-pointer"
                        style={{
                          background: qCategoryFilter === cat ? "var(--pill-bg)" : "var(--inset)",
                          color: qCategoryFilter === cat ? "var(--pill-fg)" : "var(--ink-2)",
                        }}
                      >
                        {cat}
                      </button>
                    ))}
                    {qCompareCell && (
                      <div className="ml-2">
                        <Switch checked={qChangedOnly} onChange={setQChangedOnly} label="Changed Only" />
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* Query Table */}
              <div className="cb-pane p-4 overflow-x-auto">
                {filteredQueries.length === 0 ? (
                  <div className="py-10 flex flex-col items-center gap-2 text-xs" style={{ color: "var(--ink-3)" }}>
                    <span>No queries match the active filters.</span>
                    <button
                      type="button"
                      onClick={() => {
                        setQStatusFilter("all");
                        setQCategoryFilter("all");
                        setQSearch("");
                        setQChangedOnly(false);
                      }}
                      className="cb-btn-ink rounded-full px-3 py-1 font-medium cursor-pointer"
                      style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
                    >
                      Reset Filters
                    </button>
                  </div>
                ) : (
                  <table className="w-full text-xs">
                    <thead>
                      <tr style={{ borderBottom: "1px solid var(--hairline)", color: "var(--ink-3)" }}>
                        <th className="text-left font-medium py-2 px-2.5">Query ID</th>
                        <th className="text-left font-medium py-2 px-2.5">Question</th>
                        <th className="text-left font-medium py-2 px-2.5">Rank</th>
                        <th className="text-left font-medium py-2 px-2.5">BM25 / Dense</th>
                        <th className="text-left font-medium py-2 px-2.5">Span Cov</th>
                        <th className="text-left font-medium py-2 px-2.5">Verdict &amp; Cause</th>
                        {qCompareCell && <th className="text-left font-medium py-2 px-2.5">Delta</th>}
                      </tr>
                    </thead>
                    <tbody>
                      {filteredQueries.map((d) => {
                        const cmp = qCompareCell ? cmpDiagById[d.query_id] : undefined;
                        const delta = compareDiagnosisOutcome(d, cmp);
                        const covPct = Math.round(d.best_chunk_coverage * 100);
                        return (
                          <tr
                            key={d.query_id}
                            onClick={() => setInspectedQueryId(d.query_id)}
                            className="cb-row cb-tap-row cursor-pointer"
                            style={{ borderBottom: "1px solid var(--hairline)" }}
                          >
                            <td className="cb-rank-cell py-2.5 px-2.5 font-mono whitespace-nowrap" style={{ color: "var(--ink-2)" }}>
                              {d.query_id}
                            </td>
                            <td className="py-2.5 px-2.5 max-w-md">
                              <div className="font-medium truncate" style={{ color: "var(--ink)" }}>
                                {d.question}
                              </div>
                              <div className="text-[11px] font-mono" style={{ color: "var(--ink-3)" }}>
                                {d.category}
                              </div>
                            </td>
                            <td className="py-2.5 px-2.5 font-mono whitespace-nowrap">
                              {d.observed_rank ? `#${d.observed_rank}` : "Miss"}
                            </td>
                            <td className="py-2.5 px-2.5 font-mono whitespace-nowrap" style={{ color: "var(--ink-3)" }}>
                              {d.bm25_rank ? `#${d.bm25_rank}` : "Miss"} / {d.dense_rank ? `#${d.dense_rank}` : "Miss"}
                            </td>
                            <td className="py-2.5 px-2.5 font-mono whitespace-nowrap">
                              <span className="inline-flex items-center gap-2">
                                <span>{covPct}%</span>
                                <span
                                  className="inline-flex h-1.5 w-12 rounded-full overflow-hidden"
                                  style={{ background: "var(--inset)" }}
                                >
                                  <span
                                    className="h-full rounded-full"
                                    style={{
                                      width: `${covPct}%`,
                                      background:
                                        covPct >= 95 ? "var(--good)" : covPct >= 50 ? "var(--warn)" : "var(--bad)",
                                    }}
                                  />
                                </span>
                              </span>
                            </td>
                            <td className="py-2.5 px-2.5 whitespace-nowrap">
                              <span className="inline-flex items-center gap-1.5">
                                <span
                                  className="cb-status-dot h-2 w-2 rounded-full"
                                  style={{ background: statusDotColor(d.status) }}
                                />
                                <span className="font-mono">{d.primary_cause}</span>
                              </span>
                            </td>
                            {qCompareCell && (
                              <td className="py-2.5 px-2.5 font-mono whitespace-nowrap">
                                {delta === "improved" ? (
                                  <span style={{ color: "var(--good)" }}>IMPROVED ↑</span>
                                ) : delta === "regressed" ? (
                                  <span style={{ color: "var(--bad)" }}>REGRESSED ↓</span>
                                ) : (
                                  <span style={{ color: "var(--ink-3)" }}>SAME</span>
                                )}
                              </td>
                            )}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                )}
              </div>
            </div>
            )
          )}

          {/* SETTINGS, METHODOLOGY & UPLOAD VIEW */}
          {activeTab === "settings" && (
            <div className="flex flex-col gap-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-xl font-bold" style={{ color: "var(--ink)" }}>
                    Settings, Report Loader &amp; Methodology
                  </h2>
                  <p className="text-xs" style={{ color: "var(--ink-3)" }}>
                    Customize Corbel themes, load custom ChunkXRay JSON exports locally, or inspect IR formulas
                  </p>
                </div>
                <Segmented<SettingsSubTab>
                  ariaLabel="Settings section"
                  value={settingsTab}
                  onChange={setSettingsTab}
                  options={[
                    { id: "appearance", label: "Appearance" },
                    { id: "upload", label: "Load Report" },
                    { id: "methodology", label: "Parameters & Metrics" },
                  ]}
                />
              </div>

              {settingsTab === "appearance" && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <div className="cb-pane p-5 flex flex-col gap-4">
                    <div>
                      <h3 className="text-sm font-semibold">Theme Surface</h3>
                      <p className="text-xs mt-0.5" style={{ color: "var(--ink-3)" }}>
                        Toggles Light &amp; Dark surfaces with Corbel&apos;s circular View Transition wipe
                      </p>
                    </div>
                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={(e) => handleSetTheme("light", e)}
                        className="cb-interactive-chip rounded-2xl px-4 py-2 text-xs font-semibold cursor-pointer inline-flex items-center gap-2"
                        style={{
                          background: theme === "light" ? "var(--pill-bg)" : "var(--inset)",
                          color: theme === "light" ? "var(--pill-fg)" : "var(--ink-2)",
                          border: "1px solid var(--hairline)",
                        }}
                      >
                        <Sun className="h-3.5 w-3.5" />
                        <span>Light Mode</span>
                      </button>
                      <button
                        type="button"
                        onClick={(e) => handleSetTheme("dark", e)}
                        className="cb-interactive-chip rounded-2xl px-4 py-2 text-xs font-semibold cursor-pointer inline-flex items-center gap-2"
                        style={{
                          background: theme === "dark" ? "var(--pill-bg)" : "var(--inset)",
                          color: theme === "dark" ? "var(--pill-fg)" : "var(--ink-2)",
                          border: "1px solid var(--hairline)",
                        }}
                      >
                        <Moon className="h-3.5 w-3.5" />
                        <span>Dark Mode</span>
                      </button>
                    </div>
                  </div>

                  <div className="cb-pane p-5 flex flex-col gap-4">
                    <div>
                      <h3 className="text-sm font-semibold">Corbel Color Palette</h3>
                      <p className="text-xs mt-0.5" style={{ color: "var(--ink-3)" }}>
                        Choose between restrained Mono or pastel/ocean/sage accents
                      </p>
                    </div>
                    <PalettePicker value={palette} onChange={handleSetPalette} />
                  </div>
                </div>
              )}

              {settingsTab === "upload" && (
                <div className="cb-pane p-6 flex flex-col gap-4">
                  <div>
                    <h3 className="text-sm font-semibold">Load Any ChunkXRay Web JSON Bundle</h3>
                    <p className="text-xs mt-0.5" style={{ color: "var(--ink-3)" }}>
                      Parsed 100% locally in your browser via <code>File.text()</code> — zero data leaves your machine.
                    </p>
                  </div>

                  <div
                    onDragOver={(e) => {
                      e.preventDefault();
                      setDragActive(true);
                    }}
                    onDragLeave={() => setDragActive(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setDragActive(false);
                      const file = e.dataTransfer.files?.[0];
                      if (file) void handleJsonUpload(file);
                    }}
                    className="cb-dropzone cb-hover-card cb-spotlight cb-tap-box rounded-3xl p-8 text-center flex flex-col items-center gap-3 transition-colors"
                    style={{
                      background: dragActive ? "var(--inset)" : "transparent",
                      border: `2px dashed ${dragActive ? "var(--ink)" : "var(--hairline)"}`,
                    }}
                  >
                    <Upload className="cb-dropzone-icon h-7 w-7 opacity-70" />
                    <div className="text-sm font-medium">
                      Drag &amp; drop a <code>--web-json-out</code> JSON file here
                    </div>
                    <p className="text-xs font-mono" style={{ color: "var(--ink-3)" }}>
                      chunkxray compare &lt;docs&gt; &lt;eval.yaml&gt; --web-json-out report-bundle.json
                    </p>
                    <div className="flex flex-wrap items-center gap-2 mt-1">
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className="cb-btn-ink rounded-full px-4 py-1.5 text-xs font-semibold cursor-pointer"
                        style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
                      >
                        Choose JSON File
                      </button>
                      <button
                        type="button"
                        onClick={handleResetDemo}
                        className="cb-btn rounded-full px-4 py-1.5 text-xs font-medium cursor-pointer"
                      >
                        Reset to OrbitKV Demo
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {settingsTab === "methodology" && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <div className="cb-pane p-5 flex flex-col gap-3">
                    <h3 className="text-sm font-semibold">1. Experiment Parameters</h3>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 text-xs">
                      {(
                        [
                          ["Chunk Size", `${bundle.report.config.chunk_size} chars`],
                          ["Chunk Overlap", `${bundle.report.config.chunk_overlap} chars`],
                          ["Top K", String(topK)],
                          ["Min Span Cov", String(bundle.report.config.min_coverage)],
                          [
                            "Embedding Model",
                            bundle.report.config.use_mock_models
                              ? "HashEmbedder (Mock)"
                              : bundle.report.config.embedding_model,
                          ],
                          ["Reranker Model", rerankerDisplay],
                          ["Corpus Scale", `${bundle.report.doc_count} docs / ${bundle.report.query_count} queries`],
                          ["SQLite Cache", `${bundle.report.cache_hits} hits / ${bundle.report.cache_misses} misses`],
                        ] as const
                      ).map(([k, v]) => (
                        <div
                          key={k}
                          className="cb-meta-row flex justify-between gap-2 py-2"
                          style={{ borderBottom: "1px solid var(--hairline)" }}
                        >
                          <span style={{ color: "var(--ink-3)" }}>{k}</span>
                          <span className="font-mono font-medium text-right">{v}</span>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="cb-pane p-5 flex flex-col gap-3">
                    <h3 className="text-sm font-semibold">2. Metric Quick-Reference</h3>
                    <div className="flex flex-col text-xs">
                      {(
                        [
                          ["Recall@K", "Share of ground-truth spans retrieved in top K (>= min_coverage)."],
                          ["MRR", "Mean Reciprocal Rank (1 / first relevant rank)."],
                          ["NDCG@K", "Graded ranking quality with per-evidence deduplication (<= 1.0)."],
                          ["Span Cov", "Fraction of the true answer kept in the best retrieved chunk."],
                          ["Frag%", "Queries where no single chunk kept 100% of the answer intact."],
                          ["Damage Score", "10*broken_tables + 8*split_code + 5*orphan_headings + 2*mid_cuts + 2*oversized + tiny."],
                        ] as const
                      ).map(([m, desc]) => (
                        <div
                          key={m}
                          className="cb-meta-row grid grid-cols-[110px_minmax(0,1fr)] gap-3 py-2"
                          style={{ borderBottom: "1px solid var(--hairline)" }}
                        >
                          <span className="font-mono font-semibold">{m}</span>
                          <span style={{ color: "var(--ink-2)" }}>{desc}</span>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="cb-pane p-5 flex flex-col gap-2">
                    <h3 className="text-sm font-semibold">3. Methodology Notes</h3>
                    {bundle.report.methodology_notes.map((note, idx) => (
                      <div key={idx} className="cb-meta-row flex items-start gap-2 text-xs py-1.5" style={{ borderBottom: "1px solid var(--hairline)", color: "var(--ink-2)" }}>
                        <Check className="h-3.5 w-3.5 shrink-0 mt-0.5" style={{ color: "var(--good)" }} />
                        <span>{note}</span>
                      </div>
                    ))}
                  </div>

                  <div className="cb-pane p-5 flex flex-col gap-2">
                    <h3 className="text-sm font-semibold">4. Honest Scope &amp; Limitations</h3>
                    {(
                      [
                        ["Retrieval Only —", "ChunkXRay evaluates ingestion offsets, chunk integrity, and top-K ranking—not downstream LLM synthesis or hallucination."],
                        ["Embedded Text PDFs —", "Scanned image-only PDFs lack text layers and require OCR; ChunkXRay emits explicit ingest warnings."],
                        ["Offset Invariant —", "Every highlight and match verifies doc.text[start_char:end_char] == chunk.text under CRLF -> LF normalization."],
                      ] as const
                    ).map(([head, body]) => (
                      <div key={head} className="cb-meta-row text-xs py-1.5" style={{ borderBottom: "1px solid var(--hairline)", color: "var(--ink-2)" }}>
                        <strong style={{ color: "var(--ink)" }}>{head} </strong>
                        <span>{body}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Slide-Over Query Diagnosis Side Sheet */}
        <Sheet
          open={inspectedDiagnosis !== null}
          onClose={() => setInspectedQueryId(null)}
          subtitle={
            inspectedDiagnosis && qPrimaryCell
              ? `${inspectedDiagnosis.query_id} · ${inspectedDiagnosis.category} · ${qPrimaryCell.strategy} + ${qPrimaryCell.retriever}`
              : undefined
          }
          title={inspectedDiagnosis?.question ?? ""}
        >
          {inspectedDiagnosis && qPrimaryCell && (() => {
            const rq = resolvedQueryById[inspectedDiagnosis.query_id];
            const ev = rq?.evidence[0];
            const evalRes = queryEvalById[inspectedDiagnosis.query_id];
            const cmp = qCompareCell ? cmpDiagById[inspectedDiagnosis.query_id] : undefined;
            const stepPass = [
              true,
              inspectedDiagnosis.best_chunk_coverage >= 0.95 &&
                inspectedDiagnosis.overlapping_damage.length === 0,
              inspectedDiagnosis.observed_rank !== null,
              inspectedDiagnosis.observed_rank === 1,
            ];
            const stepLabels = ["Ingested", "Intact Chunk", `In Top-${topK}`, "Rank #1"];

            return (
              <div className="flex flex-col gap-4 text-xs">
                {/* 4-Stage Pipeline Stepper */}
                <div className="cb-stat-card cb-hover-card cb-spotlight rounded-2xl p-3.5" style={{ background: "var(--inset)", border: "1px solid var(--hairline)" }}>
                  <div className="text-[10.5px] uppercase tracking-wider mb-2.5" style={{ color: "var(--ink-3)" }}>
                    4-Stage Retrieval Pipeline
                  </div>
                  <div className="grid grid-cols-4 gap-2">
                    {stepLabels.map((lbl, idx) => (
                      <div key={lbl} className="flex flex-col items-center text-center gap-1.5">
                        <span
                          className="h-6 w-6 rounded-full grid place-items-center text-[11px] font-bold"
                          style={{
                            background: stepPass[idx] ? "var(--good-bg)" : "var(--bad-bg)",
                            color: stepPass[idx] ? "var(--good)" : "var(--bad)",
                          }}
                        >
                          {stepPass[idx] ? "✓" : "×"}
                        </span>
                        <span className="text-[11px] font-medium">{lbl}</span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Channel Metrics */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                  {[
                    ["Active Rank", inspectedDiagnosis.observed_rank ? `#${inspectedDiagnosis.observed_rank}` : "Miss"],
                    ["BM25 Rank", inspectedDiagnosis.bm25_rank ? `#${inspectedDiagnosis.bm25_rank}` : "Miss"],
                    ["Dense Rank", inspectedDiagnosis.dense_rank ? `#${inspectedDiagnosis.dense_rank}` : "Miss"],
                    ["Span Cov", `${Math.round(inspectedDiagnosis.best_chunk_coverage * 100)}%`],
                  ].map(([k, v]) => (
                    <div key={k} className="cb-stat-card cb-hover-card cb-spotlight rounded-xl p-2.5" style={{ background: "var(--inset)", border: "1px solid var(--hairline)" }}>
                      <div className="text-[10px] uppercase" style={{ color: "var(--ink-3)" }}>
                        {k}
                      </div>
                      <div className="text-sm font-mono font-bold mt-0.5">{v}</div>
                    </div>
                  ))}
                </div>

                {/* Ground Truth + Jump to X-Ray */}
                {ev && (
                  <div className="cb-stat-card cb-hover-card cb-spotlight rounded-2xl p-3.5 flex flex-col gap-2" style={{ background: "var(--inset)", border: "1px solid var(--hairline)" }}>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-[11px]" style={{ color: "var(--ink-3)" }}>
                        Ground Truth &middot; {ev.doc_id} ({ev.start_char}..{ev.end_char})
                      </span>
                      <button
                        type="button"
                        onClick={() => openXRayAt(qPrimaryCell.strategy, ev.doc_id, ev.start_char, ev.end_char)}
                        className="cb-btn-ink cb-btn-arrow rounded-full px-3 py-1 text-[11px] font-semibold cursor-pointer inline-flex items-center gap-1"
                        style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
                      >
                        <span>Open in Document X-Ray</span>
                        <span className="cb-arrow-glyph">
                          <ArrowRight className="h-3 w-3" />
                        </span>
                      </button>
                    </div>
                    <pre className="font-mono text-[11.5px] whitespace-pre-wrap break-words" style={{ color: "var(--ink)" }}>
                      {ev.text_preview}
                    </pre>
                  </div>
                )}

                {/* Compare vs Delta */}
                {qCompareCell && cmp && (
                  <div className="cb-stat-card cb-hover-card cb-spotlight rounded-2xl p-3.5" style={{ background: "var(--inset)", borderLeft: "3px solid var(--good)" }}>
                    <div className="font-semibold mb-1">
                      Before &rarr; After vs {qCompareCell.strategy} + {qCompareCell.retriever}
                    </div>
                    <div className="font-mono text-[11.5px]" style={{ color: "var(--ink-2)" }}>
                      Status: {inspectedDiagnosis.status.toUpperCase()} &rarr; {cmp.status.toUpperCase()} &middot; Rank:{" "}
                      {inspectedDiagnosis.observed_rank ? `#${inspectedDiagnosis.observed_rank}` : "Miss"} &rarr;{" "}
                      {cmp.observed_rank ? `#${cmp.observed_rank}` : "Miss"} &middot; Cov:{" "}
                      {Math.round(cmp.best_chunk_coverage * 100)}%
                    </div>
                  </div>
                )}

                {/* Overlapping Structural Damage */}
                {inspectedDiagnosis.overlapping_damage.length > 0 && (
                  <div className="cb-stat-card cb-hover-card cb-spotlight rounded-2xl p-3.5" style={{ background: "var(--bad-bg)" }}>
                    <div className="font-semibold mb-1.5" style={{ color: "var(--bad)" }}>
                      Overlapping Structural Damage ({inspectedDiagnosis.overlapping_damage.length})
                    </div>
                    {inspectedDiagnosis.overlapping_damage.map((evItem, i) => (
                      <p key={i} className="font-mono text-[11px] mb-1">
                        {evItem.explanation}
                      </p>
                    ))}
                  </div>
                )}

                {/* Recommendation */}
                <div className="cb-stat-card cb-hover-card cb-spotlight rounded-2xl p-3.5" style={{ background: "var(--inset)", borderLeft: "3px solid var(--ink)" }}>
                  <div className="text-[10.5px] uppercase tracking-wider mb-1" style={{ color: "var(--ink-3)" }}>
                    Recommended Fix ({inspectedDiagnosis.primary_cause})
                  </div>
                  <p>{inspectedDiagnosis.recommendation}</p>
                </div>

                {/* Top-K Retrieved Chunks */}
                {evalRes && evalRes.hits.length > 0 && (
                  <div className="flex flex-col gap-2">
                    <div className="text-[10.5px] uppercase tracking-wider" style={{ color: "var(--ink-3)" }}>
                      Top-{evalRes.hits.length} Retrieved Chunks
                    </div>
                    {evalRes.hits.map((hit) => (
                      <div key={hit.chunk_id} className="cb-hit-card cb-spotlight rounded-xl p-2.5" style={{ background: "var(--inset)", border: "1px solid var(--hairline)" }}>
                        <div className="flex justify-between font-mono text-[11px] mb-1" style={{ color: "var(--ink-3)" }}>
                          <span>
                            #{hit.rank} {hit.chunk_id}
                          </span>
                          <span>score {hit.score.toFixed(4)}</span>
                        </div>
                        <pre className="font-mono text-[11px] whitespace-pre-wrap break-words" style={{ color: "var(--ink-2)" }}>
                          {lookupChunkSnippet(qPrimaryCell.strategy, hit.doc_id, hit.start_char, hit.end_char)}
                        </pre>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })()}
        </Sheet>

        {/* Corbel Floating Toast */}
        <AnimatePresence>
          {toast && (
            <motion.div
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 16 }}
              transition={{ duration: 0.2, ease: EXPO }}
              role="status"
              className="fixed bottom-16 lg:bottom-6 right-5 z-50 rounded-full px-4 py-2 text-xs font-medium shadow-xl"
              style={{
                background: toast.tone === "bad" ? "var(--bad)" : "var(--dock)",
                color: toast.tone === "bad" ? "#ffffff" : "var(--dock-ink)",
              }}
            >
              {toast.msg}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </MotionConfig>
  );
}
