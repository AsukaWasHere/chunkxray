"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { motion } from "motion/react";
import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  ChevronUp,
  FileText,
  FlaskConical,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import type {
  AnalyzeResponse,
  EngineHealthResponse,
  InlineEvalDraft,
  PlaygroundCompareResponse,
  PlaygroundSearchResponse,
  StrategyAuditReport,
  XRayBundlePayload,
} from "@/lib/xray-types";
import { parseXRayBundle } from "@/lib/xray-types";
import { Land, Switch } from "@/components/ui/corbel-primitives";

const DEFAULT_API_BASE = process.env.NEXT_PUBLIC_CHUNKXRAY_API ?? "http://127.0.0.1:8000";

const ALL_STRATEGIES = ["fixed", "recursive", "sentence", "structure"] as const;
const ALL_RETRIEVERS = [
  { id: "bm25", label: "BM25S" },
  { id: "dense", label: "Dense (ONNX)" },
  { id: "hybrid", label: "Hybrid RRF" },
  { id: "rerank", label: "Rerank" },
] as const;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function shortRet(name: string): string {
  if (name === "hybrid_rrf") return "hybrid";
  if (name === "hybrid_rerank") return "rerank";
  return name;
}

export function LiveLabView({
  activeSessionId,
  activeBundle,
  onAnalyzed,
  onJumpToXRay,
  onOpenOverview,
  onToast,
}: {
  activeSessionId: string | null;
  activeBundle: XRayBundlePayload;
  onAnalyzed: (sessionId: string, nextBundle: XRayBundlePayload) => void;
  onJumpToXRay: (strategy: string, docId: string, startChar: number, endChar: number) => void;
  onOpenOverview: () => void;
  onToast: (msg: string, tone?: "good" | "bad") => void;
}) {
  const [health, setHealth] = useState<EngineHealthResponse | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);

  // Dropzone & config state
  const [files, setFiles] = useState<File[]>([]);
  const [evalFile, setEvalFile] = useState<File | null>(null);
  const [dragDocs, setDragDocs] = useState(false);
  const [chunkSize, setChunkSize] = useState(400);
  const [chunkOverlap, setChunkOverlap] = useState(50);
  const [selectedStrategies, setSelectedStrategies] = useState<string[]>([
    "fixed",
    "recursive",
    "sentence",
    "structure",
  ]);
  const [selectedRetrievers, setSelectedRetrievers] = useState<string[]>([
    "bm25",
    "dense",
    "hybrid",
  ]);
  const [mockModels, setMockModels] = useState(false);
  const [showOptionalEval, setShowOptionalEval] = useState(false);
  const [inlineDrafts, setInlineDrafts] = useState<InlineEvalDraft[]>([]);
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);

  // Side-by-Side Live Playground state
  const availableStrategies = useMemo(
    () => Object.keys(activeBundle.chunks_by_strategy),
    [activeBundle],
  );
  const availableRetrievers = useMemo(
    () =>
      Array.from(new Set(activeBundle.report.cells.map((c) => shortRet(c.retriever)))),
    [activeBundle],
  );

  const [pgQuery, setPgQuery] = useState("");
  const [leftStrategy, setLeftStrategy] = useState("fixed");
  const [leftRetriever, setLeftRetriever] = useState("bm25");
  const [rightStrategy, setRightStrategy] = useState("structure");
  const [rightRetriever, setRightRetriever] = useState("hybrid");
  const [topK, setTopK] = useState(3);
  const [searching, setSearching] = useState(false);
  const [compareResult, setCompareResult] = useState<PlaygroundCompareResponse | null>(null);

  const docsInputRef = useRef<HTMLInputElement>(null);
  const evalInputRef = useRef<HTMLInputElement>(null);

  const pingHealth = useCallback(async () => {
    setCheckingHealth(true);
    try {
      const resp = await fetch(`${DEFAULT_API_BASE}/api/health`, { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const json = (await resp.json()) as EngineHealthResponse;
      setHealth(json);
    } catch {
      setHealth(null);
    } finally {
      setCheckingHealth(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    fetch(`${DEFAULT_API_BASE}/api/health`, { cache: "no-store" })
      .then((resp) => (resp.ok ? (resp.json() as Promise<EngineHealthResponse>) : Promise.reject(new Error("offline"))))
      .then((data) => {
        if (!cancelled) setHealth(data);
      })
      .catch(() => {
        if (!cancelled) setHealth(null);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const addDroppedFiles = (incoming: FileList | File[]) => {
    const allowed = [".pdf", ".md", ".markdown", ".txt"];
    const nextList = [...files];
    let rejected = 0;
    Array.from(incoming).forEach((f) => {
      const lower = f.name.toLowerCase();
      if (!allowed.some((ext) => lower.endsWith(ext))) {
        rejected++;
        return;
      }
      if (!nextList.some((existing) => existing.name === f.name && existing.size === f.size)) {
        if (nextList.length < 10) nextList.push(f);
      }
    });
    if (rejected > 0) {
      onToast("Only .pdf, .md, .markdown, and .txt files are accepted.", "bad");
    }
    setFiles(nextList);
    setAnalyzeError(null);
  };

  const toggleItem = (list: string[], id: string, minOne: boolean): string[] => {
    if (list.includes(id)) {
      if (minOne && list.length <= 1) return list;
      return list.filter((x) => x !== id);
    }
    return [...list, id];
  };

  const addDraftQuestion = () => {
    const defaultDoc = files[0]?.name ?? activeBundle.documents[0]?.doc_id ?? "document.md";
    setInlineDrafts((prev) => [
      ...prev,
      {
        id: `draft-${Date.now()}-${prev.length}`,
        question: "",
        doc_id: defaultDoc,
        expected_text: "",
        category: "custom",
      },
    ]);
  };

  const handleAnalyze = async () => {
    if (files.length === 0) {
      onToast("Drop or select at least one PDF, Markdown, or TXT file first.", "bad");
      return;
    }
    setAnalyzing(true);
    setAnalyzeError(null);
    setCompareResult(null);

    try {
      const form = new FormData();
      files.forEach((f) => form.append("files", f));
      if (evalFile) {
        form.append("eval_file", evalFile);
      } else {
        const validDrafts = inlineDrafts.filter(
          (d) => d.question.trim() && d.doc_id.trim() && d.expected_text.trim(),
        );
        if (validDrafts.length > 0) {
          form.append(
            "inline_queries_json",
            JSON.stringify(
              validDrafts.map((d) => ({
                question: d.question.trim(),
                doc_id: d.doc_id.trim(),
                expected_text: d.expected_text.trim(),
                category: d.category.trim() || "custom",
              })),
            ),
          );
        }
      }

      form.append("strategies", selectedStrategies.join(","));
      form.append("retrievers", selectedRetrievers.join(","));
      form.append("chunk_size", String(chunkSize));
      form.append("chunk_overlap", String(Math.min(chunkOverlap, Math.max(0, chunkSize - 10))));
      form.append("top_k", String(topK));
      form.append("use_mock_models", mockModels ? "true" : "false");

      const resp = await fetch(`${DEFAULT_API_BASE}/api/analyze`, {
        method: "POST",
        body: form,
      });
      const json: unknown = await resp.json();
      if (!resp.ok) {
        const errDetail =
          typeof json === "object" && json !== null && "detail" in json
            ? String((json as { detail: unknown }).detail)
            : `HTTP ${resp.status}`;
        throw new Error(errDetail);
      }

      const typed = json as AnalyzeResponse;
      const validatedBundle = parseXRayBundle(typed.bundle);
      const strats = Object.keys(validatedBundle.chunks_by_strategy);
      const rets = Array.from(
        new Set(validatedBundle.report.cells.map((c) => shortRet(c.retriever))),
      );
      setLeftStrategy(strats.includes("fixed") ? "fixed" : (strats[0] ?? "fixed"));
      setLeftRetriever(rets.includes("bm25") ? "bm25" : (rets[0] ?? "bm25"));
      setRightStrategy(strats.includes("structure") ? "structure" : (strats[strats.length - 1] ?? "structure"));
      setRightRetriever(rets.includes("hybrid") ? "hybrid" : (rets[rets.length - 1] ?? "bm25"));

      onAnalyzed(typed.session_id, validatedBundle);
      if (typed.ingest_warnings.length > 0) {
        onToast(`Analyzed ${validatedBundle.documents.length} doc(s) with ${typed.ingest_warnings.length} skipped warning(s).`);
      }
      void pingHealth();
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Could not reach local Python engine at http://127.0.0.1:8000.";
      setAnalyzeError(message);
      onToast(message, "bad");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleLiveSearch = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!activeSessionId) {
      onToast("Run Analyze Dropped Documents first to create a live search session.", "bad");
      return;
    }
    const cleanQuery = pgQuery.trim();
    if (!cleanQuery) {
      onToast("Enter a question to test live retrieval.", "bad");
      return;
    }
    setSearching(true);
    try {
      const resp = await fetch(`${DEFAULT_API_BASE}/api/playground/compare`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: activeSessionId,
          query: cleanQuery,
          left: { strategy: leftStrategy, retriever: leftRetriever },
          right: { strategy: rightStrategy, retriever: rightRetriever },
          top_k: topK,
        }),
      });
      const json: unknown = await resp.json();
      if (!resp.ok) {
        const errDetail =
          typeof json === "object" && json !== null && "detail" in json
            ? String((json as { detail: unknown }).detail)
            : `HTTP ${resp.status}`;
        throw new Error(errDetail);
      }
      setCompareResult(json as PlaygroundCompareResponse);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Live search failed.", "bad");
    } finally {
      setSearching(false);
    }
  };

  const auditList: StrategyAuditReport[] = useMemo(() => {
    const seen = new Set<string>();
    const out: StrategyAuditReport[] = [];
    activeBundle.report.cells.forEach((c) => {
      if (!seen.has(c.strategy)) {
        seen.add(c.strategy);
        out.push(c.audit);
      }
    });
    return out.sort((a, b) => a.damage_score - b.damage_score);
  }, [activeBundle]);

  const renderSearchColumn = (
    title: string,
    strategyVal: string,
    onStrategyChange: (v: string) => void,
    retrieverVal: string,
    onRetrieverChange: (v: string) => void,
    result: PlaygroundSearchResponse | null,
    accentGood: boolean,
  ) => (
    <div
      className="cb-pane p-4 flex flex-col gap-3"
      style={{ borderTop: `3px solid ${accentGood ? "var(--good)" : "var(--warn)"}` }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--ink-3)" }}>
          {title}
        </span>
        <div className="flex items-center gap-2">
          <select
            aria-label={`${title} strategy`}
            value={strategyVal}
            onChange={(e) => onStrategyChange(e.target.value)}
            className="rounded-xl px-2.5 py-1 text-xs outline-none"
            style={{ background: "var(--inset)", border: "1px solid var(--hairline)", color: "var(--ink)" }}
          >
            {availableStrategies.map((s) => (
              <option key={s} value={s} style={{ background: "var(--pane-solid)", color: "var(--ink)" }}>
                {s}
              </option>
            ))}
          </select>
          <select
            aria-label={`${title} retriever`}
            value={retrieverVal}
            onChange={(e) => onRetrieverChange(e.target.value)}
            className="rounded-xl px-2.5 py-1 text-xs outline-none"
            style={{ background: "var(--inset)", border: "1px solid var(--hairline)", color: "var(--ink)" }}
          >
            {availableRetrievers.map((r) => (
              <option key={r} value={r} style={{ background: "var(--pane-solid)", color: "var(--ink)" }}>
                {r}
              </option>
            ))}
          </select>
        </div>
      </div>

      {result ? (
        <div className="flex flex-col gap-2.5">
          <div className="flex items-center justify-between text-[11px] font-mono" style={{ color: "var(--ink-3)" }}>
            <span>
              {result.strategy} + {result.retriever}
            </span>
            <span>
              {result.hits.length} hits &middot; {result.latency_ms.toFixed(2)} ms
            </span>
          </div>

          {result.hits.length === 0 ? (
            <div className="py-6 text-center text-xs" style={{ color: "var(--ink-3)" }}>
              Zero matching chunks returned.
            </div>
          ) : (
            result.hits.map((hit) => (
              <div
                key={hit.chunk_id}
                className="cb-hit-card cb-spotlight rounded-2xl p-3 flex flex-col gap-2 text-xs"
                style={{ background: "var(--inset)", border: "1px solid var(--hairline)" }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono font-semibold" style={{ color: "var(--ink)" }}>
                    #{hit.rank} {hit.chunk_id}
                  </span>
                  <span className="font-mono text-[11px]" style={{ color: "var(--ink-3)" }}>
                    score {hit.score.toFixed(4)} &middot; p.{hit.page_numbers.join(",") || "1"}
                  </span>
                </div>

                {hit.heading_path.length > 0 && (
                  <div className="text-[11px] font-mono" style={{ color: "var(--good)" }}>
                    [Section: {hit.heading_path.join(" > ")}]
                  </div>
                )}

                {hit.overlapping_damage.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {hit.overlapping_damage.map((dmg, idx) => (
                      <span
                        key={idx}
                        title={dmg.explanation}
                        className="rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase"
                        style={{ background: "var(--bad-bg)", color: "var(--bad)" }}
                      >
                        {dmg.kind.replace(/_/g, " ")}
                      </span>
                    ))}
                  </div>
                )}

                <pre className="font-mono text-[11.5px] whitespace-pre-wrap break-words leading-relaxed" style={{ color: "var(--ink-2)" }}>
                  {hit.text}
                </pre>

                <div className="flex items-center justify-between gap-2 pt-1" style={{ borderTop: "1px solid var(--hairline)" }}>
                  <span className="font-mono text-[10.5px]" style={{ color: "var(--ink-3)" }}>
                    {hit.doc_id} ({hit.start_char}..{hit.end_char})
                  </span>
                  <button
                    type="button"
                    onClick={() => onJumpToXRay(result.strategy, hit.doc_id, hit.start_char, hit.end_char)}
                    className="cb-action-link cb-btn-arrow inline-flex items-center gap-1 text-[11px] font-semibold cursor-pointer"
                    style={{ color: "var(--ink)" }}
                  >
                    <span>Jump to Chunk in X-Ray Map</span>
                    <span className="cb-arrow-glyph">
                      <ArrowRight className="h-3 w-3" />
                    </span>
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      ) : (
        <div className="py-10 text-center text-xs" style={{ color: "var(--ink-3)" }}>
          Submit a live query above to compare chunks side by side.
        </div>
      )}
    </div>
  );

  return (
    <div className="flex flex-col gap-5">
      {/* Hidden File Inputs */}
      <input
        ref={docsInputRef}
        type="file"
        multiple
        accept=".pdf,.md,.markdown,.txt"
        className="hidden"
        onChange={(e) => {
          if (e.target.files) addDroppedFiles(e.target.files);
          e.target.value = "";
        }}
      />
      <input
        ref={evalInputRef}
        type="file"
        accept=".yaml,.yml,.json"
        className="hidden"
        onChange={(e) => {
          const picked = e.target.files?.[0] ?? null;
          setEvalFile(picked);
          e.target.value = "";
        }}
      />

      {/* Top Row + Engine Status Pill */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold tracking-tight flex items-center gap-2" style={{ color: "var(--ink)" }}>
            <FlaskConical className="h-5 w-5" />
            <span>Live Lab — Real Document X-Ray &amp; Search Playground</span>
          </h1>
          <p className="text-xs mt-0.5" style={{ color: "var(--ink-3)" }}>
            Drop real PDFs or Markdown files locally &mdash; processed in memory &amp; temp storage on your machine only.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <span
            className="inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 text-xs font-mono"
            style={{
              background: health ? "var(--good-bg)" : "var(--warn-bg)",
              color: health ? "var(--good)" : "var(--warn)",
            }}
          >
            <span
              className="h-2 w-2 rounded-full"
              style={{ background: health ? "var(--good)" : "var(--warn)" }}
            />
            {health
              ? `Local Python Engine Connected (127.0.0.1:8000) · 100% Offline`
              : `Local Python Engine Offline (127.0.0.1:8000)`}
          </span>
          <button
            type="button"
            onClick={() => void pingHealth()}
            disabled={checkingHealth}
            className="cb-icon-btn rounded-full p-2 cursor-pointer"
            title="Retry connection"
            style={{ background: "var(--inset)", border: "1px solid var(--hairline)" }}
          >
            <RefreshCw className={`h-3.5 w-3.5 ${checkingHealth ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      {/* Engine Offline Helper Banner */}
      {!health && (
        <div
          className="cb-pane p-4 flex flex-wrap items-center justify-between gap-3 text-xs"
          style={{ borderLeft: "3px solid var(--warn)" }}
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" style={{ color: "var(--warn)" }} />
            <div>
              <div className="font-semibold" style={{ color: "var(--ink)" }}>
                Start the local Python backend to analyze dropped documents
              </div>
              <p className="mt-1 font-mono" style={{ color: "var(--ink-2)" }}>
                .\.venv\Scripts\chunkxray.exe serve &nbsp;&nbsp;(or one-click: powershell -ExecutionPolicy Bypass -File .\scripts\run_web.ps1)
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => void pingHealth()}
            className="cb-btn-ink rounded-full px-3.5 py-1.5 font-semibold cursor-pointer"
            style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
          >
            Retry Connection
          </button>
        </div>
      )}

      {/* Step 1: Drag & Drop + Settings Card */}
      <Land index={0} className="cb-pane p-5 flex flex-col gap-4">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragDocs(true);
          }}
          onDragLeave={() => setDragDocs(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragDocs(false);
            if (e.dataTransfer.files) addDroppedFiles(e.dataTransfer.files);
          }}
          className="cb-dropzone cb-hover-card cb-spotlight cb-tap-box rounded-3xl p-6 sm:p-8 text-center flex flex-col items-center gap-3 transition-colors"
          style={{
            background: dragDocs ? "var(--inset)" : "transparent",
            border: `2px dashed ${dragDocs ? "var(--ink)" : "var(--hairline)"}`,
          }}
        >
          <Upload className="cb-dropzone-icon h-7 w-7 opacity-75" />
          <div className="text-sm font-semibold" style={{ color: "var(--ink)" }}>
            Drag &amp; drop real <code>.pdf</code>, <code>.md</code>, or <code>.txt</code> documents here
          </div>
          <p className="text-xs" style={{ color: "var(--ink-3)" }}>
            Up to 10 files &middot; Max 25 MB per file &middot; Processed strictly locally and auto-wiped right after ingestion
          </p>
          <button
            type="button"
            onClick={() => docsInputRef.current?.click()}
            className="cb-btn-ink cb-btn-up rounded-full px-4 py-1.5 text-xs font-semibold cursor-pointer inline-flex items-center gap-1.5"
            style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
          >
            <span className="cb-up-glyph">
              <Upload className="h-3.5 w-3.5" />
            </span>
            <span>Browse Files from Computer</span>
          </button>
        </div>

        {/* File Chips */}
        {files.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {files.map((f) => (
              <span
                key={`${f.name}-${f.size}`}
                className="inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs"
                style={{ background: "var(--inset)", border: "1px solid var(--hairline)" }}
              >
                <FileText className="h-3.5 w-3.5 opacity-70" />
                <span className="font-medium">{f.name}</span>
                <span className="font-mono text-[11px]" style={{ color: "var(--ink-3)" }}>
                  {formatBytes(f.size)}
                </span>
                <button
                  type="button"
                  aria-label={`Remove ${f.name}`}
                  onClick={() => setFiles((prev) => prev.filter((item) => item !== f))}
                  className="cb-btn-ghost rounded-full p-0.5 opacity-70 hover:opacity-100 cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </span>
            ))}
          </div>
        )}

        {/* Controls Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 pt-2" style={{ borderTop: "1px solid var(--hairline)" }}>
          <div className="flex flex-col gap-1.5 text-xs">
            <div className="flex justify-between">
              <span style={{ color: "var(--ink-3)" }}>Chunk Size</span>
              <span className="font-mono font-semibold">{chunkSize} chars</span>
            </div>
            <input
              type="range"
              min={200}
              max={1200}
              step={20}
              value={chunkSize}
              onChange={(e) => setChunkSize(Number(e.target.value))}
              className="accent-current cursor-pointer"
            />
          </div>

          <div className="flex flex-col gap-1.5 text-xs">
            <div className="flex justify-between">
              <span style={{ color: "var(--ink-3)" }}>Chunk Overlap</span>
              <span className="font-mono font-semibold">{chunkOverlap} chars</span>
            </div>
            <input
              type="range"
              min={0}
              max={200}
              step={10}
              value={chunkOverlap}
              onChange={(e) => setChunkOverlap(Number(e.target.value))}
              className="accent-current cursor-pointer"
            />
          </div>

          <div className="flex flex-col gap-1.5 text-xs">
            <span style={{ color: "var(--ink-3)" }}>Chunking Strategies</span>
            <div className="flex flex-wrap gap-1.5">
              {ALL_STRATEGIES.map((s) => {
                const on = selectedStrategies.includes(s);
                return (
                  <button
                    key={s}
                    type="button"
                    onClick={() => setSelectedStrategies((p) => toggleItem(p, s, true))}
                    className="cb-interactive-chip rounded-full px-2.5 py-0.5 text-[11px] font-medium cursor-pointer"
                    style={{
                      background: on ? "var(--pill-bg)" : "var(--inset)",
                      color: on ? "var(--pill-fg)" : "var(--ink-3)",
                    }}
                  >
                    {s}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex flex-col gap-1.5 text-xs">
            <span style={{ color: "var(--ink-3)" }}>Retrievers &amp; Mode</span>
            <div className="flex flex-wrap gap-1.5">
              {ALL_RETRIEVERS.map((r) => {
                const on = selectedRetrievers.includes(r.id);
                return (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => setSelectedRetrievers((p) => toggleItem(p, r.id, true))}
                    className="cb-interactive-chip rounded-full px-2.5 py-0.5 text-[11px] font-medium cursor-pointer"
                    style={{
                      background: on ? "var(--pill-bg)" : "var(--inset)",
                      color: on ? "var(--pill-fg)" : "var(--ink-3)",
                    }}
                  >
                    {r.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Step 2: Optional Eval Accordion */}
        <div className="pt-2" style={{ borderTop: "1px solid var(--hairline)" }}>
          <button
            type="button"
            onClick={() => setShowOptionalEval(!showOptionalEval)}
            className="cb-btn-ghost rounded-full px-2 py-1 inline-flex items-center gap-1.5 text-xs font-medium cursor-pointer"
            style={{ color: "var(--ink-2)" }}
          >
            {showOptionalEval ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            <span>Optional: Add Quick Test Questions or Eval YAML (leave empty for instant audit + live search)</span>
          </button>

          {showOptionalEval && (
            <div className="mt-3 flex flex-col gap-3 rounded-2xl p-3.5" style={{ background: "var(--inset)" }}>
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => evalInputRef.current?.click()}
                    className="cb-btn rounded-full px-3 py-1 font-medium cursor-pointer"
                  >
                    {evalFile ? `Eval: ${evalFile.name}` : "Attach eval.yaml / eval.json"}
                  </button>
                  {evalFile && (
                    <button
                      type="button"
                      onClick={() => setEvalFile(null)}
                      className="cb-action-link text-xs underline cursor-pointer"
                      style={{ color: "var(--ink-3)" }}
                    >
                      Clear
                    </button>
                  )}
                </div>
                <button
                  type="button"
                  onClick={addDraftQuestion}
                  className="cb-btn-ink inline-flex items-center gap-1 rounded-full px-3 py-1 font-semibold cursor-pointer"
                  style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
                >
                  <Plus className="h-3.5 w-3.5" />
                  <span>Add Inline Question</span>
                </button>
              </div>

              {inlineDrafts.map((draft, idx) => (
                <div key={draft.id} className="grid grid-cols-1 md:grid-cols-[1.2fr_180px_1.2fr_auto] gap-2 items-center">
                  <input
                    type="text"
                    placeholder={`Question #${idx + 1}`}
                    value={draft.question}
                    onChange={(e) =>
                      setInlineDrafts((prev) =>
                        prev.map((d) => (d.id === draft.id ? { ...d, question: e.target.value } : d)),
                      )
                    }
                    className="rounded-xl px-2.5 py-1.5 text-xs outline-none"
                    style={{ background: "var(--pane-solid)", border: "1px solid var(--hairline)" }}
                  />
                  <select
                    value={draft.doc_id}
                    onChange={(e) =>
                      setInlineDrafts((prev) =>
                        prev.map((d) => (d.id === draft.id ? { ...d, doc_id: e.target.value } : d)),
                      )
                    }
                    className="rounded-xl px-2.5 py-1.5 text-xs outline-none"
                    style={{ background: "var(--pane-solid)", border: "1px solid var(--hairline)" }}
                  >
                    {(files.length ? files.map((f) => f.name) : activeBundle.documents.map((d) => d.doc_id)).map(
                      (name) => (
                        <option key={name} value={name}>
                          {name}
                        </option>
                      ),
                    )}
                  </select>
                  <input
                    type="text"
                    placeholder="Exact answer phrase in document..."
                    value={draft.expected_text}
                    onChange={(e) =>
                      setInlineDrafts((prev) =>
                        prev.map((d) => (d.id === draft.id ? { ...d, expected_text: e.target.value } : d)),
                      )
                    }
                    className="rounded-xl px-2.5 py-1.5 text-xs outline-none"
                    style={{ background: "var(--pane-solid)", border: "1px solid var(--hairline)" }}
                  />
                  <button
                    type="button"
                    aria-label="Delete question"
                    onClick={() => setInlineDrafts((prev) => prev.filter((d) => d.id !== draft.id))}
                    className="cb-btn-ghost rounded-full p-1.5 opacity-70 hover:opacity-100 cursor-pointer"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Action Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
          <div className="flex items-center gap-4">
            <Switch
              checked={mockModels}
              onChange={setMockModels}
              label="Fast Mock Mode (skip ONNX embeddings)"
            />
          </div>

          <motion.button
            whileHover={analyzing || files.length === 0 ? undefined : { y: -2 }}
            whileTap={analyzing || files.length === 0 ? undefined : { scale: 0.97 }}
            transition={{ duration: 0.16, ease: [0.16, 1, 0.3, 1] }}
            type="button"
            disabled={analyzing || files.length === 0}
            onClick={() => void handleAnalyze()}
            className="cb-btn-ink rounded-full px-5 py-2 text-xs sm:text-sm font-semibold inline-flex items-center gap-2 cursor-pointer"
            style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
          >
            {analyzing ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Ingesting, Auditing &amp; Indexing Locally...</span>
              </>
            ) : (
              <>
                <FlaskConical className="h-4 w-4" />
                <span>Analyze Dropped Documents</span>
              </>
            )}
          </motion.button>
        </div>

        {analyzeError && (
          <div className="rounded-2xl px-3.5 py-2 text-xs" style={{ background: "var(--bad-bg)", color: "var(--bad)" }}>
            {analyzeError}
          </div>
        )}
      </Land>

      {/* Live Audit Summary Strip for Active Bundle */}
      <div className="cb-pane p-4 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold" style={{ color: "var(--ink)" }}>
              Structural Damage Summary &mdash; {activeBundle.report.dataset_name}
            </h2>
            <p className="text-xs" style={{ color: "var(--ink-3)" }}>
              {activeSessionId
                ? "Live session active — inspect chunk maps or ask any question below"
                : "Viewing static bundle — drop files above and click Analyze to unlock live querying"}
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() =>
                onJumpToXRay(
                  auditList[0]?.strategy ?? "structure",
                  activeBundle.documents[0]?.doc_id ?? "",
                  0,
                  0,
                )
              }
              className="cb-btn-ink cb-btn-arrow rounded-full px-3.5 py-1.5 text-xs font-semibold cursor-pointer inline-flex items-center gap-1"
              style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
            >
              <span>Open in Document X-Ray Map</span>
              <span className="cb-arrow-glyph">
                <ArrowRight className="h-3.5 w-3.5" />
              </span>
            </button>
            {activeBundle.report.query_count > 0 && (
              <button
                type="button"
                onClick={onOpenOverview}
                className="cb-btn cb-btn-arrow rounded-full px-3.5 py-1.5 text-xs font-medium cursor-pointer inline-flex items-center gap-1"
              >
                <span>View Overview Leaderboard</span>
                <span className="cb-arrow-glyph">
                  <ArrowRight className="h-3.5 w-3.5" />
                </span>
              </button>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {auditList.map((a) => (
            <div
              key={a.strategy}
              className="cb-stat-card cb-hover-card cb-spotlight cb-tilt-card rounded-2xl p-3 flex flex-col gap-1 text-xs"
              style={{ background: "var(--inset)", border: "1px solid var(--hairline)" }}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold">{a.strategy}</span>
                <span
                  className="font-mono font-bold"
                  style={{ color: a.damage_score === 0 ? "var(--good)" : "var(--bad)" }}
                >
                  Damage {a.damage_score.toFixed(1)}
                </span>
              </div>
              <div className="font-mono text-[11px]" style={{ color: "var(--ink-3)" }}>
                {a.total_chunks} chunks &middot; {a.broken_tables} tbl &middot; {a.split_code_blocks} code &middot;{" "}
                {a.mid_sentence_cuts} cuts
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Interactive Side-by-Side Live Search Playground */}
      <div className="cb-pane p-5 flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold" style={{ color: "var(--ink)" }}>
              Side-by-Side Live Search Playground
            </h2>
            <p className="text-xs" style={{ color: "var(--ink-3)" }}>
              Compare two chunking + retrieval pipelines instantaneously on your uploaded files without any eval.yaml
            </p>
          </div>
          <label className="inline-flex items-center gap-2 text-xs font-mono" style={{ color: "var(--ink-3)" }}>
            <span>Top-K</span>
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="rounded-xl px-2 py-1 text-xs outline-none"
              style={{ background: "var(--inset)", border: "1px solid var(--hairline)", color: "var(--ink)" }}
            >
              {[1, 3, 5, 10].map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </label>
        </div>

        <form onSubmit={(e) => void handleLiveSearch(e)} className="flex flex-wrap gap-2">
          <div className="relative flex-1 min-w-[260px]">
            <Search className="h-4 w-4 absolute left-3.5 top-1/2 -translate-y-1/2 opacity-50" />
            <input
              type="search"
              value={pgQuery}
              onChange={(e) => setPgQuery(e.target.value)}
              placeholder="Ask any real question about your uploaded document..."
              className="w-full rounded-full pl-10 pr-4 py-2 text-xs sm:text-sm outline-none"
              style={{ background: "var(--inset)", border: "1px solid var(--hairline)", color: "var(--ink)" }}
            />
          </div>
          <button
            type="submit"
            disabled={searching || !activeSessionId}
            className="cb-btn-ink rounded-full px-5 py-2 text-xs sm:text-sm font-semibold cursor-pointer inline-flex items-center gap-2"
            style={{ background: "var(--pill-bg)", color: "var(--pill-fg)" }}
          >
            {searching ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
            <span>Search Side-by-Side</span>
          </button>
        </form>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
          {renderSearchColumn(
            "Baseline Pane",
            leftStrategy,
            setLeftStrategy,
            leftRetriever,
            setLeftRetriever,
            compareResult?.left ?? null,
            false,
          )}
          {renderSearchColumn(
            "Comparison Pane",
            rightStrategy,
            setRightStrategy,
            rightRetriever,
            setRightRetriever,
            compareResult?.right ?? null,
            true,
          )}
        </div>
      </div>
    </div>
  );
}
