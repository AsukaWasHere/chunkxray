export type DocFormat = "markdown" | "text" | "pdf";

export type DamageKind =
  | "broken_table"
  | "split_code_block"
  | "orphaned_heading"
  | "mid_sentence_cut"
  | "tiny_chunk"
  | "oversized_chunk";

export type DamageSeverity = "high" | "medium" | "low";

export type QueryStatus = "pass" | "degraded" | "fail";

export interface PageSpan {
  page_number: number;
  start_char: number;
  end_char: number;
}

export interface StructuralBlock {
  kind: string;
  start_char: number;
  end_char: number;
  level: number | null;
  page_number: number | null;
}

export interface XRayDocument {
  doc_id: string;
  format: DocFormat | string;
  text: string;
  total_chars: number;
  truncated: boolean;
  pages: PageSpan[];
  blocks: StructuralBlock[];
}

export interface XRayChunk {
  chunk_id: string;
  doc_id: string;
  strategy: string;
  chunk_index: number;
  start_char: number;
  end_char: number;
  context_prefix: string;
  heading_path: string[];
  page_numbers: number[];
  char_count: number;
  est_tokens: number;
  split_table_with_header: boolean;
  preview: string;
}

export interface DamageEvent {
  doc_id: string;
  strategy: string;
  kind: DamageKind | string;
  severity: DamageSeverity | string;
  cut_char: number;
  block_start: number | null;
  block_end: number | null;
  chunk_ids: string[];
  explanation: string;
}

export interface StrategyAuditReport {
  strategy: string;
  chunk_size: number;
  chunk_overlap: number;
  total_docs: number;
  total_chunks: number;
  avg_chars: number;
  min_chars: number;
  max_chars: number;
  median_chars: number;
  avg_est_tokens: number;
  broken_tables: number;
  total_tables: number;
  split_code_blocks: number;
  total_code_blocks: number;
  orphaned_headings: number;
  total_headings: number;
  mid_sentence_cuts: number;
  tiny_chunks: number;
  oversized_chunks: number;
  damage_score: number;
  events: DamageEvent[];
}

export interface RetrievedHit {
  chunk_id: string;
  doc_id: string;
  rank: number;
  score: number;
  retriever: string;
  start_char: number;
  end_char: number;
  component_ranks: Record<string, number>;
  component_scores: Record<string, number>;
}

export interface QueryEvalResult {
  query_id: string;
  question: string;
  category: string;
  first_relevant_rank: number | null;
  recall_at: Record<string, number>;
  reciprocal_rank: number;
  ndcg_at: Record<string, number>;
  best_span_coverage_at_5: number;
  answer_fragmented_by_chunker: boolean;
  best_possible_chunk_coverage: number;
  hits: RetrievedHit[];
}

export interface AggregateEvalMetrics {
  query_count: number;
  mean_recall_at: Record<string, number>;
  mrr: number;
  mean_ndcg_at: Record<string, number>;
  mean_span_coverage_at_5: number;
  answer_fragmentation_rate: number;
  by_category: Record<string, Record<string, number>>;
}

export interface QueryDiagnosis {
  query_id: string;
  question: string;
  category: string;
  status: QueryStatus;
  primary_cause: string;
  secondary_causes: string[];
  observed_rank: number | null;
  bm25_rank: number | null;
  dense_rank: number | null;
  best_chunk_coverage: number;
  overlapping_damage: DamageEvent[];
  evidence_summary: string;
  recommendation: string;
}

export interface DiagnosisReport {
  strategy: string;
  retriever: string;
  top_k: number;
  passed_count: number;
  degraded_count: number;
  failed_count: number;
  cause_counts: Record<string, number>;
  diagnoses: QueryDiagnosis[];
}

export interface CellTiming {
  chunk_ms: number;
  audit_ms: number;
  index_ms: number;
  search_ms: number;
  mean_query_ms: number;
}

export interface MatrixCellResult {
  strategy: string;
  retriever: string;
  audit: StrategyAuditReport;
  metrics: AggregateEvalMetrics;
  query_results: QueryEvalResult[];
  diagnosis: DiagnosisReport;
  timing: CellTiming;
}

export interface GateCheckResult {
  passed: boolean;
  failures: string[];
}

export interface ExperimentConfig {
  strategies: string[];
  retrievers: string[];
  chunk_size: number;
  chunk_overlap: number;
  top_k: number;
  probe_k?: number;
  min_coverage: number;
  min_healthy_chars?: number;
  embedding_model: string;
  reranker_model: string;
  use_mock_models: boolean;
  cache_dir?: string | null;
}

export interface ExperimentReport {
  schema_version: string;
  generated_at_utc: string;
  dataset_name: string;
  doc_count: number;
  query_count: number;
  resolution_warnings: string[];
  config: ExperimentConfig;
  cache_hits: number;
  cache_misses: number;
  cells: MatrixCellResult[];
  best_cell_label: string;
  gate: GateCheckResult | null;
  methodology_notes: string[];
}

export interface ResolvedEvidence {
  doc_id: string;
  start_char: number;
  end_char: number;
  relevance: number;
  text_preview: string;
}

export interface ResolvedEvalQuery {
  query_id: string;
  question: string;
  category: string;
  evidence: ResolvedEvidence[];
}

export interface XRayBundlePayload {
  schema_version: string;
  app_version?: string;
  app_tagline?: string;
  report: ExperimentReport;
  documents: XRayDocument[];
  chunks_by_strategy: Record<string, Record<string, XRayChunk[]>>;
  damage_by_strategy: Record<string, Record<string, DamageEvent[]>>;
  resolved_queries: ResolvedEvalQuery[];
}

export interface EngineHealthResponse {
  status: string;
  version: string;
  default_embedding_model: string;
  active_sessions: number;
}

export interface IngestWarning {
  path: string;
  reason: string;
}

export interface AnalyzeResponse {
  session_id: string;
  bundle: XRayBundlePayload;
  ingest_warnings: IngestWarning[];
}

export interface PlaygroundHit {
  rank: number;
  score: number;
  chunk_id: string;
  doc_id: string;
  start_char: number;
  end_char: number;
  page_numbers: number[];
  heading_path: string[];
  context_prefix: string;
  text: string;
  component_ranks: Record<string, number>;
  component_scores: Record<string, number>;
  overlapping_damage: DamageEvent[];
}

export interface PlaygroundSearchResponse {
  query: string;
  strategy: string;
  retriever: string;
  latency_ms: number;
  hits: PlaygroundHit[];
}

export interface PlaygroundCompareResponse {
  query: string;
  left: PlaygroundSearchResponse;
  right: PlaygroundSearchResponse;
}

export interface InlineEvalDraft {
  id: string;
  question: string;
  doc_id: string;
  expected_text: string;
  category: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Validate an uploaded JSON bundle produced by `chunkxray compare --web-json-out`. */
export function parseXRayBundle(raw: unknown): XRayBundlePayload {
  if (!isRecord(raw)) {
    throw new Error("Uploaded file must be a JSON object.");
  }

  // Support nested { report, context: { documents, chunks_by_strategy, ... } } or flat web bundle
  const maybeContext = isRecord(raw.context) ? raw.context : null;
  const documents = Array.isArray(raw.documents)
    ? raw.documents
    : maybeContext && Array.isArray(maybeContext.documents)
      ? maybeContext.documents
      : null;

  const chunksByStrat = isRecord(raw.chunks_by_strategy)
    ? raw.chunks_by_strategy
    : maybeContext && isRecord(maybeContext.chunks_by_strategy)
      ? maybeContext.chunks_by_strategy
      : null;

  const damageByStrat = isRecord(raw.damage_by_strategy)
    ? raw.damage_by_strategy
    : maybeContext && isRecord(maybeContext.damage_by_strategy)
      ? maybeContext.damage_by_strategy
      : null;

  const resolvedQueries = Array.isArray(raw.resolved_queries)
    ? raw.resolved_queries
    : maybeContext && Array.isArray(maybeContext.resolved_queries)
      ? maybeContext.resolved_queries
      : [];

  if (!isRecord(raw.report)) {
    throw new Error("Missing 'report' object in JSON bundle. Generate one with `chunkxray compare --web-json-out`.");
  }
  if (!Array.isArray(raw.report.cells) || raw.report.cells.length === 0) {
    throw new Error("Bundle 'report.cells' is empty or invalid.");
  }
  if (!documents || !chunksByStrat || !damageByStrat) {
    throw new Error("Bundle is missing 'documents', 'chunks_by_strategy', or 'damage_by_strategy'.");
  }

  return {
    schema_version: typeof raw.schema_version === "string" ? raw.schema_version : "1.0",
    app_version: typeof raw.app_version === "string" ? raw.app_version : "0.1.0",
    app_tagline: typeof raw.app_tagline === "string" ? raw.app_tagline : "Slice. Measure. Diagnose.",
    report: raw.report as unknown as ExperimentReport,
    documents: documents as XRayDocument[],
    chunks_by_strategy: chunksByStrat as Record<string, Record<string, XRayChunk[]>>,
    damage_by_strategy: damageByStrat as Record<string, Record<string, DamageEvent[]>>,
    resolved_queries: resolvedQueries as ResolvedEvalQuery[],
  };
}
