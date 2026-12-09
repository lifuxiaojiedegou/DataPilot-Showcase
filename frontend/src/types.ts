export interface LlmPublicInfo {
  enabled: boolean;
  mode: 'offline_demo' | 'live_llm';
  provider: string;
  model: string | null;
  codegen_model: string | null;
  narrate: boolean;
  base_url_host: string | null;
  has_api_key: boolean;
}

export interface HealthStatus {
  status: string;
  ready: boolean;
  image_id: string;
  slot_busy: boolean;
  active_run_id: string | null;
  rag_available: boolean;
  rag_enabled_default: boolean;
  mcp_endpoint: string;
  mcp_tools: string[];
  llm?: LlmPublicInfo;
}

export interface SessionInfo {
  session_id: string;
  thread_id: string;
  title: string | null;
  created_at_utc: string;
  updated_at_utc: string;
}

export interface ProfileColumn {
  id: string;
  label: string;
  kind: string;
  null_count: number;
  non_null_count?: number;
  parse_error_count?: number;
}

export interface ProfileOut {
  dataset_id: string;
  row_count: number;
  columns: ProfileColumn[];
  warnings?: string[];
  encoding?: string | null;
  delimiter?: string | null;
  sheet?: string | null;
}

export interface DatasetView {
  dataset_id: string;
  version: number;
  sha256: string;
  original_name: string;
  byte_size: number;
  media_type: string;
  parser_profile_id: string;
  sheet: string | null;
  header_row?: number;
  text_columns?: string[];
  published_at_column?: string | null;
  created_at_utc: string;
  cached_profile: ProfileOut | null;
}

export interface DatasetPreviewRow {
  row_number: number;
  cells: string[];
}

export interface DatasetPreviewResponse {
  dataset_id: string;
  version: number;
  parser_profile_id: string;
  resolved_sheet: string | null;
  sheets: string[];
  resolved_encoding: string | null;
  resolved_delimiter: string | null;
  rows: DatasetPreviewRow[];
  total_preview_rows: number;
  truncated_cols: boolean;
}

export interface PlotDataArtifact {
  type: string;
  x: string;
  y: string;
  series_column?: string | null;
  unit?: string | null;
  points: Record<string, unknown>[];
}

export interface ScenarioView {
  id: string;
  title: string;
  category: string;
  description: string;
  dataset_files: string[];
  question: string;
  route_hint: 'dsl' | 'python' | 'decision';
  requires_python_approval: boolean;
  is_clarification_demo: boolean;
}

export interface FilterRule {
  column_id: string;
  operator: string;
  value: unknown;
}

export interface BasisCard {
  filters: FilterRule[];
  deduplication: {
    keys: string[];
    order_by: { column_id: string; direction: string }[];
    keep: string;
  } | null;
  alignment: {
    mode: string;
    left_time: string;
    right_time: string;
    left_keys: string[];
    right_keys: string[];
    keep_unmatched: boolean;
    tolerance_calendar_days: number | null;
    period_end_override_id: string | null;
  } | null;
  denominator: string | null;
  annualization_k: number | null;
  warning_codes: string[];
  step_id?: string | null;
  per_item_filters?: { output: string; filters: FilterRule[] }[] | null;
  rag_sources?: string[] | null;
}

export interface EvidenceRef {
  run_id: string;
  artifact_id: string;
  artifact_sha256: string;
  entry_id: string;
  column_id?: string | null;
}

export interface AnswerBlock {
  claim_id: string;
  text: string;
  evidence: EvidenceRef[];
}

export interface PublishedRef {
  result_id: string;
  result_sha256: string;
  metric_ids: string[];
  table_ids: string[];
  chart_ids: string[];
  replay_id: string;
  warning_codes: string[];
  verification_level: 'verified_dsl' | 'sandbox_audited';
  basis_card: BasisCard;
}

export interface CompletedAnswer {
  status: 'completed' | 'degraded';
  blocks: AnswerBlock[];
  published: PublishedRef;
}

export interface BoundaryAnswer {
  outcome: {
    status: 'refused' | 'empty' | 'undefined' | 'clarification' | 'unavailable';
    reason_code: string;
  };
  details: {
    missing_fields?: string[] | null;
    clarification_fields?: string[] | null;
    matched_rows?: number | null;
    observed_fields?: { field: string; value: unknown; unit: string | null }[] | null;
  };
  published: PublishedRef | null;
}

export interface ClarificationOption {
  id: string;
  label: string;
  impact: string;
}

export interface PendingInterruptView {
  interrupt_id: string;
  thread_id: string;
  source_run_id: string;
  clarification_fields: string[];
  prompt_text: string;
  options: ClarificationOption[];
  question: string;
  authorize_python_requested?: boolean;
}

export interface SessionSummary {
  session_id: string;
  thread_id: string;
  active_datasets: {
    dataset_id: string;
    version: number;
    sha256: string;
    sheet: string | null;
    parser_profile_id: string;
  }[];
  last_basis_card: BasisCard | null;
  last_basis_run_id: string | null;
  published_artifacts: {
    run_id: string;
    result_id: string;
    result_sha256: string;
    output_kind: string;
    verification_level: 'verified_dsl' | 'sandbox_audited';
    metric_ids: string[];
    table_ids: string[];
    chart_ids: string[];
    key_columns: string[];
    field_names: string[];
    row_count: number;
    basis_card: BasisCard;
  }[];
  confirmed_clarifications: Record<string, string>;
}

export interface InvestigationStepResult {
  step_index: number;
  title: string;
  rationale: string;
  status: 'completed' | 'empty' | 'failed';
  route?: 'dsl' | 'python';
  verification_level?: 'verified_dsl' | 'sandbox_audited';
  basis_text: string;
  plan_sha256?: string | null;
  output_kind?: 'scalar' | 'table' | 'chart' | 'empty' | null;
  metrics: { name?: string; value?: unknown; unit?: string | null; row_count?: number | null }[];
  table_columns: string[];
  table_rows: Record<string, unknown>[];
  table_units: Record<string, string>;
  row_count: number;
  elapsed_ms: number;
  error_code?: string | null;
}

export interface InvestigationFinding {
  claim: string;
  evidence_steps: number[];
}

export interface InvestigationReport {
  goal: string;
  headline: string;
  summary: string;
  grounded: boolean;
  verification_level?: 'verified_dsl' | 'sandbox_audited';
  findings: InvestigationFinding[];
  recommendations?: string[];
  caveats: string[];
  steps: InvestigationStepResult[];
  next_questions: string[];
  total_elapsed_ms: number;
  model?: string | null;
  rag_sources?: string[];
}

export interface MetricDefinitionInput {
  name: string;
  aliases: string[];
  formula: string;
  filters_hint?: string | null;
  recommended_route?: 'auto' | 'dsl' | 'python';
  unit?: string | null;
  notes?: string | null;
}

export interface MetricDefinition extends MetricDefinitionInput {
  metric_id: string;
  scope?: 'builtin' | 'session';
  updated_at_utc?: string | null;
}

export interface SemanticPresetPack {
  pack_id: string;
  title: string;
  description: string;
  metrics: MetricDefinition[];
}

export interface WorkspacePreferencesInput {
  default_unit_scale: 'raw' | 'wan';
  preferred_date_grain: 'auto' | 'day' | 'week' | 'month' | 'quarter';
  default_exclude_refunded: boolean;
  custom_notes: string[];
}

export interface WorkspacePreferences extends WorkspacePreferencesInput {
  updated_at_utc?: string | null;
}

export interface RunSummaryView {
  run_id: string;
  session_id: string;
  thread_id: string | null;
  parent_run_id: string | null;
  question: string | null;
  status: string;
  outcome_kind: string | null;
  route: string | null;
  verification_level: 'verified_dsl' | 'sandbox_audited' | null;
  error_code: string | null;
  error_hint: string | null;
  failure_stage?: string | null;
  guidance?: string;
  investigation?: InvestigationReport | null;
  created_at_utc: string;
  updated_at_utc: string;
  finished_at_utc: string | null;
}

export interface SessionStateResponse {
  session: SessionInfo;
  summary: SessionSummary;
  datasets: DatasetView[];
  pending_interrupt: PendingInterruptView | null;
  runs: RunSummaryView[];
  metrics?: MetricDefinition[];
}

export interface ArtifactMeta {
  name: string;
  sha256: string;
  size_bytes: number;
}

export interface MetricFact {
  metric_id: string;
  function_version?: string;
  canonical_value: string | null;
  value?: unknown;
  unit: string | null;
  currency?: string | null;
  status?: 'ok' | 'unavailable';
  reason_code?: string | null;
  source_step_id?: string;
}

export interface ResultManifest {
  schema_version: string;
  run_id: string;
  dataset_hashes: string[];
  plan_sha256: string;
  engine_digest: string;
  metrics: MetricFact[];
  tables: { id: string; sha256: string; bytes: number; media_type: string; source_step_id: string }[];
  charts: { id: string; sha256: string; bytes: number; media_type: string; source_step_id: string }[];
  warnings: string[];
  verification_level: 'verified_dsl' | 'sandbox_audited';
  basis_card: BasisCard;
  boundary: { status: string; reason_code: string } | null;
}

export interface RowEvidenceResult {
  answer: CompletedAnswer;
  row_key: string | unknown[];
  values: Record<string, unknown>;
  basis_card: BasisCard;
  verification_level: 'verified_dsl' | 'sandbox_audited';
  replay_summary: {
    route: 'dsl' | 'python';
    source_step_id: string;
    steps: { step_id: string; operation: string }[];
    filters: FilterRule[];
    per_item_filters: { output: string; filters: FilterRule[] }[];
  };
  evidence: EvidenceRef[];
  container_triggered: false;
  model_call_count: 0;
}

export interface NarrationView {
  text: string;
  model: string;
  grounded: boolean;
  created_at_utc: string;
}

export interface RunDetailResponse extends RunSummaryView {
  answer: CompletedAnswer | BoundaryAnswer | null;
  investigation?: InvestigationReport | null;
  row_evidence: RowEvidenceResult | null;
  pending_interrupt: PendingInterruptView | null;
  manifest: ResultManifest | null;
  basis_card: BasisCard | null;
  column_labels?: Record<string, string>;
  failure_suggestions?: string[];
  narration?: NarrationView | null;
  replay_summary: Record<string, unknown> | null;
  artifacts: ArtifactMeta[];
  stale_inputs: boolean;
}

export interface PaginatedTableResponse {
  run_id: string;
  artifact_id: string;
  artifact_sha256: string;
  columns: string[];
  key_columns: string[];
  units: Record<string, string | null>;
  total_rows: number;
  published_rows?: number;
  truncated: boolean;
  page: number;
  page_size: number;
  rows: Record<string, unknown>[];
  row_key_tokens?: string[];
}

export interface RunEventRecord {
  run_id: string;
  event_seq: number;
  event_type: string;
  state: string | null;
  status: string;
  payload: Record<string, unknown>;
  created_at_utc: string;
}

export interface RunTraceMetricsSummary {
  run_id: string;
  status: string | null;
  route: string | null;
  outcome_kind: string | null;
  verification_level: string | null;
  duration_ms: number | null;
  model_ms: number | null;
  model_call_count: number;
  billed_calls: number;
  input_tokens: number;
  output_tokens: number;
  cached_input_tokens: number;
  cache_hit_rate: number | null;
  cost_usd: number;
  transport_retries: number;
  self_heal_calls: number;
  usage_sources: string[];
  stages: {
    stage: string;
    calls: number;
    input_tokens: number;
    output_tokens: number;
    cached_input_tokens: number;
    cache_hit_rate: number | null;
    cost_usd: number;
  }[];
  error_code: string | null;
  audit_failure_category: string | null;
}

export interface RunTraceResponse {
  run_id: string;
  events: RunEventRecord[];
  trace_records: Record<string, unknown>[];
  metrics_summary?: RunTraceMetricsSummary;
}

export interface LatencyBucket {
  count: number;
  p50: number | null;
  p95: number | null;
  max: number | null;
  avg: number | null;
}

export interface ObservabilitySummary {
  scope: {
    mode: 'session' | 'workspace';
    session_id: string | null;
    days: number;
    generated_at_utc: string;
  };
  runs: {
    total: number;
    succeeded: number;
    failed: number;
    running: number;
    cancelled: number;
    interrupted: number;
    success_rate: number | null;
    by_route: Record<string, number>;
    by_verification_level: Record<string, number>;
    failures_by_code: Record<string, number>;
    failures_by_category: Record<string, number>;
  };
  tokens_and_cost: {
    total_model_calls: number;
    billed_calls: number;
    avg_calls_per_run: number;
    total_input_tokens: number;
    total_output_tokens: number;
    total_cached_input_tokens: number;
    prompt_cache_hit_rate: number | null;
    total_cost_usd: number;
    avg_cost_per_run_usd: number;
    transport_retries: number;
    self_heal_calls: number;
    by_stage: Record<
      string,
      {
        calls: number;
        input_tokens: number;
        output_tokens: number;
        cached_input_tokens: number;
        cache_hit_rate: number | null;
        cost_usd: number;
      }
    >;
    by_model: {
      provider: string;
      model_alias: string;
      calls: number;
      input_tokens: number;
      output_tokens: number;
      cached_input_tokens: number;
      cache_hit_rate: number | null;
      cost_usd: number;
    }[];
  };
  latency_ms: {
    overall: LatencyBucket;
    single_turn: LatencyBucket;
    investigation: LatencyBucket;
  };
  recent_runs: {
    run_id: string;
    session_id: string | null;
    question: string;
    status: string;
    route: string;
    outcome_kind: string | null;
    verification_level: string | null;
    duration_ms: number | null;
    model_calls: number;
    input_tokens: number;
    output_tokens: number;
    cached_input_tokens: number;
    cache_hit_rate: number | null;
    cost_usd: number;
    error_code: string | null;
    created_at_utc: string | null;
  }[];
}

export interface ApiErrorPayload {
  code: string;
  message: string;
}
