import type {
  ApiErrorPayload,
  DatasetPreviewResponse,
  DatasetView,
  HealthStatus,
  MetricDefinition,
  MetricDefinitionInput,
  ObservabilitySummary,
  PaginatedTableResponse,
  PlotDataArtifact,
  ProfileOut,
  RowEvidenceResult,
  RunDetailResponse,
  RunEventRecord,
  RunTraceResponse,
  ScenarioView,
  SemanticPresetPack,
  SessionInfo,
  SessionStateResponse,
  WorkspacePreferences,
  WorkspacePreferencesInput,
} from './types';

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function requestJson<T>(
  path: string,
  options: {
    method?: string;
    sessionId?: string;
    body?: unknown;
    formData?: FormData;
  } = {},
): Promise<T> {
  const headers: Record<string, string> = {};
  if (options.sessionId) {
    headers['X-Session-Id'] = options.sessionId;
  }
  let body: BodyInit | undefined;
  if (options.formData) {
    body = options.formData;
  } else if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(options.body);
  }
  const res = await fetch(path, {
    method: options.method ?? 'GET',
    headers,
    body,
  });
  if (!res.ok) {
    let payload: ApiErrorPayload = {
      code: 'INFRA_ERROR',
      message: `请求失败 (${res.status})`,
    };
    try {
      const parsed = (await res.json()) as Partial<ApiErrorPayload> & { detail?: unknown };
      if (parsed.code && parsed.message) {
        payload = { code: parsed.code, message: parsed.message };
      } else if (typeof parsed.detail === 'string') {
        payload = { code: 'INPUT_INVALID', message: parsed.detail };
      }
    } catch {
      // keep default payload
    }
    throw new ApiError(res.status, payload.code, payload.message);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthStatus> {
  return requestJson<HealthStatus>('/api/health');
}

export function listSessions(): Promise<{ sessions: SessionInfo[] }> {
  return requestJson<{ sessions: SessionInfo[] }>('/api/sessions');
}

export function createSession(title?: string): Promise<SessionInfo> {
  return requestJson<SessionInfo>('/api/sessions', {
    method: 'POST',
    body: title ? { title } : {},
  });
}

export function renameSession(sessionId: string, title: string | null): Promise<SessionInfo> {
  return requestJson<SessionInfo>(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'PATCH',
    sessionId,
    body: { title },
  });
}

export function fetchRagDictionary(): Promise<{
  available: boolean;
  manifest: Record<string, unknown> | null;
  documents: { doc_id: string; title?: string; category?: string; summary?: string }[];
}> {
  return requestJson('/api/rag/dictionary');
}

export function listSemanticPresets(): Promise<{ presets: SemanticPresetPack[] }> {
  return requestJson('/api/semantic/presets');
}

export function getWorkspacePreferences(): Promise<{ preferences: WorkspacePreferences }> {
  return requestJson('/api/preferences');
}

export function updateWorkspacePreferences(
  body: WorkspacePreferencesInput,
): Promise<{ preferences: WorkspacePreferences }> {
  return requestJson('/api/preferences', { method: 'PUT', body });
}

export function listSessionMetrics(
  sessionId: string,
): Promise<{ metrics: MetricDefinition[]; presets: SemanticPresetPack[] }> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/metrics`, { sessionId });
}

export function upsertSessionMetric(
  sessionId: string,
  metricId: string,
  body: MetricDefinitionInput,
): Promise<{ metric: MetricDefinition }> {
  return requestJson(
    `/api/sessions/${encodeURIComponent(sessionId)}/metrics/${encodeURIComponent(metricId)}`,
    { method: 'PUT', sessionId, body },
  );
}

export function deleteSessionMetric(
  sessionId: string,
  metricId: string,
): Promise<{ deleted: boolean; metric_id: string }> {
  return requestJson(
    `/api/sessions/${encodeURIComponent(sessionId)}/metrics/${encodeURIComponent(metricId)}`,
    { method: 'DELETE', sessionId },
  );
}

export function applySessionMetricPreset(
  sessionId: string,
  packId: string,
): Promise<{ pack_id: string; applied_count: number; metrics: MetricDefinition[] }> {
  return requestJson(
    `/api/sessions/${encodeURIComponent(sessionId)}/metrics/presets/${encodeURIComponent(packId)}`,
    { method: 'POST', sessionId },
  );
}

export function deleteSession(sessionId: string): Promise<{ deleted: boolean; session_id: string }> {
  return requestJson<{ deleted: boolean; session_id: string }>(
    `/api/sessions/${encodeURIComponent(sessionId)}`,
    { method: 'DELETE', sessionId },
  );
}

export function getSessionState(sessionId: string): Promise<SessionStateResponse> {
  return requestJson<SessionStateResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/state`, {
    sessionId,
  });
}

export function listScenarios(): Promise<{ scenarios: ScenarioView[] }> {
  return requestJson<{ scenarios: ScenarioView[] }>('/api/scenarios');
}

export function loadScenario(
  sessionId: string,
  scenarioId: string,
): Promise<{ scenario: ScenarioView; datasets: DatasetView[]; question: string }> {
  return requestJson(
    `/api/sessions/${encodeURIComponent(sessionId)}/scenarios/${encodeURIComponent(scenarioId)}/load`,
    { method: 'POST', sessionId },
  );
}

export function uploadDataset(
  sessionId: string,
  file: File,
  opts: { parser_profile_id?: string; sheet?: string; dataset_id?: string } = {},
): Promise<DatasetView> {
  const formData = new FormData();
  formData.append('file', file);
  if (opts.parser_profile_id) formData.append('parser_profile_id', opts.parser_profile_id);
  if (opts.sheet) formData.append('sheet', opts.sheet);
  if (opts.dataset_id) formData.append('dataset_id', opts.dataset_id);
  return requestJson<DatasetView>(`/api/sessions/${encodeURIComponent(sessionId)}/datasets`, {
    method: 'POST',
    sessionId,
    formData,
  });
}

export function profileDataset(
  sessionId: string,
  datasetId: string,
): Promise<{ dataset: DatasetView; profile: ProfileOut }> {
  return requestJson(
    `/api/sessions/${encodeURIComponent(sessionId)}/datasets/${encodeURIComponent(datasetId)}/profile`,
    { method: 'POST', sessionId },
  );
}

export function previewDataset(
  sessionId: string,
  datasetId: string,
  body: { parser_profile_id?: string; sheet?: string | null; max_rows?: number } = {},
): Promise<DatasetPreviewResponse> {
  return requestJson<DatasetPreviewResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}/datasets/${encodeURIComponent(datasetId)}/preview`,
    { method: 'POST', sessionId, body },
  );
}

export function updateDatasetOptions(
  sessionId: string,
  datasetId: string,
  body: {
    parser_profile_id?: string;
    sheet?: string | null;
    header_row?: number;
    text_columns?: string[];
    published_at_column?: string | null;
    auto_profile?: boolean;
  },
): Promise<{ dataset: DatasetView; profile: ProfileOut | null }> {
  return requestJson<{ dataset: DatasetView; profile: ProfileOut | null }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/datasets/${encodeURIComponent(datasetId)}/options`,
    { method: 'PATCH', sessionId, body },
  );
}

export function deleteDataset(
  sessionId: string,
  datasetId: string,
): Promise<{ deleted: boolean; dataset_id: string }> {
  return requestJson(
    `/api/sessions/${encodeURIComponent(sessionId)}/datasets/${encodeURIComponent(datasetId)}`,
    { method: 'DELETE', sessionId },
  );
}

export function submitRun(
  sessionId: string,
  body: {
    question: string;
    dataset_ids: string[];
    thread_id?: string;
    authorize_python?: boolean;
    rag_enabled?: boolean;
  },
): Promise<{ run_id: string; session_id: string; thread_id: string; status: string; guidance?: string }> {
  return requestJson('/api/runs', { method: 'POST', sessionId, body });
}

export function submitRowFollowup(
  sessionId: string,
  body: {
    thread_id?: string;
    run_id: string;
    artifact_id: string;
    row_key?: string | unknown[];
    row_key_json?: string;
    column_id?: string | null;
    question?: string;
  },
): Promise<{ run_id: string; session_id: string; thread_id: string; status: string; route: string }> {
  return requestJson('/api/runs/row-followup', { method: 'POST', sessionId, body });
}

export function cancelRun(
  sessionId: string,
  runId: string,
): Promise<{ run_id: string; cancel_requested: boolean }> {
  return requestJson(`/api/runs/${encodeURIComponent(runId)}/cancel`, {
    method: 'POST',
    sessionId,
  });
}

export function resumeClarification(
  sessionId: string,
  threadId: string,
  body: {
    interrupt_id: string;
    selected_option?: string;
    clarifications?: Record<string, string>;
    authorize_python?: boolean;
  },
): Promise<{ run_id: string; session_id: string; thread_id: string; interrupt_id: string; status: string }> {
  return requestJson(`/api/threads/${encodeURIComponent(threadId)}/resume`, {
    method: 'POST',
    sessionId,
    body,
  });
}

export function cancelClarification(
  sessionId: string,
  threadId: string,
  interruptId?: string,
): Promise<{ thread_id: string; status: string }> {
  return requestJson(`/api/threads/${encodeURIComponent(threadId)}/cancel-clarification`, {
    method: 'POST',
    sessionId,
    body: { interrupt_id: interruptId ?? null },
  });
}

export function getRunDetail(sessionId: string, runId: string): Promise<RunDetailResponse> {
  return requestJson<RunDetailResponse>(`/api/runs/${encodeURIComponent(runId)}`, { sessionId });
}

export function getRunTable(
  sessionId: string,
  runId: string,
  params: { artifact_id?: string; page?: number; page_size?: number } = {},
): Promise<PaginatedTableResponse> {
  const qs = new URLSearchParams();
  if (params.artifact_id) qs.set('artifact_id', params.artifact_id);
  if (params.page) qs.set('page', String(params.page));
  if (params.page_size) qs.set('page_size', String(params.page_size));
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return requestJson<PaginatedTableResponse>(`/api/runs/${encodeURIComponent(runId)}/table${suffix}`, {
    sessionId,
  });
}

export function getRowEvidence(
  sessionId: string,
  runId: string,
  artifactId: string,
  rowKey: string | unknown[],
  columnId?: string,
  rowKeyToken?: string,
): Promise<RowEvidenceResult> {
  const qs = new URLSearchParams({ artifact_id: artifactId });
  if (rowKeyToken) {
    qs.set('row_key_json', rowKeyToken);
  } else {
    qs.set('row_key', typeof rowKey === 'string' ? rowKey : JSON.stringify(rowKey));
  }
  if (columnId) qs.set('column_id', columnId);
  return requestJson<RowEvidenceResult>(
    `/api/runs/${encodeURIComponent(runId)}/row-evidence?${qs.toString()}`,
    { sessionId },
  );
}

export function getRunTrace(sessionId: string, runId: string): Promise<RunTraceResponse> {
  return requestJson<RunTraceResponse>(`/api/runs/${encodeURIComponent(runId)}/trace`, { sessionId });
}

export function replayRun(
  sessionId: string,
  runId: string,
): Promise<{ run_id: string; parent_run_id: string; status: string }> {
  return requestJson(`/api/runs/${encodeURIComponent(runId)}/replay`, {
    method: 'POST',
    sessionId,
  });
}

export function getRunPlotData(sessionId: string, runId: string): Promise<PlotDataArtifact> {
  return requestJson<PlotDataArtifact>(
    `/api/runs/${encodeURIComponent(runId)}/artifacts/plot-data.json`,
    { sessionId },
  );
}

export function artifactUrl(sessionId: string, runId: string, artifactName: string): string {
  const qs = new URLSearchParams({ session_id: sessionId });
  return `/api/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(artifactName)}?${qs.toString()}`;
}

export function tableCsvUrl(sessionId: string, runId: string, artifactId?: string): string {
  const qs = new URLSearchParams({ session_id: sessionId });
  if (artifactId) qs.set('artifact_id', artifactId);
  return `/api/runs/${encodeURIComponent(runId)}/table.csv?${qs.toString()}`;
}

export function runBriefUrl(
  sessionId: string,
  runId: string,
  format: 'markdown' | 'html' = 'markdown',
): string {
  const qs = new URLSearchParams({ session_id: sessionId, format });
  return `/api/runs/${encodeURIComponent(runId)}/brief?${qs.toString()}`;
}

export function subscribeRunEvents(
  sessionId: string,
  runId: string,
  afterSeq: number,
  callbacks: {
    onEvent: (event: RunEventRecord) => void;
    onError: (message: string) => void;
    onDone: () => void;
  },
): () => void {
  const qs = new URLSearchParams({
    session_id: sessionId,
    after_seq: String(afterSeq),
  });
  const source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events?${qs.toString()}`);
  let closed = false;
  let seenSeq = afterSeq;
  let consecutiveErrors = 0;

  const handleMessage = (raw: MessageEvent) => {
    try {
      const parsed = JSON.parse(raw.data) as RunEventRecord;
      consecutiveErrors = 0;
      if (parsed.event_seq <= seenSeq) return;
      seenSeq = parsed.event_seq;
      callbacks.onEvent(parsed);
      if (parsed.event_type === 'terminal') {
        closed = true;
        source.close();
        callbacks.onDone();
      }
    } catch {
      // ignore malformed frame
    }
  };

  for (const eventName of [
    'enter',
    'exit',
    'retry',
    'stage',
    'step_start',
    'step_done',
    'synthesize_start',
    'clarification',
    'terminal',
    'error',
    'message',
  ]) {
    source.addEventListener(eventName, handleMessage as EventListener);
  }

  source.onopen = () => {
    consecutiveErrors = 0;
  };

  source.onerror = () => {
    if (closed) return;
    consecutiveErrors += 1;
    // Allow native EventSource Last-Event-ID reconnect on transient drops before giving up.
    if (source.readyState === EventSource.CLOSED || consecutiveErrors >= 3) {
      closed = true;
      source.close();
      callbacks.onError('事件流连接已断开，已保留收到的阶段进度。');
    }
  };

  return () => {
    closed = true;
    source.close();
  };
}

export function getObservabilitySummary(
  sessionId: string | null,
  options?: { scope?: 'session' | 'workspace'; days?: number; recentLimit?: number },
): Promise<ObservabilitySummary> {
  const scope = options?.scope ?? (sessionId ? 'session' : 'workspace');
  const qs = new URLSearchParams({
    scope,
    days: String(options?.days ?? 7),
    recent_limit: String(options?.recentLimit ?? 15),
  });
  return requestJson<ObservabilitySummary>(`/api/observability/summary?${qs.toString()}`, {
    sessionId: scope === 'session' ? (sessionId ?? undefined) : undefined,
  });
}
