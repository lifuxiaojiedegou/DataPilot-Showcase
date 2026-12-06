import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Database, Pencil, X } from 'lucide-react';
import {
  ApiError,
  applySessionMetricPreset,
  cancelClarification,
  cancelRun,
  createSession,
  deleteDataset,
  deleteSession,
  deleteSessionMetric,
  fetchHealth,
  fetchRagDictionary,
  getRowEvidence,
  getRunDetail,
  getSessionState,
  getWorkspacePreferences,
  listScenarios,
  listSemanticPresets,
  listSessions,
  loadScenario,
  previewDataset,
  profileDataset,
  renameSession,
  replayRun,
  resumeClarification,
  submitRowFollowup,
  submitRun,
  subscribeRunEvents,
  updateDatasetOptions,
  updateWorkspacePreferences,
  uploadDataset,
  upsertSessionMetric,
} from './api';
import ClarificationCard from './components/ClarificationCard';
import Composer from './components/Composer';
import DataDrawer from './components/DataDrawer';
import EvidenceDrawer, { type ActiveEvidenceContext } from './components/EvidenceDrawer';
import ImportPreviewModal from './components/ImportPreviewModal';
import MetricsDrawer from './components/MetricsDrawer';
import ReportCard, { type RowReturnTarget } from './components/ReportCard';
import Sidebar from './components/Sidebar';
import WelcomeView from './components/WelcomeView';
import type {
  DatasetPreviewResponse,
  DatasetView,
  HealthStatus,
  MetricDefinition,
  MetricDefinitionInput,
  ProfileOut,
  RunDetailResponse,
  RunEventRecord,
  RunSummaryView,
  ScenarioView,
  SemanticPresetPack,
  SessionInfo,
  SessionStateResponse,
  WorkspacePreferences,
  WorkspacePreferencesInput,
} from './types';
import { buildColumnLabelMap, isGuidanceQuestion, nextSessionTitle, sessionDisplayTitle } from './utils';

type RightDrawer =
  | { kind: 'none' }
  | { kind: 'data'; tab: 'datasets' | 'scenarios' }
  | { kind: 'metrics' }
  | { kind: 'evidence' };

const ACTIVE_SESSION_STORAGE_KEY = 'datapilot.activeSessionId';
const MAX_SSE_AUTO_RETRIES = 2;
const MAX_SSE_TOTAL_ATTACHES = 3;

function readSavedSessionId(): string | null {
  try {
    return window.localStorage.getItem(ACTIVE_SESSION_STORAGE_KEY);
  } catch {
    return null;
  }
}

function saveActiveSessionId(sid: string | null): void {
  try {
    if (sid) {
      window.localStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, sid);
    } else {
      window.localStorage.removeItem(ACTIVE_SESSION_STORAGE_KEY);
    }
  } catch {
    // ignore storage errors in restricted environments
  }
}

function makeOptimisticRun(params: {
  runId: string;
  sessionId: string;
  threadId: string | null;
  question: string;
  parentRunId?: string | null;
  route?: string | null;
}): RunSummaryView {
  const now = new Date().toISOString();
  return {
    run_id: params.runId,
    session_id: params.sessionId,
    thread_id: params.threadId,
    parent_run_id: params.parentRunId ?? null,
    question: params.question,
    status: 'RUNNING',
    outcome_kind: null,
    route: params.route ?? null,
    verification_level: null,
    error_code: null,
    error_hint: null,
    created_at_utc: now,
    updated_at_utc: now,
    finished_at_utc: null,
  };
}

export default function App() {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [ragDocCount, setRagDocCount] = useState<number | null>(null);

  const [sessions, setSessions] = useState<SessionInfo[]>([]);
  const [sessionId, setSessionId] = useState<string>('');
  const [sessionState, setSessionState] = useState<SessionStateResponse | null>(null);
  const [scenarios, setScenarios] = useState<ScenarioView[]>([]);
  const [semanticPresets, setSemanticPresets] = useState<SemanticPresetPack[]>([]);
  const [workspacePrefs, setWorkspacePrefs] = useState<WorkspacePreferences>({
    default_unit_scale: 'raw',
    preferred_date_grain: 'auto',
    default_exclude_refunded: false,
    custom_notes: [],
  });
  const [metricsSaving, setMetricsSaving] = useState(false);
  const [metricsError, setMetricsError] = useState<string | null>(null);

  const [selectedDatasetIds, setSelectedDatasetIds] = useState<string[]>([]);
  const [question, setQuestion] = useState('');
  const [ragEnabled, setRagEnabled] = useState(false);
  const [authorizePython, setAuthorizePython] = useState(false);

  const [runDetails, setRunDetails] = useState<Record<string, RunDetailResponse>>({});
  const [optimisticRun, setOptimisticRun] = useState<RunSummaryView | null>(null);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [activeRunSessionId, setActiveRunSessionId] = useState<string | null>(null);
  const [liveEvents, setLiveEvents] = useState<RunEventRecord[]>([]);

  const [rightDrawer, setRightDrawer] = useState<RightDrawer>({ kind: 'none' });
  const [evidenceCtx, setEvidenceCtx] = useState<ActiveEvidenceContext | null>(null);
  const [returnFocusTarget, setReturnFocusTarget] = useState<RowReturnTarget | null>(null);

  const [editingTopTitle, setEditingTopTitle] = useState(false);
  const [topTitleDraft, setTopTitleDraft] = useState('');

  const [submitting, setSubmitting] = useState(false);
  const [cancelingRunId, setCancelingRunId] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [profilingId, setProfilingId] = useState<string | null>(null);
  const [previewDatasetTarget, setPreviewDatasetTarget] = useState<{
    sessionId: string;
    dataset: DatasetView;
  } | null>(null);
  const [deletingSessionId, setDeletingSessionId] = useState<string | null>(null);

  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [dataError, setDataError] = useState<string | null>(null);
  const [noticeBanner, setNoticeBanner] = useState<string | null>(null);

  // Guard refs (M2/M3/M5: isolate stale async responses, deletion races, and SSE retry bounds)
  const activeSessionIdRef = useRef<string>('');
  const sessionEpochRef = useRef<number>(0);
  const sessionLoadSeqRef = useRef<number>(0);
  const evidenceSeqRef = useRef<number>(0);
  const sessionsRef = useRef<SessionInfo[]>([]);
  const runDetailsRef = useRef<Record<string, RunDetailResponse>>({});
  const subscribedRunIdRef = useRef<string | null>(null);
  const unsubscribeRef = useRef<(() => void) | null>(null);
  const sseFailureCountRef = useRef<Record<string, number>>({});
  const sseTotalAttachCountRef = useRef<Record<string, number>>({});
  const lastEventSeqRef = useRef<Record<string, number>>({});
  const sseRetryTimerRef = useRef<number | null>(null);
  const narrationPollTimerRef = useRef<number | null>(null);
  const healthRef = useRef<HealthStatus | null>(null);
  const quickUploadRef = useRef<HTMLInputElement | null>(null);
  const scrollBottomRef = useRef<HTMLDivElement | null>(null);
  const topTitleInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    healthRef.current = health;
  }, [health]);

  useEffect(() => {
    return () => {
      if (narrationPollTimerRef.current !== null) {
        window.clearTimeout(narrationPollTimerRef.current);
        narrationPollTimerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    activeSessionIdRef.current = sessionId;
    if (narrationPollTimerRef.current !== null) {
      window.clearTimeout(narrationPollTimerRef.current);
      narrationPollTimerRef.current = null;
    }
    if (sessionId) {
      saveActiveSessionId(sessionId);
    }
  }, [sessionId]);

  useEffect(() => {
    sessionsRef.current = sessions;
  }, [sessions]);

  useEffect(() => {
    runDetailsRef.current = runDetails;
  }, [runDetails]);

  useEffect(() => {
    if (editingTopTitle && topTitleInputRef.current) {
      topTitleInputRef.current.focus();
      topTitleInputRef.current.select();
    }
  }, [editingTopTitle]);

  const clearRetryTimer = useCallback(() => {
    if (sseRetryTimerRef.current !== null) {
      window.clearTimeout(sseRetryTimerRef.current);
      sseRetryTimerRef.current = null;
    }
  }, []);

  const stopStream = useCallback(() => {
    clearRetryTimer();
    if (unsubscribeRef.current) {
      unsubscribeRef.current();
      unsubscribeRef.current = null;
    }
    subscribedRunIdRef.current = null;
  }, [clearRetryTimer]);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
      if (h.rag_available) {
        fetchRagDictionary()
          .then((dict) => setRagDocCount(dict.documents.length))
          .catch(() => undefined);
      }
    } catch {
      // ignore initial health failure
    }
  }, []);

  const loadDetailsForRuns = useCallback(async (sid: string, runIds: string[], seq: number) => {
    if (!runIds.length) return;
    const results = await Promise.allSettled(runIds.map((rid) => getRunDetail(sid, rid)));
    if (activeSessionIdRef.current !== sid || sessionLoadSeqRef.current !== seq) return;
    setRunDetails((prev) => {
      const next = { ...prev };
      for (const res of results) {
        if (res.status === 'fulfilled') {
          next[res.value.run_id] = res.value;
        }
      }
      return next;
    });
  }, []);

  const attachRunStreamRef = useRef<(sid: string, runId: string) => void>(() => undefined);

  const refreshSession = useCallback(
    async (sid: string, opts?: { forceDetailIds?: string[]; allowSseAutoAttach?: boolean }) => {
      if (!sid) return;
      const seq = ++sessionLoadSeqRef.current;
      const state = await getSessionState(sid);
      if (activeSessionIdRef.current !== sid || sessionLoadSeqRef.current !== seq) return;

      setSessionState(state);
      setOptimisticRun((prev) => {
        if (!prev || prev.session_id !== sid) return null;
        return state.runs.some((r) => r.run_id === prev.run_id) ? null : prev;
      });

      setSelectedDatasetIds((prev) => {
        const available = new Set(state.datasets.map((d) => d.dataset_id));
        const kept = prev.filter((id) => available.has(id)).slice(0, 2);
        if (kept.length > 0) return kept;
        if (state.summary.active_datasets.length > 0) {
          return state.summary.active_datasets
            .map((d) => d.dataset_id)
            .filter((id) => available.has(id))
            .slice(0, 2);
        }
        return state.datasets.slice(0, 2).map((d) => d.dataset_id);
      });

      const forceSet = new Set(opts?.forceDetailIds ?? []);
      const existingDetails = runDetailsRef.current;
      const idsToFetch = state.runs
        .map((r) => r.run_id)
        .filter((rid) => forceSet.has(rid) || !existingDetails[rid] || existingDetails[rid].status === 'RUNNING');
      void loadDetailsForRuns(sid, idsToFetch, seq);

      // M1 + M5: Auto-reattach SSE stream on refresh/switch with bounded retry limit per run_id
      const runningRun = state.runs.find((r) => r.status === 'RUNNING');
      const allowAutoAttach = opts?.allowSseAutoAttach ?? true;
      if (runningRun) {
        const failures = sseFailureCountRef.current[runningRun.run_id] ?? 0;
        const totalAttaches = sseTotalAttachCountRef.current[runningRun.run_id] ?? 0;
        if (
          allowAutoAttach &&
          subscribedRunIdRef.current !== runningRun.run_id &&
          failures < MAX_SSE_AUTO_RETRIES &&
          totalAttaches < MAX_SSE_TOTAL_ATTACHES
        ) {
          attachRunStreamRef.current(sid, runningRun.run_id);
        } else {
          setActiveRunId(runningRun.run_id);
          setActiveRunSessionId(sid);
        }
      } else {
        setActiveRunId((prev) => (activeRunSessionId === sid ? null : prev));
        setActiveRunSessionId((prev) => (prev === sid ? null : prev));
      }
    },
    [activeRunSessionId, loadDetailsForRuns],
  );

  const safeRefreshSession = useCallback(
    (sid: string, opts?: { forceDetailIds?: string[]; allowSseAutoAttach?: boolean }) => {
      void refreshSession(sid, opts).catch((err: unknown) => {
        if (activeSessionIdRef.current === sid) {
          setErrorBanner(err instanceof Error ? err.message : '刷新会话状态失败，请稍后重试。');
        }
      });
    },
    [refreshSession],
  );

  const attachRunStream = useCallback(
    (sid: string, runId: string) => {
      stopStream();
      const startAfterSeq = lastEventSeqRef.current[runId] ?? 0;
      sseTotalAttachCountRef.current[runId] = (sseTotalAttachCountRef.current[runId] ?? 0) + 1;
      subscribedRunIdRef.current = runId;
      setActiveRunId(runId);
      setActiveRunSessionId(sid);
      setCancelingRunId((prev) => (prev === runId ? prev : null));
      if (startAfterSeq === 0) {
        setLiveEvents([]);
      }
      setErrorBanner(null);

      unsubscribeRef.current = subscribeRunEvents(sid, runId, startAfterSeq, {
        onEvent: (event) => {
          const prevSeq = lastEventSeqRef.current[runId] ?? 0;
          if (event.event_seq > prevSeq) {
            lastEventSeqRef.current[runId] = event.event_seq;
            sseFailureCountRef.current[runId] = 0;
          }
          if (activeSessionIdRef.current !== sid) return;
          setLiveEvents((prev) =>
            prev.some((e) => e.event_seq === event.event_seq) ? prev : [...prev, event],
          );
          // Reconcile terminal status immediately so a transient /state 503 never leaves the card stuck in RUNNING.
          if (event.event_type === 'terminal') {
            const payloadOutcome =
              typeof event.payload?.outcome_kind === 'string' ? event.payload.outcome_kind : null;
            const payloadGuidance = payloadOutcome === 'guidance' && typeof event.payload?.guidance === 'string'
              ? event.payload.guidance : undefined;
            const payloadLevel =
              event.payload?.verification_level === 'verified_dsl' ||
              event.payload?.verification_level === 'sandbox_audited'
                ? event.payload.verification_level
                : null;
            const terminalStatus = event.status || 'SUCCEEDED';
            const errorCode =
              ['FAILED', 'CANCELLED', 'INTERRUPTED'].includes(terminalStatus) &&
              typeof event.payload?.reason_code === 'string' ? event.payload.reason_code : null;
            const failureStage =
              typeof event.payload?.failure_stage === 'string' ? event.payload.failure_stage : null;
            setOptimisticRun((prev) =>
              prev && prev.run_id === runId
                ? {
                    ...prev,
                    status: terminalStatus,
                    outcome_kind: payloadOutcome ?? prev.outcome_kind,
                    guidance: payloadGuidance ?? prev.guidance,
                    verification_level: payloadLevel ?? prev.verification_level,
                    error_code: errorCode ?? prev.error_code,
                    failure_stage: failureStage ?? prev.failure_stage,
                    finished_at_utc: event.created_at_utc,
                  }
                : prev,
            );
            setSessionState((prev) => {
              if (!prev || prev.session.session_id !== sid) return prev;
              if (!prev.runs.some((r) => r.run_id === runId)) return prev;
              return {
                ...prev,
                runs: prev.runs.map((r) =>
                  r.run_id === runId
                    ? {
                        ...r,
                        status: terminalStatus,
                        outcome_kind: payloadOutcome ?? r.outcome_kind,
                        guidance: payloadGuidance ?? r.guidance,
                        verification_level: payloadLevel ?? r.verification_level,
                        error_code: errorCode ?? r.error_code,
                        failure_stage: failureStage ?? r.failure_stage,
                        finished_at_utc: event.created_at_utc,
                      }
                    : r,
                ),
              };
            });
            setRunDetails((prev) => {
              const cached = prev[runId];
              if (!cached || cached.status !== 'RUNNING') return prev;
              return {
                ...prev,
                [runId]: {
                  ...cached,
                  status: terminalStatus,
                  outcome_kind: payloadOutcome ?? cached.outcome_kind,
                  guidance: payloadGuidance ?? cached.guidance,
                  verification_level: payloadLevel ?? cached.verification_level,
                  error_code: errorCode ?? cached.error_code,
                  failure_stage: failureStage ?? cached.failure_stage,
                  finished_at_utc: event.created_at_utc,
                },
              };
            });
          }
        },
        onError: (msg) => {
          subscribedRunIdRef.current = null;
          setCancelingRunId((prev) => (prev === runId ? null : prev));
          const attempts = (sseFailureCountRef.current[runId] ?? 0) + 1;
          const totalAttaches = sseTotalAttachCountRef.current[runId] ?? 0;
          sseFailureCountRef.current[runId] = attempts;
          if (activeSessionIdRef.current !== sid) return;

          if (attempts < MAX_SSE_AUTO_RETRIES && totalAttaches < MAX_SSE_TOTAL_ATTACHES) {
            setErrorBanner(`${msg} 正在尝试重新连接（${attempts}/${MAX_SSE_AUTO_RETRIES}）…`);
            clearRetryTimer();
            sseRetryTimerRef.current = window.setTimeout(() => {
              sseRetryTimerRef.current = null;
              if (activeSessionIdRef.current !== sid) return;
              safeRefreshSession(sid, { forceDetailIds: [runId], allowSseAutoAttach: true });
            }, 1200 * attempts);
          } else {
            setErrorBanner(`${msg} 已达到自动重连上限，请刷新页面查看最新进度。`);
            safeRefreshSession(sid, { forceDetailIds: [runId], allowSseAutoAttach: false });
          }
          void refreshHealth();
        },
        onDone: () => {
          subscribedRunIdRef.current = null;
          delete sseFailureCountRef.current[runId];
          delete sseTotalAttachCountRef.current[runId];
          delete lastEventSeqRef.current[runId];
          setCancelingRunId((prev) => (prev === runId ? null : prev));
          if (activeSessionIdRef.current === sid) {
            setActiveRunId((prev) => (prev === runId ? null : prev));
            setActiveRunSessionId((prev) => (prev === sid ? null : prev));
            safeRefreshSession(sid, { forceDetailIds: [runId], allowSseAutoAttach: false });
            // Post-publication narration runs asynchronously after slot release; poll briefly until ready.
            if (healthRef.current?.llm?.enabled && healthRef.current?.llm?.narrate) {
              const delays = [1200, 2000, 3000, 4000];
              const pollNarration = (step: number) => {
                if (step >= delays.length || activeSessionIdRef.current !== sid) return;
                if (narrationPollTimerRef.current !== null) {
                  window.clearTimeout(narrationPollTimerRef.current);
                }
                narrationPollTimerRef.current = window.setTimeout(async () => {
                  narrationPollTimerRef.current = null;
                  if (activeSessionIdRef.current !== sid) return;
                  try {
                    const detail = await getRunDetail(sid, runId);
                    if (activeSessionIdRef.current !== sid) return;
                    setRunDetails((prev) => ({ ...prev, [runId]: detail }));
                    if (
                      detail.narration ||
                      detail.status !== 'SUCCEEDED' ||
                      !detail.verification_level
                    ) {
                      return;
                    }
                  } catch {
                    return;
                  }
                  pollNarration(step + 1);
                }, delays[step]);
              };
              pollNarration(0);
            }
          }
          void refreshHealth();
        },
      });
    },
    [clearRetryTimer, refreshHealth, safeRefreshSession, stopStream],
  );

  useEffect(() => {
    attachRunStreamRef.current = attachRunStream;
  }, [attachRunStream]);

  // Initial bootstrap (M1: restore previously active session from localStorage)
  useEffect(() => {
    let cancelled = false;
    async function boot() {
      await refreshHealth();
      try {
        const [{ sessions: existing }, { scenarios: sc }, presetRes, prefsRes] = await Promise.all([
          listSessions(),
          listScenarios(),
          listSemanticPresets().catch(() => ({ presets: [] as SemanticPresetPack[] })),
          getWorkspacePreferences().catch(() => null),
        ]);
        if (cancelled) return;
        setScenarios(sc);
        setSemanticPresets(presetRes.presets);
        if (prefsRes?.preferences) {
          setWorkspacePrefs(prefsRes.preferences);
        }
        let targetList = existing;
        if (targetList.length === 0) {
          const created = await createSession('会话 1');
          targetList = [created];
        }
        if (cancelled) return;
        setSessions(targetList);
        sessionsRef.current = targetList;
        const savedId = readSavedSessionId();
        const initialSession =
          (savedId ? targetList.find((s) => s.session_id === savedId) : null) ?? targetList[0];
        const firstId = initialSession.session_id;
        activeSessionIdRef.current = firstId;
        setSessionId(firstId);
        await refreshSession(firstId);
      } catch (err) {
        if (!cancelled) {
          setErrorBanner(err instanceof Error ? err.message : '初始化工作台失败，请确认后端服务已启动。');
        }
      }
    }
    void boot();
    return () => {
      cancelled = true;
      stopStream();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const orderedRuns = useMemo(() => {
    const runs = [...(sessionState?.runs ?? [])];
    if (
      optimisticRun &&
      optimisticRun.session_id === sessionId &&
      !runs.some((r) => r.run_id === optimisticRun.run_id)
    ) {
      runs.push(optimisticRun);
    }
    return runs.sort((a, b) => Date.parse(a.created_at_utc) - Date.parse(b.created_at_utc));
  }, [optimisticRun, sessionId, sessionState?.runs]);

  // Gently scroll to newest turn when a new run or clarification arrives
  useEffect(() => {
    if (orderedRuns.length > 0 || sessionState?.pending_interrupt) {
      scrollBottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }
  }, [orderedRuns.length, sessionState?.pending_interrupt?.interrupt_id]);

  const currentSessionIndex = sessions.findIndex((s) => s.session_id === sessionId);
  const currentSession = currentSessionIndex >= 0 ? sessions[currentSessionIndex] : null;
  const currentSessionTitle = currentSession
    ? sessionDisplayTitle(currentSession, currentSessionIndex)
    : 'DataPilot';

  const isCurrentSessionRunning = Boolean(activeRunId && activeRunSessionId === sessionId);
  const isCurrentRunCanceling = Boolean(activeRunId && cancelingRunId === activeRunId);
  const isBusy = Boolean(activeRunId || submitting);

  const resetSessionTransientUi = useCallback(() => {
    sessionEpochRef.current += 1;
    stopStream();
    lastEventSeqRef.current = {};
    sseTotalAttachCountRef.current = {};
    sseFailureCountRef.current = {};
    setAuthorizePython(false);
    setOptimisticRun(null);
    setActiveRunId(null);
    setActiveRunSessionId(null);
    setCancelingRunId(null);
    setLiveEvents([]);
    setRunDetails({});
    setEvidenceCtx(null);
    setPreviewDatasetTarget(null);
    setReturnFocusTarget(null);
    setRightDrawer({ kind: 'none' });
    setErrorBanner(null);
    setDataError(null);
    setNoticeBanner(null);
    setEditingTopTitle(false);
  }, [stopStream]);

  const handleSelectSession = async (nextId: string) => {
    if (nextId === sessionId) return;
    resetSessionTransientUi();
    activeSessionIdRef.current = nextId;
    setSessionId(nextId);
    setSessionState(null);
    setSelectedDatasetIds([]);
    try {
      await refreshSession(nextId);
    } catch (err) {
      if (activeSessionIdRef.current === nextId) {
        setErrorBanner(err instanceof Error ? err.message : '切换会话失败');
      }
    }
  };

  const handleCreateSession = async () => {
    try {
      const created = await createSession(nextSessionTitle(sessionsRef.current));
      setSessions((prev) => {
        const next = [...prev, created];
        sessionsRef.current = next;
        return next;
      });
      resetSessionTransientUi();
      // M2: clear previous session view BEFORE fetching new session state
      setSessionState(null);
      setQuestion('');
      activeSessionIdRef.current = created.session_id;
      setSessionId(created.session_id);
      setSelectedDatasetIds([]);
      await refreshSession(created.session_id);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : '创建会话失败');
    }
  };

  const handleRenameSession = async (targetId: string, newTitle: string) => {
    try {
      const updated = await renameSession(targetId, newTitle);
      setSessions((prev) => {
        const next = prev.map((s) => (s.session_id === targetId ? updated : s));
        sessionsRef.current = next;
        return next;
      });
      // M2: never let a delayed rename from session A overwrite session B's sessionState / thread_id
      if (activeSessionIdRef.current === targetId) {
        setSessionState((prev) =>
          prev && prev.session.session_id === targetId
            ? { ...prev, session: updated }
            : prev,
        );
      }
    } catch (err) {
      if (activeSessionIdRef.current === targetId) {
        setErrorBanner(err instanceof Error ? err.message : '重命名会话失败');
      }
    }
  };

  const handleDeleteSession = async (targetId: string) => {
    if (deletingSessionId) return;
    setDeletingSessionId(targetId);
    setErrorBanner(null);
    try {
      await deleteSession(targetId);
      // M3: compute remaining from latest ref and inspect activeSessionIdRef AFTER await
      const remaining = sessionsRef.current.filter((s) => s.session_id !== targetId);
      const currentSid = activeSessionIdRef.current;

      if (remaining.length === 0) {
        // Remove the deleted session immediately so concurrent manual creates see the right base list
        setSessions([]);
        sessionsRef.current = [];
        const fresh = await createSession('会话 1');
        // Merge with any sessions created manually while the fallback create was in flight
        const latestWithoutDeleted = sessionsRef.current.filter((s) => s.session_id !== targetId);
        const merged = latestWithoutDeleted.some((s) => s.session_id === fresh.session_id)
          ? latestWithoutDeleted
          : [fresh, ...latestWithoutDeleted];
        setSessions(merged);
        sessionsRef.current = merged;

        const currentAfter = activeSessionIdRef.current;
        if (!currentAfter || currentAfter === targetId || !merged.some((s) => s.session_id === currentAfter)) {
          resetSessionTransientUi();
          setSessionState(null);
          setQuestion('');
          activeSessionIdRef.current = fresh.session_id;
          setSessionId(fresh.session_id);
          setSelectedDatasetIds([]);
          safeRefreshSession(fresh.session_id);
        }
      } else {
        setSessions(remaining);
        sessionsRef.current = remaining;
        if (currentSid === targetId) {
          const nextId = remaining[remaining.length - 1].session_id;
          resetSessionTransientUi();
          setSessionState(null);
          activeSessionIdRef.current = nextId;
          setSessionId(nextId);
          setSelectedDatasetIds([]);
          safeRefreshSession(nextId);
        }
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : '删除会话失败');
    } finally {
      setDeletingSessionId(null);
    }
  };

  const handleUploadFile = async (
    file: File,
    opts: { parser_profile_id?: string; sheet?: string } = {},
  ) => {
    const targetSid = sessionId;
    const epoch = sessionEpochRef.current;
    if (!targetSid) return;
    setUploading(true);
    setDataError(null);
    setErrorBanner(null);
    try {
      const ds = await uploadDataset(targetSid, file, opts);
      if (activeSessionIdRef.current !== targetSid || sessionEpochRef.current !== epoch) return;
      setSelectedDatasetIds((prev) => {
        const dedup = prev.filter((id) => id !== ds.dataset_id);
        return [ds.dataset_id, ...dedup].slice(0, 2);
      });
      await refreshSession(targetSid);
      if (activeSessionIdRef.current !== targetSid || sessionEpochRef.current !== epoch) return;
      setNoticeBanner(
        `已上传 ${ds.original_name}，可在右上角“数据集”点击“表头与编号”指定列名行或编号文本列，或直接提问。`,
      );
    } catch (err) {
      if (activeSessionIdRef.current === targetSid) {
        const raw = err instanceof Error ? err.message : '上传表格失败';
        const isAmbiguousEncoding = /ambiguous between utf-8 and gb18030/i.test(raw);
        const msg = isAmbiguousEncoding
          ? '该 CSV 编码在 UTF-8 与 GB18030 之间存在歧义，请在右上角“数据集 → 高级解析选项”中手动指定编码后重新上传。'
          : raw;
        setDataError(msg);
        setErrorBanner(msg);
        if (isAmbiguousEncoding) {
          setRightDrawer({ kind: 'data', tab: 'datasets' });
        }
      }
    } finally {
      setUploading(false);
    }
  };

  const handleProfileDataset = async (datasetId: string): Promise<ProfileOut | null> => {
    const targetSid = sessionId;
    const epoch = sessionEpochRef.current;
    if (!targetSid) return null;
    setProfilingId(datasetId);
    setDataError(null);
    try {
      const res = await profileDataset(targetSid, datasetId);
      if (activeSessionIdRef.current !== targetSid || sessionEpochRef.current !== epoch) return null;
      await refreshSession(targetSid);
      return res.profile;
    } catch (err) {
      if (activeSessionIdRef.current === targetSid) {
        const raw = err instanceof Error ? err.message : '沙箱探查失败';
        const isAmbiguousEncoding = /ambiguous between utf-8 and gb18030/i.test(raw);
        const msg = isAmbiguousEncoding
          ? '该 CSV 编码在 UTF-8 与 GB18030 之间存在歧义，请展开上方“高级解析选项”手动指定 UTF-8 或 GB18030 后重新上传。'
          : raw;
        setDataError(msg);
      }
      return null;
    } finally {
      setProfilingId((prev) => (prev === datasetId ? null : prev));
    }
  };

  const handlePreviewDataset = async (
    expectedSessionId: string,
    datasetId: string,
    opts: { parser_profile_id?: string; sheet?: string | null; max_rows?: number },
  ): Promise<DatasetPreviewResponse> => {
    if (!expectedSessionId || activeSessionIdRef.current !== expectedSessionId) {
      throw new Error('会话已切换，预览已取消');
    }
    return previewDataset(expectedSessionId, datasetId, opts);
  };

  const handleApplyDatasetOptions = async (
    expectedSessionId: string,
    datasetId: string,
    opts: {
      parser_profile_id?: string;
      sheet?: string | null;
      header_row: number;
      text_columns: string[];
      published_at_column: string | null;
      auto_profile: boolean;
    },
  ): Promise<{ dataset: DatasetView; profile: ProfileOut | null }> => {
    const epoch = sessionEpochRef.current;
    if (!expectedSessionId || activeSessionIdRef.current !== expectedSessionId) {
      throw new Error('会话已切换，已取消应用更改');
    }
    const res = await updateDatasetOptions(expectedSessionId, datasetId, opts);
    if (activeSessionIdRef.current === expectedSessionId && sessionEpochRef.current === epoch) {
      await refreshSession(expectedSessionId);
      const profileSummary = res.profile
        ? `${res.profile.columns.length} 列、${res.profile.row_count} 条数据`
        : `第 ${res.dataset.header_row ?? opts.header_row} 行作为列名`;
      const disclosureSummary = res.dataset.published_at_column
        ? ` · 披露日 ${res.dataset.published_at_column}`
        : '';
      setNoticeBanner(
        `已更新 ${res.dataset.original_name}（v${res.dataset.version}）：第 ${res.dataset.header_row ?? opts.header_row} 行作为列名 · ${profileSummary}${disclosureSummary}。`,
      );
    }
    return res;
  };

  const handleDeleteDataset = async (datasetId: string) => {
    const targetSid = sessionId;
    const epoch = sessionEpochRef.current;
    if (!targetSid) return;
    setDataError(null);
    try {
      await deleteDataset(targetSid, datasetId);
      if (activeSessionIdRef.current !== targetSid || sessionEpochRef.current !== epoch) return;
      setSelectedDatasetIds((prev) => prev.filter((id) => id !== datasetId));
      await refreshSession(targetSid);
    } catch (err) {
      if (activeSessionIdRef.current === targetSid) {
        setDataError(err instanceof Error ? err.message : '删除数据集失败');
      }
    }
  };

  const handleLoadScenario = async (scenario: ScenarioView) => {
    const targetSid = sessionId;
    const epoch = sessionEpochRef.current;
    if (!targetSid) return;
    setDataError(null);
    setErrorBanner(null);
    try {
      const res = await loadScenario(targetSid, scenario.id);
      // M2: ignore stale scenario load response if user switched session
      if (activeSessionIdRef.current !== targetSid || sessionEpochRef.current !== epoch) return;
      setSelectedDatasetIds(res.datasets.slice(0, 2).map((d) => d.dataset_id));
      setQuestion(res.question);
      setAuthorizePython(false); // Never auto-check one-time Python approval
      setRightDrawer({ kind: 'none' });
      await refreshSession(targetSid);
      if (activeSessionIdRef.current !== targetSid || sessionEpochRef.current !== epoch) return;
      setNoticeBanner(
        scenario.requires_python_approval
          ? `已装载「${scenario.title}」并预填问题（该场景需手动勾选一次性沙箱 Python 授权后发送）。`
          : `已装载「${scenario.title}」并预填问题，点击“发送分析”或按 Enter 开始。`,
      );
    } catch (err) {
      if (activeSessionIdRef.current === targetSid) {
        const msg = err instanceof Error ? err.message : '装载示例场景失败';
        setDataError(msg);
        setErrorBanner(msg);
      }
    }
  };

  const handleSubmitRun = async (
    overrideQuestion?: string,
    options?: { authorizePython?: boolean },
  ) => {
    const targetSid = sessionId;
    const epoch = sessionEpochRef.current;
    const targetThreadId =
      sessionState?.session.session_id === targetSid ? sessionState.session.thread_id : undefined;
    const submittedQuestion = (overrideQuestion ?? question).trim();
    if (!targetSid || !submittedQuestion || isBusy ||
        (selectedDatasetIds.length === 0 && !isGuidanceQuestion(submittedQuestion))) return;
    const usePython = options?.authorizePython ?? authorizePython;
    // H1: Immediately consume one-time Python approval upon submission
    setAuthorizePython(false);
    setSubmitting(true);
    setErrorBanner(null);
    setNoticeBanner(null);
    try {
      const res = await submitRun(targetSid, {
        question: submittedQuestion,
        dataset_ids: selectedDatasetIds,
        thread_id: targetThreadId,
        authorize_python: usePython,
        rag_enabled: ragEnabled,
      });
      if (activeSessionIdRef.current !== targetSid || sessionEpochRef.current !== epoch) return;
      if (overrideQuestion === undefined) {
        setQuestion('');
      }
      const turn = makeOptimisticRun({
        runId: res.run_id,
        sessionId: targetSid,
        threadId: res.thread_id,
        question: submittedQuestion,
      });
      if (res.guidance) {
        setOptimisticRun({
          ...turn, status: 'SUCCEEDED', outcome_kind: 'guidance', guidance: res.guidance,
          finished_at_utc: turn.created_at_utc,
        });
      } else {
        setOptimisticRun(turn);
        attachRunStream(targetSid, res.run_id);
      }
      safeRefreshSession(targetSid);
    } catch (err) {
      if (activeSessionIdRef.current === targetSid) {
        setErrorBanner(
          err instanceof ApiError ? err.message : err instanceof Error ? err.message : '提交分析失败',
        );
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancelRun = async () => {
    const targetSid = sessionId;
    const targetRunId = activeRunId;
    if (!targetSid || !targetRunId || cancelingRunId === targetRunId) return;
    setCancelingRunId(targetRunId);
    try {
      await cancelRun(targetSid, targetRunId);
    } catch (err) {
      if (activeSessionIdRef.current === targetSid) {
        setErrorBanner(err instanceof Error ? err.message : '取消运行失败');
      }
      setCancelingRunId((prev) => (prev === targetRunId ? null : prev));
    }
  };

  const handleResumeClarification = async (payload: {
    interrupt_id: string;
    selected_option?: string;
    clarifications?: Record<string, string>;
    authorize_python?: boolean;
  }) => {
    const targetSid = sessionId;
    const epoch = sessionEpochRef.current;
    const targetThreadId =
      sessionState?.session.session_id === targetSid ? sessionState.session.thread_id : null;
    if (!targetSid || !targetThreadId) return;
    setErrorBanner(null);
    setNoticeBanner(null);
    try {
      const res = await resumeClarification(targetSid, targetThreadId, payload);
      if (activeSessionIdRef.current !== targetSid || sessionEpochRef.current !== epoch) return;
      setOptimisticRun(
        makeOptimisticRun({
          runId: res.run_id,
          sessionId: targetSid,
          threadId: res.thread_id,
          question: sessionState?.pending_interrupt?.question ?? '确认口径后继续分析',
        }),
      );
      attachRunStream(targetSid, res.run_id);
      safeRefreshSession(targetSid);
    } catch (err) {
      if (activeSessionIdRef.current === targetSid) {
        setErrorBanner(err instanceof Error ? err.message : '提交口径确认失败');
      }
    }
  };

  const handleCancelClarification = async (interruptId: string) => {
    const targetSid = sessionId;
    const epoch = sessionEpochRef.current;
    const targetThreadId =
      sessionState?.session.session_id === targetSid ? sessionState.session.thread_id : null;
    if (!targetSid || !targetThreadId) return;
    setErrorBanner(null);
    try {
      await cancelClarification(targetSid, targetThreadId, interruptId);
      if (activeSessionIdRef.current !== targetSid || sessionEpochRef.current !== epoch) return;
      await refreshSession(targetSid);
    } catch (err) {
      if (activeSessionIdRef.current === targetSid) {
        setErrorBanner(err instanceof Error ? err.message : '取消澄清失败');
      }
    }
  };

  const handleInspectRow = async (params: {
    runId: string;
    artifactId: string;
    rowKey: string | unknown[];
    rowKeyToken?: string;
    rowLabel: string;
    page: number;
    rowIndex: number;
  }) => {
    const targetSid = sessionId;
    if (!targetSid) return;
    const reqSeq = ++evidenceSeqRef.current;
    setRightDrawer({ kind: 'evidence' });
    setEvidenceCtx({
      ...params,
      loading: true,
      error: null,
      data: null,
    });
    try {
      const result = await getRowEvidence(
        targetSid,
        params.runId,
        params.artifactId,
        params.rowKey,
        undefined,
        params.rowKeyToken,
      );
      if (activeSessionIdRef.current !== targetSid || evidenceSeqRef.current !== reqSeq) return;
      setEvidenceCtx((prev) => (prev ? { ...prev, loading: false, data: result } : null));
    } catch (err) {
      if (activeSessionIdRef.current !== targetSid || evidenceSeqRef.current !== reqSeq) return;
      setEvidenceCtx((prev) =>
        prev
          ? {
              ...prev,
              loading: false,
              error: err instanceof Error ? err.message : '读取行级证据失败',
            }
          : null,
      );
    }
  };

  const handleFollowupRow = async (params: {
    runId: string;
    artifactId: string;
    rowKey: string | unknown[];
    rowKeyToken?: string;
    rowLabel: string;
  }) => {
    const targetSid = sessionId;
    const epoch = sessionEpochRef.current;
    const targetThreadId =
      sessionState?.session.session_id === targetSid ? sessionState.session.thread_id : undefined;
    if (!targetSid || isBusy) return;
    const followupQuestion = `核查并解释行「${params.rowLabel}」的数值来源与计算口径`;
    setSubmitting(true);
    setErrorBanner(null);
    setNoticeBanner(null);
    try {
      const res = await submitRowFollowup(targetSid, {
        thread_id: targetThreadId,
        run_id: params.runId,
        artifact_id: params.artifactId,
        row_key: params.rowKeyToken ? undefined : params.rowKey,
        row_key_json: params.rowKeyToken,
        question: followupQuestion,
      });
      if (activeSessionIdRef.current !== targetSid || sessionEpochRef.current !== epoch) return;
      setOptimisticRun(
        makeOptimisticRun({
          runId: res.run_id,
          sessionId: targetSid,
          threadId: res.thread_id,
          parentRunId: params.runId,
          question: followupQuestion,
          route: 'row_followup',
        }),
      );
      attachRunStream(targetSid, res.run_id);
      safeRefreshSession(targetSid);
    } catch (err) {
      if (activeSessionIdRef.current === targetSid) {
        setErrorBanner(err instanceof Error ? err.message : '发起点行追问失败');
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleReplay = async (runId: string, actionLabel = '重放验证') => {
    const targetSid = sessionId;
    const epoch = sessionEpochRef.current;
    if (!targetSid || isBusy) return;
    setSubmitting(true);
    setErrorBanner(null);
    try {
      const res = await replayRun(targetSid, runId);
      if (activeSessionIdRef.current !== targetSid || sessionEpochRef.current !== epoch) return;
      setOptimisticRun(
        makeOptimisticRun({
          runId: res.run_id,
          sessionId: targetSid,
          threadId: sessionState?.session.thread_id ?? null,
          parentRunId: runId,
          question: `${actionLabel}（来源 ${runId.slice(0, 12)}）`,
        }),
      );
      attachRunStream(targetSid, res.run_id);
      safeRefreshSession(targetSid);
    } catch (err) {
      if (activeSessionIdRef.current === targetSid) {
        setErrorBanner(err instanceof Error ? err.message : `发起${actionLabel}失败`);
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleToggleDatasetSelection = (datasetId: string) => {
    setSelectedDatasetIds((prev) => {
      if (prev.includes(datasetId)) {
        return prev.filter((id) => id !== datasetId);
      }
      if (prev.length >= 2) return prev;
      return [...prev, datasetId];
    });
  };

  const commitTopTitle = async () => {
    setEditingTopTitle(false);
    const trimmed = topTitleDraft.trim();
    if (!trimmed || !sessionId || trimmed === currentSessionTitle) return;
    await handleRenameSession(sessionId, trimmed);
  };

  const datasets = sessionState?.datasets ?? [];
  const pendingInterrupt = sessionState?.pending_interrupt ?? null;

  return (
    <div className="dp-app">
      <input
        ref={quickUploadRef}
        type="file"
        accept=".csv,.xlsx"
        style={{ display: 'none' }}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) {
            const isExcel = /\.xlsx$/i.test(file.name);
            void handleUploadFile(file, {
              parser_profile_id: isExcel ? 'xlsx_ooxml_v1' : 'csv_auto_v1',
            });
          }
          e.target.value = '';
        }}
      />

      <Sidebar
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        sessions={sessions}
        activeSessionId={sessionId}
        runningSessionId={activeRunSessionId}
        deletingSessionId={deletingSessionId}
        health={health}
        ragDocCount={ragDocCount}
        onSelectSession={(id) => void handleSelectSession(id)}
        onCreateSession={() => void handleCreateSession()}
        onRenameSession={handleRenameSession}
        onDeleteSession={(id) => void handleDeleteSession(id)}
        busy={submitting}
      />

      <div className="dp-workspace">
        <main className="dp-main">
          {/* Minimal Apple Top Bar */}
          <header className="dp-topbar">
            <div className="dp-topbar-inner">
              <div className="dp-topbar-title-wrap">
                {editingTopTitle ? (
                  <input
                    ref={topTitleInputRef}
                    className="dp-topbar-title-input"
                    value={topTitleDraft}
                    maxLength={80}
                    onChange={(e) => setTopTitleDraft(e.target.value)}
                    onBlur={() => void commitTopTitle()}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault();
                        void commitTopTitle();
                      } else if (e.key === 'Escape') {
                        setEditingTopTitle(false);
                      }
                    }}
                    aria-label="编辑当前会话名称"
                  />
                ) : (
                  <button
                    type="button"
                    className="dp-topbar-title-btn"
                    onClick={() => {
                      setTopTitleDraft(currentSessionTitle);
                      setEditingTopTitle(true);
                    }}
                    title="点击重命名当前会话"
                  >
                    <h1 className="dp-topbar-title">{currentSessionTitle}</h1>
                    <Pencil size={14} color="var(--dp-muted)" />
                  </button>
                )}
              </div>

              <div className="dp-topbar-actions">
                <button
                  type="button"
                  className={`dp-pill-btn ${rightDrawer.kind === 'metrics' ? 'is-active' : ''}`}
                  onClick={() =>
                    setRightDrawer((prev) =>
                      prev.kind === 'metrics' ? { kind: 'none' } : { kind: 'metrics' },
                    )
                  }
                >
                  <BookOpen size={14} />
                  <span>
                    业务口径{(sessionState?.metrics?.length ?? 0) > 0 ? ` (${sessionState?.metrics?.length})` : ''}
                  </span>
                </button>
                <button
                  type="button"
                  className={`dp-pill-btn ${rightDrawer.kind === 'data' ? 'is-active' : ''}`}
                  onClick={() =>
                    setRightDrawer((prev) =>
                      prev.kind === 'data'
                        ? { kind: 'none' }
                        : { kind: 'data', tab: datasets.length > 0 ? 'datasets' : 'scenarios' },
                    )
                  }
                >
                  <Database size={14} />
                  <span>{datasets.length} 个数据集</span>
                </button>
              </div>
            </div>
          </header>

          {/* Scrollable Conversational Timeline */}
          <div className="dp-scroll">
            <div className="dp-timeline">
              {errorBanner && (
                <div className="dp-banner is-error" role="alert">
                  <span>{errorBanner}</span>
                  <button
                    type="button"
                    className="dp-icon-btn"
                    onClick={() => setErrorBanner(null)}
                    aria-label="关闭错误提示"
                  >
                    <X size={15} />
                  </button>
                </div>
              )}

              {noticeBanner && (
                <div className="dp-banner is-info" role="status">
                  <span>{noticeBanner}</span>
                  <button
                    type="button"
                    className="dp-icon-btn"
                    onClick={() => setNoticeBanner(null)}
                    aria-label="关闭提示"
                  >
                    <X size={15} />
                  </button>
                </div>
              )}

              {orderedRuns.length === 0 && !pendingInterrupt ? (
                <WelcomeView
                  scenarios={scenarios}
                  busy={isBusy}
                  onSelectScenario={(sc) => void handleLoadScenario(sc)}
                  onOpenUpload={() => quickUploadRef.current?.click()}
                />
              ) : (
                orderedRuns.map((runSummary, idx) => {
                  const isLive = isCurrentSessionRunning && activeRunId === runSummary.run_id;
                  const isLatest = idx === orderedRuns.length - 1;
                  const askedQuestions = isLatest
                    ? orderedRuns.map((item) => item.question ?? '').filter(Boolean)
                    : [];
                  return (
                    <ReportCard
                      key={runSummary.run_id}
                      sessionId={sessionId}
                      datasets={datasets}
                      summary={runSummary}
                      detail={runDetails[runSummary.run_id] ?? null}
                      liveEvents={isLive ? liveEvents : []}
                      isLiveRunning={isLive}
                      isLatest={isLatest}
                      defaultUnitScale={workspacePrefs.default_unit_scale}
                      askedQuestions={askedQuestions}
                      selectedEvidenceRunId={
                        rightDrawer.kind === 'evidence' ? evidenceCtx?.runId ?? null : null
                      }
                      selectedEvidenceRowIndex={
                        rightDrawer.kind === 'evidence' ? evidenceCtx?.rowIndex ?? null : null
                      }
                      selectedEvidencePage={
                        rightDrawer.kind === 'evidence' ? evidenceCtx?.page ?? null : null
                      }
                      returnFocusTarget={returnFocusTarget}
                      onClearReturnFocus={() => setReturnFocusTarget(null)}
                      busy={isBusy}
                      onViewStructure={() => setRightDrawer({ kind: 'data', tab: 'datasets' })}
                      onQuickAsk={(q) => void handleSubmitRun(q)}
                      onAuthorizePythonRun={(q) => void handleSubmitRun(q, { authorizePython: true })}
                      onReplay={(rid, actionLabel) => void handleReplay(rid, actionLabel)}
                      onInspectRow={(params) => void handleInspectRow(params)}
                      onFollowupRow={(params) => void handleFollowupRow(params)}
                    />
                  );
                })
              )}

              {pendingInterrupt && (
                <ClarificationCard
                  key={`${sessionId}:${pendingInterrupt.interrupt_id}`}
                  pending={pendingInterrupt}
                  busy={isBusy}
                  onResume={handleResumeClarification}
                  onCancel={handleCancelClarification}
                />
              )}

              <div ref={scrollBottomRef} />
            </div>
          </div>

          {/* Sticky Floating Composer Dock */}
          <Composer
            datasets={datasets}
            selectedDatasetIds={selectedDatasetIds}
            question={question}
            ragEnabled={ragEnabled}
            ragAvailable={Boolean(health?.rag_available)}
            authorizePython={authorizePython}
            running={isCurrentSessionRunning}
            submitting={submitting}
            canceling={isCurrentRunCanceling}
            hasPendingInterrupt={Boolean(pendingInterrupt)}
            onChangeQuestion={setQuestion}
            onToggleRag={() => setRagEnabled((v) => !v)}
            onToggleAuthorizePython={setAuthorizePython}
            onRemoveDatasetSelection={(id) =>
              setSelectedDatasetIds((prev) => prev.filter((item) => item !== id))
            }
            onClickDatasetChip={() => setRightDrawer({ kind: 'data', tab: 'datasets' })}
            onClickUpload={() => quickUploadRef.current?.click()}
            onClickScenarios={() => setRightDrawer({ kind: 'data', tab: 'scenarios' })}
            onSubmit={() => void handleSubmitRun()}
            onCancelRun={() => void handleCancelRun()}
          />
        </main>

        {/* Right Floating Slide-Over Drawer (On Demand Only) */}
        {rightDrawer.kind === 'evidence' && evidenceCtx && (
          <EvidenceDrawer
            context={evidenceCtx}
            columnLabels={buildColumnLabelMap(
              datasets,
              runDetails[evidenceCtx.runId]?.column_labels,
            )}
            busy={isBusy}
            onClose={() => setRightDrawer({ kind: 'none' })}
            onReturnToRow={() => {
              const target = evidenceCtx;
              setRightDrawer({ kind: 'none' });
              setReturnFocusTarget({
                runId: target.runId,
                page: target.page,
                rowIndex: target.rowIndex,
                nonce: Date.now(),
              });
            }}
            onFollowupRow={() => {
              const target = evidenceCtx;
              setRightDrawer({ kind: 'none' });
              void handleFollowupRow({
                runId: target.runId,
                artifactId: target.artifactId,
                rowKey: target.rowKey,
                rowKeyToken: target.rowKeyToken,
                rowLabel: target.rowLabel,
              });
            }}
          />
        )}

        {rightDrawer.kind === 'data' && (
          <DataDrawer
            key={rightDrawer.tab}
            initialTab={rightDrawer.tab}
            datasets={datasets}
            selectedDatasetIds={selectedDatasetIds}
            scenarios={scenarios}
            llmInfo={health?.llm ?? null}
            uploading={uploading}
            profilingId={profilingId}
            dataError={dataError}
            busy={isBusy}
            onClose={() => setRightDrawer({ kind: 'none' })}
            onToggleSelectDataset={handleToggleDatasetSelection}
            onUploadFile={handleUploadFile}
            onProfileDataset={handleProfileDataset}
            onOpenPreviewDataset={(ds) => {
              if (sessionId) {
                setPreviewDatasetTarget({ sessionId, dataset: ds });
              }
            }}
            onDeleteDataset={handleDeleteDataset}
            onLoadScenario={handleLoadScenario}
          />
        )}

        {rightDrawer.kind === 'metrics' && (
          <MetricsDrawer
            sessionId={sessionId}
            metrics={sessionState?.metrics ?? []}
            presets={semanticPresets}
            preferences={workspacePrefs}
            saving={metricsSaving}
            error={metricsError}
            busy={isBusy}
            onClose={() => setRightDrawer({ kind: 'none' })}
            onSavePreferences={async (body: WorkspacePreferencesInput) => {
              setMetricsSaving(true);
              setMetricsError(null);
              try {
                const { preferences } = await updateWorkspacePreferences(body);
                setWorkspacePrefs(preferences);
                setNoticeBanner('已保存跨会话分析偏好，后续新建与当前会话均将生效');
              } catch (err) {
                setMetricsError(err instanceof Error ? err.message : '保存分析偏好失败');
              } finally {
                setMetricsSaving(false);
              }
            }}
            onUpsertMetric={async (metricId, body: MetricDefinitionInput) => {
              if (!sessionId) return;
              setMetricsSaving(true);
              setMetricsError(null);
              try {
                const { metric } = await upsertSessionMetric(sessionId, metricId, body);
                setSessionState((prev) => {
                  if (!prev) return prev;
                  const existing = (prev.metrics ?? []).filter((m: MetricDefinition) => m.metric_id !== metric.metric_id);
                  return { ...prev, metrics: [metric, ...existing] };
                });
              } catch (err) {
                setMetricsError(err instanceof Error ? err.message : '保存指标口径失败');
              } finally {
                setMetricsSaving(false);
              }
            }}
            onDeleteMetric={async (metricId) => {
              if (!sessionId) return;
              setMetricsSaving(true);
              setMetricsError(null);
              try {
                await deleteSessionMetric(sessionId, metricId);
                setSessionState((prev) =>
                  prev
                    ? { ...prev, metrics: (prev.metrics ?? []).filter((m) => m.metric_id !== metricId) }
                    : prev,
                );
              } catch (err) {
                setMetricsError(err instanceof Error ? err.message : '删除指标口径失败');
              } finally {
                setMetricsSaving(false);
              }
            }}
            onApplyPreset={async (packId) => {
              if (!sessionId) return;
              setMetricsSaving(true);
              setMetricsError(null);
              try {
                const res = await applySessionMetricPreset(sessionId, packId);
                setSessionState((prev) => (prev ? { ...prev, metrics: res.metrics } : prev));
                setNoticeBanner(`已导入 ${res.applied_count} 条预设业务口径，后续分析将自动遵循`);
              } catch (err) {
                setMetricsError(err instanceof Error ? err.message : '导入预设口径失败');
              } finally {
                setMetricsSaving(false);
              }
            }}
          />
        )}
      </div>

      {previewDatasetTarget && previewDatasetTarget.sessionId === sessionId && (
        <ImportPreviewModal
          key={`${previewDatasetTarget.sessionId}:${previewDatasetTarget.dataset.dataset_id}:${previewDatasetTarget.dataset.version}`}
          sessionId={previewDatasetTarget.sessionId}
          dataset={
            datasets.find((d) => d.dataset_id === previewDatasetTarget.dataset.dataset_id) ??
            previewDatasetTarget.dataset
          }
          busy={isBusy}
          onClose={() => setPreviewDatasetTarget(null)}
          onPreview={handlePreviewDataset}
          onApply={handleApplyDatasetOptions}
        />
      )}
    </div>
  );
}
