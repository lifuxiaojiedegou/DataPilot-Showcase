import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  FileSpreadsheet,
  FolderPlus,
  Play,
  Plus,
  ShieldAlert,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  ApiError,
  cancelClarification,
  cancelRun,
  createSession,
  deleteDataset,
  deleteSession,
  fetchHealth,
  getRunDetail,
  getSessionState,
  listScenarios,
  listSessions,
  loadScenario,
  profileDataset,
  replayRun,
  resumeClarification,
  submitRowFollowup,
  submitRun,
  subscribeRunEvents,
  uploadDataset,
} from './api';
import ReportView from './components/ReportView';
import type {
  DatasetView,
  HealthStatus,
  ProfileOut,
  RunDetailResponse,
  RunEventRecord,
  ScenarioView,
  SessionInfo,
  SessionStateResponse,
} from './types';

type PageView = 'work' | 'cases' | 'history' | 'settings';

const STAGE_STEPS = [
  { key: 'PROFILE', label: '探查输入', nodes: ['PROFILE'] },
  { key: 'PLAN', label: '计划与口径校验', nodes: ['PLAN', 'CLARIFY', 'CODEGEN'] },
  { key: 'EXEC', label: '隔离沙箱执行', nodes: ['DSL_RUN', 'SANDBOX_RUN', 'SELF_HEAL', 'FOLLOWUP'] },
  { key: 'VERIFY', label: '审计与发布', nodes: ['VERIFY', 'SYNTHESIZE'] },
] as const;

function computeStageState(
  events: RunEventRecord[],
  nodes: readonly string[],
): 'wait' | 'active' | 'done' | 'failed' {
  const relevant = events.filter((e) => e.state && nodes.includes(e.state));
  if (!relevant.length) return 'wait';
  const latest = relevant[relevant.length - 1];
  if (latest.status === 'failed' || latest.status === 'FAILED' || latest.status === 'CANCELLED') {
    return 'failed';
  }
  if (
    latest.event_type === 'exit' ||
    latest.event_type === 'terminal' ||
    latest.status === 'completed' ||
    latest.status === 'SUCCEEDED'
  ) {
    return 'done';
  }
  return 'active';
}

function nextSessionTitle(list: SessionInfo[]): string {
  let maxNum = 0;
  for (const s of list) {
    const match = /^会话\s+(\d+)$/.exec((s.title ?? '').trim());
    if (match) {
      const n = Number(match[1]);
      if (Number.isFinite(n) && n > maxNum) maxNum = n;
    }
  }
  return `会话 ${Math.max(maxNum, list.length) + 1}`;
}

function statusBadge(status: string, outcomeKind: string | null): { label: string; kind: string } {
  if (outcomeKind === 'clarification') return { label: '等待澄清', kind: 'warn' };
  if (status === 'SUCCEEDED') return { label: '已完成', kind: 'good' };
  if (status === 'RUNNING') return { label: '运行中', kind: 'progress' };
  if (status === 'CANCELLED') return { label: '已取消', kind: 'warn' };
  if (status === 'INTERRUPTED') return { label: '已中断', kind: 'warn' };
  return { label: '失败', kind: 'bad' };
}

export default function App() {
  const [page, setPage] = useState<PageView>('work');
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [sessions, setSessions] = useState<SessionInfo[]>([]);
  const [sessionId, setSessionId] = useState<string>('');
  const [sessionState, setSessionState] = useState<SessionStateResponse | null>(null);
  const [scenarios, setScenarios] = useState<ScenarioView[]>([]);

  const [selectedDatasetIds, setSelectedDatasetIds] = useState<string[]>([]);
  const [question, setQuestion] = useState<string>('');
  const [authorizePython, setAuthorizePython] = useState<boolean>(false);
  const [ragEnabled, setRagEnabled] = useState<boolean>(false);

  const [dataDrawerOpen, setDataDrawerOpen] = useState<boolean>(false);
  const [uploadParserProfile, setUploadParserProfile] = useState<string>('csv_utf8_v1');
  const [uploadSheet, setUploadSheet] = useState<string>('');
  const [uploading, setUploading] = useState<boolean>(false);
  const [dataError, setDataError] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [viewingProfile, setViewingProfile] = useState<{ dataset: DatasetView; profile: ProfileOut } | null>(null);
  const [profilingId, setProfilingId] = useState<string | null>(null);

  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [liveEvents, setLiveEvents] = useState<RunEventRecord[]>([]);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [canceling, setCanceling] = useState<boolean>(false);
  const [deletingSession, setDeletingSession] = useState<boolean>(false);
  const [viewingRun, setViewingRun] = useState<RunDetailResponse | null>(null);

  const [selectedClarifyOption, setSelectedClarifyOption] = useState<string>('');
  const [customClarifyText, setCustomClarifyText] = useState<string>('');
  const [liveNotice, setLiveNotice] = useState<string>('');

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const unsubscribeRef = useRef<(() => void) | null>(null);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
    } catch {
      // ignore initial boot error
    }
  }, []);

  const refreshSession = useCallback(async (sid: string) => {
    if (!sid) return;
    const state = await getSessionState(sid);
    setSessionState(state);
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
    if (state.pending_interrupt?.options.length) {
      setSelectedClarifyOption((prev) => prev || state.pending_interrupt!.options[0].id);
    }
  }, []);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [h, sc, sessRes] = await Promise.all([fetchHealth(), listScenarios(), listSessions()]);
        if (!active) return;
        setHealth(h);
        setRagEnabled(h.rag_enabled_default);
        setScenarios(sc.scenarios);
        let list = sessRes.sessions;
        if (list.length === 0) {
          const created = await createSession('会话 1');
          list = [created];
        }
        setSessions(list);
        const initialId = list[0].session_id;
        setSessionId(initialId);
        await refreshSession(initialId);
      } catch (err: unknown) {
        if (active) {
          setFormError(err instanceof Error ? err.message : '无法连接到本地后端服务');
        }
      }
    })();
    return () => {
      active = false;
      unsubscribeRef.current?.();
    };
  }, [refreshSession]);

  const attachRunStream = useCallback(
    (sid: string, runId: string, afterSeq = 0) => {
      unsubscribeRef.current?.();
      setActiveRunId(runId);
      setStreamError(null);
      if (afterSeq === 0) setLiveEvents([]);
      setCanceling(false);

      unsubscribeRef.current = subscribeRunEvents(sid, runId, afterSeq, {
        onEvent: (evt) => {
          setLiveEvents((prev) => (prev.some((p) => p.event_seq === evt.event_seq) ? prev : [...prev, evt]));
        },
        onError: (msg) => {
          setStreamError(msg);
          void getRunDetail(sid, runId)
            .then((detail) => {
              if (detail.status !== 'RUNNING') {
                setActiveRunId(null);
                setCanceling(false);
                setViewingRun(detail);
                void Promise.all([refreshSession(sid), refreshHealth()]);
              }
            })
            .catch(() => {
              setActiveRunId(null);
              setCanceling(false);
            });
        },
        onDone: () => {
          setActiveRunId(null);
          setCanceling(false);
          void Promise.all([
            getRunDetail(sid, runId).then((detail) => setViewingRun(detail)),
            refreshSession(sid),
            refreshHealth(),
          ]);
          setLiveNotice(`运行 ${runId} 已更新至终态。`);
        },
      });
    },
    [refreshHealth, refreshSession],
  );

  const handleSwitchSession = async (nextId: string) => {
    setAuthorizePython(false);
    if (nextId === '__new__') {
      const created = await createSession(nextSessionTitle(sessions));
      setSessions((prev) => [...prev, created]);
      setSessionId(created.session_id);
      setViewingRun(null);
      setViewingProfile(null);
      setLiveEvents([]);
      setActiveRunId(null);
      unsubscribeRef.current?.();
      await refreshSession(created.session_id);
      return;
    }
    setSessionId(nextId);
    setViewingRun(null);
    setViewingProfile(null);
    setLiveEvents([]);
    setActiveRunId(null);
    unsubscribeRef.current?.();
    await refreshSession(nextId);
  };

  const handleDeleteSession = async () => {
    if (!sessionId || isBusy || deletingSession) return;
    const currentIndex = sessions.findIndex((s) => s.session_id === sessionId);
    const currentTitle = sessions[currentIndex]?.title || sessionId;
    if (!window.confirm(`确定删除「${currentTitle}」及其全部数据集与运行记录吗？此操作不可撤销。`)) {
      return;
    }
    setDeletingSession(true);
    setFormError(null);
    setDataError(null);
    try {
      await deleteSession(sessionId);
      unsubscribeRef.current?.();
      setAuthorizePython(false);
      setViewingRun(null);
      setViewingProfile(null);
      setLiveEvents([]);
      setActiveRunId(null);
      const remaining = sessions.filter((s) => s.session_id !== sessionId);
      if (remaining.length === 0) {
        const created = await createSession('会话 1');
        setSessions([created]);
        setSessionId(created.session_id);
        await refreshSession(created.session_id);
      } else {
        const nextIndex = Math.min(Math.max(currentIndex, 0), remaining.length - 1);
        const nextId = remaining[nextIndex].session_id;
        setSessions(remaining);
        setSessionId(nextId);
        await refreshSession(nextId);
      }
      setLiveNotice(`已删除「${currentTitle}」。`);
    } catch (err: unknown) {
      setFormError(err instanceof Error ? err.message : '删除会话失败');
    } finally {
      setDeletingSession(false);
    }
  };

  const handleLoadScenario = async (scenario: ScenarioView) => {
    if (!sessionId) return;
    setFormError(null);
    setDataError(null);
    try {
      const loaded = await loadScenario(sessionId, scenario.id);
      await refreshSession(sessionId);
      setSelectedDatasetIds(loaded.datasets.map((d) => d.dataset_id).slice(0, 2));
      setQuestion(loaded.question);
      setAuthorizePython(false);
      setPage('work');
      setLiveNotice(
        scenario.requires_python_approval
          ? `已载入场景「${scenario.title}」，运行前请手动勾选单次 Python 沙箱授权。`
          : `已载入场景「${scenario.title}」。`,
      );
    } catch (err: unknown) {
      setDataError(err instanceof Error ? err.message : '载入场景失败');
    }
  };

  const handleUploadFiles = async (files: FileList | null) => {
    if (!files || !files.length || !sessionId) return;
    setDataError(null);
    setUploading(true);
    try {
      const uploadedIds: string[] = [];
      for (const file of Array.from(files).slice(0, 2)) {
        const isXlsx = file.name.toLowerCase().endsWith('.xlsx');
        const profile = isXlsx ? 'xlsx_ooxml_v1' : uploadParserProfile;
        const view = await uploadDataset(sessionId, file, {
          parser_profile_id: profile,
          sheet: isXlsx && uploadSheet.trim() ? uploadSheet.trim() : undefined,
        });
        uploadedIds.push(view.dataset_id);
      }
      await refreshSession(sessionId);
      if (uploadedIds.length) {
        setSelectedDatasetIds((prev) => {
          const merged = [...uploadedIds, ...prev.filter((id) => !uploadedIds.includes(id))];
          return merged.slice(0, 2);
        });
      }
      setLiveNotice('数据集上传成功。');
    } catch (err: unknown) {
      setDataError(err instanceof Error ? err.message : '上传文件失败');
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleProfileDataset = async (datasetId: string) => {
    if (!sessionId) return;
    setDataError(null);
    setProfilingId(datasetId);
    try {
      const res = await profileDataset(sessionId, datasetId);
      setViewingProfile(res);
      await refreshSession(sessionId);
    } catch (err: unknown) {
      setDataError(err instanceof Error ? err.message : '探查数据结构失败');
    } finally {
      setProfilingId(null);
    }
  };

  const handleDeleteDataset = async (datasetId: string) => {
    if (!sessionId) return;
    setDataError(null);
    try {
      await deleteDataset(sessionId, datasetId);
      if (viewingProfile?.dataset.dataset_id === datasetId) {
        setViewingProfile(null);
      }
      await refreshSession(sessionId);
    } catch (err: unknown) {
      setDataError(err instanceof Error ? err.message : '删除数据集失败');
    }
  };

  const handleToggleDataset = (datasetId: string) => {
    setSelectedDatasetIds((prev) => {
      if (prev.includes(datasetId)) return prev.filter((id) => id !== datasetId);
      if (prev.length >= 2) {
        setDataError('单次分析最多选择 2 份数据集，请先取消一份。');
        return prev;
      }
      setDataError(null);
      return [...prev, datasetId];
    });
  };

  const handleSubmitRun = async () => {
    if (!sessionId) return;
    setFormError(null);
    if (!selectedDatasetIds.length) {
      setFormError('请先导入 CSV/Excel 或载入一份示例数据。');
      return;
    }
    if (!question.trim()) {
      setFormError('请输入需要分析的问题。');
      return;
    }
    setSubmitting(true);
    const usePythonApproval = authorizePython;
    try {
      const res = await submitRun(sessionId, {
        question: question.trim(),
        dataset_ids: selectedDatasetIds,
        thread_id: sessionState?.session.thread_id,
        authorize_python: usePythonApproval,
        rag_enabled: ragEnabled,
      });
      if (usePythonApproval) {
        setAuthorizePython(false);
      }
      attachRunStream(sessionId, res.run_id, 0);
    } catch (err: unknown) {
      if (err instanceof ApiError && err.code === 'EXECUTION_SLOT_BUSY') {
        setFormError('本地执行槽正忙（已有 Web、MCP 或澄清恢复任务运行中），输入已保留，请稍后重试。');
      } else if (err instanceof ApiError && err.code === 'PENDING_CLARIFICATION') {
        setFormError('当前会话存在待答复的口径澄清，请先确认选项或取消澄清后再提新问题。');
      } else {
        setFormError(err instanceof Error ? err.message : '提交分析失败');
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancelActiveRun = async () => {
    if (!sessionId || !activeRunId) return;
    setCanceling(true);
    try {
      await cancelRun(sessionId, activeRunId);
      setLiveNotice('已发送取消请求，正在等待容器清理与终态确认。');
    } catch (err: unknown) {
      setStreamError(err instanceof Error ? err.message : '取消运行失败');
      setCanceling(false);
    }
  };

  const handleResumeClarification = async () => {
    if (!sessionId || !sessionState?.pending_interrupt) return;
    const pending = sessionState.pending_interrupt;
    setFormError(null);
    setSubmitting(true);
    try {
      const body = pending.options.length
        ? { interrupt_id: pending.interrupt_id, selected_option: selectedClarifyOption }
        : {
            interrupt_id: pending.interrupt_id,
            clarifications: Object.fromEntries(
              pending.clarification_fields.map((f) => [f, customClarifyText.trim() || 'confirmed']),
            ),
          };
      const res = await resumeClarification(sessionId, pending.thread_id, body);
      attachRunStream(sessionId, res.run_id, 0);
    } catch (err: unknown) {
      setFormError(err instanceof Error ? err.message : '恢复澄清失败');
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancelClarification = async () => {
    if (!sessionId || !sessionState?.pending_interrupt) return;
    try {
      await cancelClarification(
        sessionId,
        sessionState.pending_interrupt.thread_id,
        sessionState.pending_interrupt.interrupt_id,
      );
      await refreshSession(sessionId);
      setLiveNotice('已取消待答澄清，可继续提交新问题。');
    } catch (err: unknown) {
      setFormError(err instanceof Error ? err.message : '取消澄清失败');
    }
  };

  const handleViewRun = async (runId: string) => {
    if (!sessionId) return;
    try {
      const detail = await getRunDetail(sessionId, runId);
      setViewingRun(detail);
      setPage('work');
    } catch (err: unknown) {
      setFormError(err instanceof Error ? err.message : '读取运行详情失败');
    }
  };

  const handleReplay = async (runId: string) => {
    if (!sessionId) return;
    setFormError(null);
    try {
      const res = await replayRun(sessionId, runId);
      attachRunStream(sessionId, res.run_id, 0);
    } catch (err: unknown) {
      setFormError(err instanceof Error ? err.message : '重放运行失败');
    }
  };

  const handleRowFollowup = async (params: {
    runId: string;
    artifactId: string;
    rowKey: string | unknown[];
    rowKeyToken?: string;
    label: string;
  }) => {
    if (!sessionId) return;
    setFormError(null);
    try {
      const res = await submitRowFollowup(sessionId, {
        thread_id: sessionState?.session.thread_id,
        run_id: params.runId,
        artifact_id: params.artifactId,
        ...(params.rowKeyToken ? { row_key_json: params.rowKeyToken } : { row_key: params.rowKey }),
        question: `「${params.label}」这一行是如何计算出来的？请给出已核验证据。`,
      });
      attachRunStream(sessionId, res.run_id, 0);
    } catch (err: unknown) {
      setFormError(err instanceof Error ? err.message : '行级追问提交失败');
    }
  };

  const quickScenarios = useMemo(() => scenarios.slice(0, 4), [scenarios]);
  const isBusy = Boolean(activeRunId) || submitting;
  const pendingInterrupt = sessionState?.pending_interrupt ?? null;

  return (
    <div className="ar-shell">
      <header className="ar-top">
        <div className="ar-top-inner">
          <div className="ar-brand">
            <span className="ar-mark" aria-hidden="true" />
            Agent Research
          </div>
          <nav className="ar-nav" aria-label="工作台导航">
            <button
              type="button"
              aria-current={page === 'work' ? 'page' : undefined}
              onClick={() => setPage('work')}
            >
              工作台
            </button>
            <button
              type="button"
              aria-current={page === 'cases' ? 'page' : undefined}
              onClick={() => setPage('cases')}
            >
              场景库
            </button>
            <button
              type="button"
              aria-current={page === 'history' ? 'page' : undefined}
              onClick={() => setPage('history')}
            >
              运行记录
            </button>
          </nav>
          <button
            type="button"
            className="ar-link ar-settings"
            aria-current={page === 'settings' ? 'page' : undefined}
            onClick={() => setPage('settings')}
          >
            词典与接入
          </button>
        </div>
      </header>

      <main className="ar-main">
        {page === 'work' && (
          <section aria-labelledby="ar-work-title">
            <div className="ar-lead ar-work-lead">
              <svg
                className="ar-orbits"
                viewBox="0 0 1440 200"
                preserveAspectRatio="none"
                aria-hidden="true"
              >
                <path
                  d="M -60 190 Q 420 20 980 120 T 1520 35"
                  fill="none"
                  stroke="#d5cff2"
                  strokeWidth="1.2"
                />
                <path
                  d="M -40 120 Q 520 210 1080 55 T 1500 165"
                  fill="none"
                  stroke="#dcd7f6"
                  strokeWidth="1"
                />
              </svg>
              <div className="ar-work-title">
                <p className="ar-eyebrow">M4 分析工作台</p>
                <h2 id="ar-work-title">分析工作台</h2>
                <p className="ar-sub">导入数据、运行受审分析，并逐项核对每条结论的来源证据。</p>
              </div>
              <div className="ar-session-bar">
                <div className="ar-session-controls">
                  <label htmlFor="ar-session" className="ar-session-prefix">
                    当前会话：
                  </label>
                  <div className="ar-session-select-wrap">
                    <select
                      id="ar-session"
                      className="ar-select"
                      value={sessionId}
                      onChange={(e) => void handleSwitchSession(e.target.value)}
                    >
                      {sessions.map((s) => (
                        <option key={s.session_id} value={s.session_id}>
                          {s.title || s.session_id}
                        </option>
                      ))}
                      <option value="__new__">+ 新建会话</option>
                    </select>
                  </div>
                </div>
                <button
                  type="button"
                  className="ar-button"
                  disabled={deletingSession}
                  onClick={() => void handleSwitchSession('__new__')}
                >
                  <Plus size={14} aria-hidden="true" />
                  新建会话
                </button>
                <button
                  type="button"
                  className="ar-button ar-danger"
                  disabled={isBusy || deletingSession || !sessionId}
                  onClick={() => void handleDeleteSession()}
                >
                  <Trash2 size={14} aria-hidden="true" />
                  {deletingSession ? '删除中…' : '删除会话'}
                </button>
              </div>
            </div>

            <div className="ar-container ar-stack">
              <section className="ar-paper" aria-labelledby="ar-data-title">
                <div className="ar-setup-grid">
                  <div className="ar-setup-data">
                    <div className="ar-row ar-between">
                      <h3 id="ar-data-title">数据集（单次最多 2 份）</h3>
                      <button
                        type="button"
                        className="ar-link"
                        aria-expanded={dataDrawerOpen}
                        onClick={() => setDataDrawerOpen((v) => !v)}
                      >
                        {dataDrawerOpen ? '收起管理' : '导入与管理'}
                      </button>
                    </div>

                    {sessionState && sessionState.datasets.length === 0 ? (
                      <div className="ar-import">
                        <button
                          type="button"
                          className="ar-button"
                          onClick={() => fileInputRef.current?.click()}
                        >
                          <Upload size={14} aria-hidden="true" />
                          选择 CSV 或 Excel
                        </button>
                        {scenarios[0] && (
                          <button
                            type="button"
                            className="ar-button"
                            onClick={() => void handleLoadScenario(scenarios[0])}
                          >
                            <FileSpreadsheet size={14} aria-hidden="true" />
                            试用订单示例
                          </button>
                        )}
                        <span className="ar-caption">单文件 ≤ 64 MiB，单次最多选两份。</span>
                      </div>
                    ) : (
                      <div className="ar-data-list">
                        {sessionState?.datasets.map((ds) => {
                          const selected = selectedDatasetIds.includes(ds.dataset_id);
                          return (
                            <div key={ds.dataset_id} className="ar-file" data-selected={selected}>
                              <input
                                type="checkbox"
                                checked={selected}
                                aria-label={`选中数据集 ${ds.original_name}`}
                                onChange={() => handleToggleDataset(ds.dataset_id)}
                              />
                              <span
                                className="ar-identifier"
                                title={`${ds.original_name} (v${ds.version})`}
                              >
                                {ds.original_name} (v{ds.version})
                              </span>
                              <button
                                type="button"
                                className="ar-link"
                                disabled={profilingId === ds.dataset_id || isBusy}
                                onClick={() => void handleProfileDataset(ds.dataset_id)}
                              >
                                {profilingId === ds.dataset_id ? '探查中…' : '查看结构'}
                              </button>
                              <button
                                type="button"
                                className="ar-link"
                                aria-label={`删除 ${ds.original_name}`}
                                onClick={() => void handleDeleteDataset(ds.dataset_id)}
                              >
                                <Trash2 size={13} aria-hidden="true" />
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    )}

                    <input
                      ref={fileInputRef}
                      type="file"
                      accept=".csv,.xlsx"
                      multiple
                      hidden
                      onChange={(e) => void handleUploadFiles(e.target.files)}
                    />
                  </div>

                  <div className="ar-composer" role="group" aria-labelledby="ar-question-label">
                    <div className="ar-row ar-between">
                      <label htmlFor="ar-question" id="ar-question-label">
                        <strong>分析问题</strong>
                      </label>
                      <label className="ar-caption" style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}>
                        <input
                          type="checkbox"
                          checked={authorizePython}
                          onChange={(e) => setAuthorizePython(e.target.checked)}
                        />
                        显式授权单次 Python 沙箱（路径 B）
                      </label>
                    </div>
                    <div className="ar-query-row">
                      <textarea
                        id="ar-question"
                        rows={2}
                        maxLength={1000}
                        value={question}
                        onChange={(e) => setQuestion(e.target.value)}
                        onKeyDown={(e) => {
                          if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !isBusy) {
                            e.preventDefault();
                            void handleSubmitRun();
                          }
                        }}
                        placeholder="例如：按品类统计 2025 年第四季度未退款明细的行数和金额合计（元）。"
                      />
                      <button
                        type="button"
                        className="ar-button ar-primary"
                        disabled={isBusy}
                        aria-keyshortcuts="Control+Enter Meta+Enter"
                        onClick={() => void handleSubmitRun()}
                      >
                        <Play size={15} aria-hidden="true" />
                        {submitting ? '提交中…' : activeRunId ? '运行中…' : '运行分析'}
                      </button>
                    </div>

                    {formError && (
                      <div className="ar-inline-error" role="alert">
                        {formError}
                      </div>
                    )}

                    <div className="ar-suggestions" aria-label="快捷示例场景">
                      {quickScenarios.map((sc) => (
                        <button
                          key={sc.id}
                          type="button"
                          className="ar-link"
                          onClick={() => void handleLoadScenario(sc)}
                        >
                          {sc.title}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {dataDrawerOpen && (
                  <div className="ar-drawer">
                    <div className="ar-row ar-between">
                      <h4>导入新文件与解析配置</h4>
                      <span className="ar-caption">CSV 支持 UTF-8 / GB18030，Excel 由容器解析工作表</span>
                    </div>
                    <div className="ar-row" style={{ marginTop: 8 }}>
                      <label className="ar-caption">
                        CSV 编码：
                        <select
                          className="ar-select"
                          style={{ marginLeft: 6 }}
                          value={uploadParserProfile}
                          onChange={(e) => setUploadParserProfile(e.target.value)}
                        >
                          <option value="csv_utf8_v1">UTF-8 (csv_utf8_v1)</option>
                          <option value="csv_gb18030_v1">GB18030 (csv_gb18030_v1)</option>
                          <option value="csv_auto_v1">自动检测 (csv_auto_v1)</option>
                        </select>
                      </label>
                      <label className="ar-caption">
                        Excel 工作表（可选）：
                        <input
                          type="text"
                          className="ar-input"
                          style={{ marginLeft: 6, width: 150 }}
                          placeholder="默认首个工作表"
                          value={uploadSheet}
                          onChange={(e) => setUploadSheet(e.target.value)}
                        />
                      </label>
                      <button
                        type="button"
                        className="ar-button"
                        disabled={uploading}
                        onClick={() => fileInputRef.current?.click()}
                      >
                        <FolderPlus size={14} aria-hidden="true" />
                        {uploading ? '上传中…' : '选择文件上传'}
                      </button>
                    </div>
                  </div>
                )}

                {dataError && (
                  <div className="ar-inline-error" role="alert">
                    {dataError}
                  </div>
                )}

                {viewingProfile && (
                  <div className="ar-drawer">
                    <div className="ar-row ar-between">
                      <h4>
                        数据结构 · {viewingProfile.dataset.original_name}（{viewingProfile.profile.row_count.toLocaleString('zh-CN')} 行）
                      </h4>
                      <button
                        type="button"
                        className="ar-link"
                        onClick={() => setViewingProfile(null)}
                      >
                        关闭
                      </button>
                    </div>
                    <div className="ar-table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th scope="col">列 ID</th>
                            <th scope="col">列名</th>
                            <th scope="col">推断类型</th>
                            <th scope="col" className="ar-numeric">
                              空值数
                            </th>
                          </tr>
                        </thead>
                        <tbody>
                          {viewingProfile.profile.columns.map((col) => (
                            <tr key={col.id}>
                              <td className="ar-identifier">{col.id}</td>
                              <td>{col.label}</td>
                              <td>{col.kind}</td>
                              <td className="ar-numeric">{col.null_count}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {sessionState &&
                  (sessionState.summary.last_basis_run_id ||
                    Object.keys(sessionState.summary.confirmed_clarifications).length > 0) && (
                    <div className="ar-drawer">
                      <div className="ar-row ar-between">
                        <h4>多轮口径记忆（仅保留指针与已确认口径，零原始行写入检查点）</h4>
                        <span className="ar-caption">
                          已登记指针 {sessionState.summary.published_artifacts.length} 项
                        </span>
                      </div>
                      <p className="ar-caption" style={{ marginTop: 4 }}>
                        {sessionState.summary.last_basis_run_id && (
                          <>
                            最近口径来源运行：
                            <span className="ar-identifier">{sessionState.summary.last_basis_run_id}</span>
                          </>
                        )}
                        {Object.keys(sessionState.summary.confirmed_clarifications).length > 0 && (
                          <>
                            {' · '}已确认澄清：
                            {Object.entries(sessionState.summary.confirmed_clarifications)
                              .map(([k, v]) => `${k}=${v}`)
                              .join('，')}
                          </>
                        )}
                      </p>
                    </div>
                  )}
              </section>

              <section className="ar-paper" aria-label="当前运行与结果">
                {activeRunId && (
                  <div>
                    <div className="ar-row ar-between">
                      <div>
                        <h3>
                          正在执行分析 <span className="ar-identifier">{activeRunId}</span>
                        </h3>
                        <p className="ar-caption">通过服务端 SSE 事件流按序号实时更新阶段状态。</p>
                      </div>
                      <button
                        type="button"
                        className="ar-button ar-danger"
                        disabled={canceling}
                        onClick={() => void handleCancelActiveRun()}
                      >
                        <Square size={13} aria-hidden="true" />
                        {canceling ? '正在取消并清理容器…' : '取消运行'}
                      </button>
                    </div>

                    <ol className="ar-runline">
                      {STAGE_STEPS.map((step) => {
                        const st = computeStageState(liveEvents, step.nodes);
                        const symbol = st === 'done' ? '✓' : st === 'active' ? '●' : st === 'failed' ? '✕' : '○';
                        const statusText =
                          st === 'done' ? '已完成' : st === 'active' ? '执行中' : st === 'failed' ? '已终止' : '等待中';
                        return (
                          <li key={step.key} data-state={st}>
                            <span aria-hidden="true">{symbol}</span>
                            <strong>{step.label}</strong>
                            <small>{statusText}</small>
                          </li>
                        );
                      })}
                    </ol>

                    {streamError && (
                      <div className="ar-alert" data-kind="warn" role="alert">
                        <strong>连接提示</strong>
                        <span>{streamError}</span>
                      </div>
                    )}
                  </div>
                )}

                {!activeRunId && pendingInterrupt && (
                  <div className="ar-alert" data-kind="warn" style={{ marginTop: 0 }}>
                    <div className="ar-row ar-between">
                      <strong>
                        <ShieldAlert size={15} aria-hidden="true" style={{ verticalAlign: '-2px', marginRight: 5 }} />
                        需要确认计算口径后继续（LangGraph interrupt 断点）
                      </strong>
                      <span className="ar-identifier">来源运行 {pendingInterrupt.source_run_id}</span>
                    </div>
                    <p>{pendingInterrupt.prompt_text}</p>

                    {pendingInterrupt.options.length > 0 ? (
                      <div className="ar-stack" style={{ gap: 8, marginTop: 4 }}>
                        {pendingInterrupt.options.map((opt) => (
                          <button
                            key={opt.id}
                            type="button"
                            className="ar-clarify-option"
                            data-selected={selectedClarifyOption === opt.id}
                            onClick={() => setSelectedClarifyOption(opt.id)}
                          >
                            <strong>{opt.label}</strong>
                            <span className="ar-caption">{opt.impact}</span>
                          </button>
                        ))}
                      </div>
                    ) : (
                      <input
                        type="text"
                        className="ar-input"
                        placeholder={`请输入 ${pendingInterrupt.clarification_fields.join(', ')} 的口径值`}
                        value={customClarifyText}
                        onChange={(e) => setCustomClarifyText(e.target.value)}
                      />
                    )}

                    <div className="ar-row" style={{ marginTop: 6 }}>
                      <button
                        type="button"
                        className="ar-button ar-primary"
                        disabled={submitting}
                        onClick={() => void handleResumeClarification()}
                      >
                        确认口径并以新运行 ID 续跑
                      </button>
                      <button
                        type="button"
                        className="ar-button"
                        disabled={submitting}
                        onClick={() => void handleCancelClarification()}
                      >
                        取消本次澄清
                      </button>
                    </div>
                  </div>
                )}

                {!activeRunId && viewingRun && (
                  <div style={{ marginTop: pendingInterrupt ? 16 : 0 }}>
                    <ReportView
                      sessionId={sessionId}
                      run={viewingRun}
                      onReplay={(rid) => void handleReplay(rid)}
                      onRowFollowup={(params) => void handleRowFollowup(params)}
                      busy={isBusy}
                    />
                  </div>
                )}

                {!activeRunId && !viewingRun && !pendingInterrupt && (
                  <div style={{ paddingBlock: 18 }}>
                    <h3>尚未运行分析</h3>
                    <p className="ar-sub" style={{ marginTop: 5 }}>
                      上传 CSV / Excel 文件，或点击上方快捷场景 / 前往「场景库」载入合成样例后运行分析。
                    </p>
                  </div>
                )}
              </section>
            </div>
          </section>
        )}

        {page === 'cases' && (
          <section className="ar-container" aria-labelledby="ar-cases-title">
            <div className="ar-lead">
              <div>
                <h2 id="ar-cases-title">场景库</h2>
                <p className="ar-sub">选择合成业务或金融样例，自动导入数据与问题到当前会话。</p>
              </div>
              <button type="button" className="ar-button" onClick={() => setPage('work')}>
                返回工作台
              </button>
            </div>
            <div className="ar-paper">
              <div className="ar-case-grid">
                {scenarios.map((sc) => (
                  <article key={sc.id} className="ar-case">
                    <div>
                      <div className="ar-row ar-between" style={{ marginBottom: 6 }}>
                        <span className="ar-status">{sc.category}</span>
                        <span className="ar-caption">
                          {sc.requires_python_approval
                            ? '路径 B 需授权'
                            : sc.is_clarification_demo
                              ? '含澄清断点'
                              : '路径 A 受审 DSL'}
                        </span>
                      </div>
                      <h3>{sc.title}</h3>
                      <p className="ar-sub" style={{ marginTop: 4 }}>
                        {sc.description}
                      </p>
                      <p className="ar-caption" style={{ marginTop: 6 }}>
                        数据：{sc.dataset_files.join(' + ')}
                      </p>
                    </div>
                    <button
                      type="button"
                      className="ar-button"
                      onClick={() => void handleLoadScenario(sc)}
                    >
                      载入到工作台
                    </button>
                  </article>
                ))}
              </div>
            </div>
          </section>
        )}

        {page === 'history' && (
          <section className="ar-container" aria-labelledby="ar-history-title">
            <div className="ar-lead">
              <div>
                <h2 id="ar-history-title">运行记录</h2>
                <p className="ar-sub">当前会话内已完成、待澄清、行级追问与已终止的运行记录。</p>
              </div>
              <button type="button" className="ar-button" onClick={() => setPage('work')}>
                返回工作台
              </button>
            </div>
            <div className="ar-paper">
              {!sessionState || sessionState.runs.length === 0 ? (
                <p className="ar-sub">当前会话暂无运行记录。</p>
              ) : (
                sessionState.runs.map((item) => {
                  const badge = statusBadge(item.status, item.outcome_kind);
                  return (
                    <div key={item.run_id} className="ar-history-row">
                      <div>
                        <strong>{item.question || '（无问题标题）'}</strong>
                        <span className="ar-caption">
                          <span className="ar-identifier">{item.run_id}</span>
                          {' · '}
                          {item.route || 'unknown'}
                          {item.verification_level ? ` · ${item.verification_level}` : ''}
                          {' · '}
                          {new Date(item.created_at_utc).toLocaleString('zh-CN')}
                        </span>
                      </div>
                      <div className="ar-row">
                        <span className="ar-status" data-kind={badge.kind}>
                          {badge.label}
                        </span>
                        <button
                          type="button"
                          className="ar-button"
                          onClick={() => void handleViewRun(item.run_id)}
                        >
                          查看运行
                        </button>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </section>
        )}

        {page === 'settings' && (
          <section className="ar-container" aria-labelledby="ar-settings-title">
            <div className="ar-lead">
              <div>
                <h2 id="ar-settings-title">词典与接入</h2>
                <p className="ar-sub">配置本地离线业务与金融词典检索，查看本机 MCP Streamable HTTP 接入方式。</p>
              </div>
              <button type="button" className="ar-button" onClick={() => setPage('work')}>
                返回工作台
              </button>
            </div>
            <div className="ar-stack">
              <section className="ar-paper ar-stack">
                <div>
                  <h3>业务与金融词典 RAG（本地离线 Chroma）</h3>
                  <p className="ar-sub" style={{ marginTop: 4 }}>
                    启用后，PLAN 前按问句召回本地固定版本词典摘录并记录来源文档 ID，离线 24 题评测默认关闭。
                  </p>
                </div>
                <div className="ar-row">
                  <label style={{ display: 'inline-flex', gap: 8, alignItems: 'center' }}>
                    <input
                      type="checkbox"
                      checked={ragEnabled}
                      disabled={health ? !health.rag_available : false}
                      onChange={(e) => setRagEnabled(e.target.checked)}
                    />
                    启用本地词典检索
                  </label>
                  <span className="ar-caption">
                    {health?.rag_available
                      ? ragEnabled
                        ? '已开启，下次运行将在口径卡与证据区展示来源文档 ID'
                        : '当前关闭，跳过向量召回'
                      : '离线词典索引将在 Step 3 接入后自动可用'}
                  </span>
                </div>
              </section>

              <section className="ar-paper ar-stack">
                <div>
                  <h3>本机 MCP Server 接入（Streamable HTTP）</h3>
                  <p className="ar-sub" style={{ marginTop: 4 }}>
                    唯一回环端点：<span className="ar-identifier">{health?.mcp_endpoint ?? 'http://127.0.0.1:8000/mcp'}</span>
                  </p>
                </div>
                <div className="ar-table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th scope="col">工具名</th>
                        <th scope="col">用途</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td className="ar-identifier">profile_dataset</td>
                        <td>在共享执行槽内探查已授权数据集的列类型、空值与解析质量</td>
                      </tr>
                      <tr>
                        <td className="ar-identifier">run_dsl_metric</td>
                        <td>执行受审 DSL 指标计算并返回结构化结果与证据引用</td>
                      </tr>
                      <tr>
                        <td className="ar-identifier">list_financial_metrics</td>
                        <td>列出当前版本受审金融指标注册表定义与约束</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
                <p className="ar-caption">
                  当前容器镜像：<span className="ar-identifier">{health?.image_id ?? '加载中…'}</span>
                </p>
              </section>
            </div>
          </section>
        )}

        <footer className="ar-container ar-foot">
          Agent Research · M4 Local MVP（仅监听回环地址 127.0.0.1，全量数据计算与图表渲染在一次性受限容器内完成）
        </footer>
        <p className="ar-sr" role="status" aria-live="polite">
          {liveNotice}
        </p>
      </main>
    </div>
  );
}
