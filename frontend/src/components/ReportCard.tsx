import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  User,
  XCircle,
} from 'lucide-react';
import { artifactUrl, getRunPlotData, getRunTable, getRunTrace, runBriefUrl, tableCsvUrl } from '../api';
import InteractiveChart from './InteractiveChart';
import InvestigationCard from './InvestigationCard';
import type {
  DatasetView,
  PaginatedTableResponse,
  PlotDataArtifact,
  RunDetailResponse,
  RunEventRecord,
  RunSummaryView,
  RunTraceResponse,
} from '../types';
import {
  STAGE_STEPS,
  boundaryLabel,
  buildColumnLabelMap,
  buildFollowupSuggestions,
  computeStageState,
  extractGuidanceSuggestions,
  extractRowKey,
  formatBytes,
  formatCellValue,
  formatDuration,
  formatExactNumber,
  formatRowKeyLabel,
  formatWanNumber,
  friendlyReasonHint,
  humanizeBlockText,
  isBoundaryAnswer,
  isCompletedAnswer,
  isMonetaryColumn,
  isNumericValue,
  parseNumericValue,
  planningFailureCodes,
  renderBasisLines,
  resolveTableColumnScaling,
} from '../utils';

type CardTab = 'overview' | 'table' | 'chart' | 'audit';

export interface RowReturnTarget {
  runId: string;
  page: number;
  rowIndex: number;
  nonce: number;
}

interface ReportCardProps {
  sessionId: string;
  datasets: DatasetView[];
  summary: RunSummaryView;
  detail: RunDetailResponse | null;
  liveEvents: RunEventRecord[];
  isLiveRunning: boolean;
  isLatest?: boolean;
  defaultUnitScale?: 'raw' | 'wan';
  askedQuestions?: string[];
  selectedEvidenceRunId: string | null;
  selectedEvidenceRowIndex: number | null;
  selectedEvidencePage: number | null;
  returnFocusTarget: RowReturnTarget | null;
  onClearReturnFocus: () => void;
  busy: boolean;
  onViewStructure: () => void;
  onQuickAsk?: (question: string) => void;
  onAuthorizePythonRun?: (question: string) => void;
  onReplay: (runId: string, actionLabel?: string) => void;
  onInspectRow: (params: {
    runId: string;
    artifactId: string;
    rowKey: string | unknown[];
    rowKeyToken?: string;
    rowLabel: string;
    page: number;
    rowIndex: number;
  }) => void;
  onFollowupRow: (params: {
    runId: string;
    artifactId: string;
    rowKey: string | unknown[];
    rowKeyToken?: string;
    rowLabel: string;
  }) => void;
}

export default function ReportCard({
  sessionId,
  datasets,
  summary,
  detail,
  liveEvents,
  isLiveRunning,
  isLatest = false,
  defaultUnitScale = 'raw',
  askedQuestions = [],
  selectedEvidenceRunId,
  selectedEvidenceRowIndex,
  selectedEvidencePage,
  returnFocusTarget,
  onClearReturnFocus,
  busy,
  onViewStructure,
  onQuickAsk,
  onAuthorizePythonRun,
  onReplay,
  onInspectRow,
  onFollowupRow,
}: ReportCardProps) {
  const runId = summary.run_id;
  const run = detail;
  const hasTable = Boolean(
    run?.manifest && (run.manifest.tables.length > 0 || run.artifacts.some((a) => a.name === 'table.json')),
  );
  const hasChart = Boolean(
    run?.manifest && (run.manifest.charts.length > 0 || run.artifacts.some((a) => a.name === 'chart.png')),
  );

  const [execExpanded, setExecExpanded] = useState(isLiveRunning);
  const [tab, setTab] = useState<CardTab>(hasChart ? 'chart' : hasTable ? 'table' : 'overview');
  const [userPickedTab, setUserPickedTab] = useState(false);

  const [tableData, setTableData] = useState<PaginatedTableResponse | null>(null);
  const [tablePage, setTablePage] = useState(1);
  const [tableLoading, setTableLoading] = useState(false);
  const [tableError, setTableError] = useState<string | null>(null);

  const [traceData, setTraceData] = useState<RunTraceResponse | null>(null);
  const [traceLoading, setTraceLoading] = useState(false);
  const [traceError, setTraceError] = useState<string | null>(null);

  const [plotData, setPlotData] = useState<PlotDataArtifact | null>(null);
  const [plotLoading, setPlotLoading] = useState(false);
  const [displayScale, setDisplayScale] = useState<'exact' | 'wan'>(
    defaultUnitScale === 'wan' ? 'wan' : 'exact',
  );
  const [copiedNotice, setCopiedNotice] = useState<string | null>(null);

  const rowBtnRefs = useRef<Record<number, HTMLButtonElement | null>>({});
  const traceFetchedRunRef = useRef<string | null>(null);
  const plotFetchedRunRef = useRef<string | null>(null);

  // Auto-open execution strip while running, auto-collapse on completion
  useEffect(() => {
    setExecExpanded(isLiveRunning);
  }, [isLiveRunning]);

  const derivedTablePlot = useMemo<PlotDataArtifact | null>(() => {
    if (hasChart || !tableData || tableData.rows.length < 2 || tableData.rows.length > 1000) {
      return null;
    }
    const cols = tableData.columns;
    const isNumCol = (c: string) =>
      tableData.rows.every((r) => parseNumericValue(r[c]) !== null);
    const keyDims = tableData.key_columns.filter((k) => cols.includes(k) && !isNumCol(k));
    const effectiveDims =
      keyDims.length > 0 ? keyDims : cols.filter((c) => !isNumCol(c)).slice(0, 1);
    const dimSet = new Set(effectiveDims);
    const numCols = cols.filter((c) => !dimSet.has(c) && isNumCol(c));
    if (effectiveDims.length === 0 || numCols.length === 0) return null;
    const q = summary.question ?? '';
    const wantsPct = /占比|百分比|份额|率|饼图|percent|pct|share|ratio/i.test(q);
    const yCol =
      (wantsPct
        ? numCols.find(
            (c) => tableData.units[c] === '%' || /pct|percent|share|ratio|rate/i.test(c),
          )
        : undefined) ?? numCols[0];
    const xKey = effectiveDims.length === 1 ? effectiveDims[0] : effectiveDims.join(' · ');
    return {
      type: 'bar',
      x: xKey,
      y: yCol,
      series_column: null,
      unit: tableData.units[yCol] ?? null,
      points: tableData.rows.map((r) => ({
        [xKey]:
          effectiveDims.length === 1
            ? r[effectiveDims[0]]
            : effectiveDims
                .map((d) => (r[d] === null || r[d] === undefined ? '（空）' : String(r[d])))
                .join(' · '),
        [yCol]: r[yCol],
      })),
    };
  }, [hasChart, tableData, summary.question]);

  const canShowChartTab = hasChart || derivedTablePlot !== null;
  const wantsChartInQuestion = Boolean(
    summary.question && /画.{0,4}图|柱状图|折线图|饼图|趋势图|走势图|\b(?:chart|plot|pie|line|bar)\b/i.test(summary.question),
  );

  // Default to Chart tab when a chart is published (or user asked for a chart on a plottable table), otherwise Data Table tab
  useEffect(() => {
    if (!userPickedTab) {
      if (hasChart || (derivedTablePlot !== null && wantsChartInQuestion)) {
        setTab('chart');
      } else if (hasTable) {
        setTab('table');
      }
    }
  }, [hasChart, hasTable, derivedTablePlot, wantsChartInQuestion, userPickedTab]);

  // Reset per-run table/trace cache if runId changes
  useEffect(() => {
    setTableData(null);
    setTablePage(1);
    setTableError(null);
    setTraceData(null);
    setTraceLoading(false);
    setTraceError(null);
    traceFetchedRunRef.current = null;
    setPlotData(null);
    setPlotLoading(false);
    plotFetchedRunRef.current = null;
    setDisplayScale('exact');
    setCopiedNotice(null);
    setUserPickedTab(false);
  }, [runId]);

  const hasPlotArtifact = Boolean(
    run?.artifacts.some((a) => a.name === 'plot-data.json'),
  );

  // Lazily load verified plot-data.json when chart tab is active
  useEffect(() => {
    if (tab !== 'chart' || !hasChart || !hasPlotArtifact) return;
    if (plotFetchedRunRef.current === runId) return;
    let cancelled = false;
    let resolved = false;
    plotFetchedRunRef.current = runId;
    setPlotLoading(true);
    getRunPlotData(sessionId, runId)
      .then((res) => {
        if (!cancelled) {
          resolved = true;
          setPlotData(res);
        }
      })
      .catch(() => {
        if (!cancelled) {
          plotFetchedRunRef.current = null;
          setPlotData(null);
        }
      })
      .finally(() => {
        if (!cancelled) setPlotLoading(false);
      });
    return () => {
      cancelled = true;
      if (!resolved && plotFetchedRunRef.current === runId) {
        plotFetchedRunRef.current = null;
      }
    };
  }, [sessionId, runId, tab, hasChart, hasPlotArtifact]);

  const copyExactValue = (exactText: string) => {
    if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
      void navigator.clipboard.writeText(exactText).catch(() => {});
    }
    setCopiedNotice(`精确原值：${exactText}`);
    window.setTimeout(() => {
      setCopiedNotice((cur) => (cur === `精确原值：${exactText}` ? null : cur));
    }, 2600);
  };

  // Load paginated table when table tab is active
  useEffect(() => {
    if (tab !== 'table' || !hasTable) return;
    let cancelled = false;
    setTableLoading(true);
    setTableError(null);
    getRunTable(sessionId, runId, { page: tablePage, page_size: 20 })
      .then((res) => {
        if (!cancelled) setTableData(res);
      })
      .catch((err: unknown) => {
        if (!cancelled) setTableError(err instanceof Error ? err.message : '加载数据表失败');
      })
      .finally(() => {
        if (!cancelled) setTableLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [sessionId, runId, tab, tablePage, hasTable]);

  // Load trace lazily when execution strip or audit tab is expanded (for finished runs).
  // M7 fix: Do NOT depend on traceLoading so setting it true never triggers effect cleanup.
  useEffect(() => {
    if (isLiveRunning || (!execExpanded && tab !== 'audit')) return;
    if (traceFetchedRunRef.current === runId) return;
    let cancelled = false;
    let resolved = false;
    traceFetchedRunRef.current = runId;
    setTraceLoading(true);
    setTraceError(null);
    getRunTrace(sessionId, runId)
      .then((res) => {
        if (!cancelled) {
          resolved = true;
          setTraceData(res);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          traceFetchedRunRef.current = null;
          setTraceError(err instanceof Error ? err.message : '加载执行轨迹失败');
        }
      })
      .finally(() => {
        if (!cancelled) setTraceLoading(false);
      });
    return () => {
      cancelled = true;
      if (!resolved && traceFetchedRunRef.current === runId) {
        traceFetchedRunRef.current = null;
      }
    };
  }, [sessionId, runId, isLiveRunning, execExpanded, tab]);

  // Deferred L3 fix: mount-triggered keyboard focus restoration when returning to a row
  useEffect(() => {
    if (!returnFocusTarget || returnFocusTarget.runId !== runId) return;
    if (tab !== 'table') {
      setUserPickedTab(true);
      setTab('table');
      return;
    }
    if (tablePage !== returnFocusTarget.page) {
      setTablePage(returnFocusTarget.page);
      return;
    }
    if (!tableData || tableData.page !== returnFocusTarget.page) return;
    const btn = rowBtnRefs.current[returnFocusTarget.rowIndex];
    if (btn) {
      btn.scrollIntoView({ behavior: 'smooth', block: 'center' });
      btn.focus();
    }
    onClearReturnFocus();
  }, [returnFocusTarget, runId, tab, tablePage, tableData, onClearReturnFocus]);

  const eventsToDisplay = isLiveRunning ? liveEvents : traceData?.events ?? liveEvents;
  const duration = formatDuration(summary.created_at_utc, summary.finished_at_utc);
  const effectiveStatus =
    run && !(run.status === 'RUNNING' && summary.status !== 'RUNNING')
      ? run.status
      : summary.status;
  const effectiveOutcome = run?.outcome_kind ?? summary.outcome_kind;
  const effectiveLevel = run?.verification_level ?? summary.verification_level;
  const basisCard = run?.basis_card ?? run?.manifest?.basis_card ?? null;
  const ragSources = basisCard?.rag_sources ?? [];

  const stepCount = (() => {
    const distinctStates = new Set(eventsToDisplay.map((e) => e.state).filter(Boolean));
    return distinctStates.size || (effectiveStatus === 'SUCCEEDED' ? 4 : 0);
  })();

  const execHeadline = (() => {
    if (isLiveRunning || effectiveStatus === 'RUNNING') {
      const latest = eventsToDisplay[eventsToDisplay.length - 1];
      return `正在执行${latest?.state ? ` · ${latest.state}` : '…'}`;
    }
    if (effectiveOutcome === 'clarification') {
      return '已暂停 · 等待口径确认';
    }
    if (effectiveStatus === 'CANCELLED') {
      return '已取消本次运行';
    }
    if (effectiveStatus === 'FAILED' || effectiveStatus === 'INTERRUPTED') {
      return '执行未完成';
    }
    const verifyLabel =
      effectiveLevel === 'verified_dsl'
        ? '确定性 DSL 验核'
        : effectiveLevel === 'sandbox_audited'
          ? '隔离沙箱审计'
          : '处理完成';
    return `已完成${stepCount ? ` · ${stepCount} 步` : ''} · ${verifyLabel}`;
  })();

  const stripIcon = (() => {
    if (isLiveRunning || effectiveStatus === 'RUNNING') {
      return <Loader2 size={15} className="dp-spin" color="var(--dp-ink)" />;
    }
    if (effectiveOutcome === 'clarification') {
      return <AlertCircle size={15} color="var(--dp-amber)" />;
    }
    if (effectiveStatus === 'FAILED' || effectiveStatus === 'CANCELLED' || effectiveStatus === 'INTERRUPTED') {
      return <XCircle size={15} color="var(--dp-red)" />;
    }
    return <CheckCircle2 size={15} color="var(--dp-green)" />;
  })();

  const questionText =
    summary.question?.trim() ||
    (summary.parent_run_id ? `重放 / 追问（来源 ${summary.parent_run_id.slice(0, 12)}）` : '数据分析请求');

  const manifest = run?.manifest ?? null;
  const answer = run?.answer ?? null;
  const guidance = summary.guidance ?? run?.guidance;
  const investigation = run?.investigation ?? summary.investigation ?? null;
  const isLiveInvestigation =
    isLiveRunning && liveEvents.some((ev) => ev.state === 'INVESTIGATE');
  const boundary = isBoundaryAnswer(answer) && effectiveOutcome !== 'clarification' ? answer : null;
  const failed = !answer && !investigation && ['FAILED', 'CANCELLED', 'INTERRUPTED'].includes(effectiveStatus);
  const errorHint = run?.error_hint ?? summary.error_hint;
  const failureStage = run?.failure_stage ?? summary.failure_stage;
  const errorCode = boundary?.outcome.reason_code ?? run?.error_code ?? summary.error_code;
  const reasonCode = ['CANCELLED', 'INTERRUPTED'].includes(effectiveStatus) ? effectiveStatus : errorCode;
  const planFailures = execExpanded ? planningFailureCodes(eventsToDisplay, traceData?.trace_records) : [];
  const codeInPlanFailures = Boolean(errorCode && planFailures.includes(errorCode));
  const errorPrefix = errorCode ? `${errorCode}: ` : '';
  const hintIncludesCode = Boolean(errorPrefix && errorHint?.startsWith(errorPrefix));
  const diagnosticHint = codeInPlanFailures && hintIncludesCode ? errorHint?.slice(errorPrefix.length) : errorHint;
  const failureSuggestions = run?.failure_suggestions ?? [];
  const missingFields = boundary?.details.missing_fields?.filter((name) => !/^c\d+$/i.test(name)) ?? [];
  const offerStructure = reasonCode === 'missing_field' || reasonCode === 'MISSING_FIELDS' ||
    (failureStage === 'PROFILE' && reasonCode === 'SCHEMA_INVALID') ||
    (failureStage === 'PLAN' && ['SCHEMA_INVALID', 'TYPE_ERROR', 'COLUMN_MISMATCH',
      'UNSUPPORTED_QUESTION', 'PLAN_REJECTED'].includes(reasonCode ?? ''));

  const columnLabelMap = buildColumnLabelMap(datasets, run?.column_labels);
  const guidanceSuggestions = guidance ? extractGuidanceSuggestions(guidance) : [];
  const usedCols = [
    ...(tableData?.columns ?? []),
    ...(tableData?.key_columns ?? []),
    ...(plotData ? [plotData.x, plotData.y] : []),
  ];
  const followupSuggestions =
    isLatest && isCompletedAnswer(answer) && !isLiveRunning
      ? buildFollowupSuggestions({
          datasets,
          hasChart,
          basisCard,
          columnLabels: columnLabelMap,
          currentQuestion: questionText,
          askedQuestions,
          usedColumns: usedCols,
        })
      : [];

  return (
    <article className="dp-turn" aria-label={`分析回合 ${runId}`}>
      {/* User Prompt Bubble */}
      <div className="dp-user-row">
        <div className="dp-avatar-user" aria-hidden="true">
          <User size={16} />
        </div>
        <div className="dp-user-bubble">
          <p className="dp-user-text">{questionText}</p>
          {summary.parent_run_id && (
            <div className="dp-user-caption">
              {summary.route === 'row_followup' ? '↳ 来自行级追问' : '↳ 来自口径确认续跑 / 重跑'}
            </div>
          )}
        </div>
      </div>

      {/* Agent Structured Report Card */}
      <div className="dp-report-card">
        {investigation || isLiveInvestigation ? (
          <InvestigationCard
            sessionId={sessionId}
            runId={runId}
            investigation={investigation}
            liveEvents={liveEvents}
            isLiveRunning={isLiveRunning}
            busy={busy}
            onQuickAsk={onQuickAsk}
          />
        ) : guidance ? (
          <div className="dp-guidance-block">
            <p className="dp-section-text" style={{ whiteSpace: 'pre-line', color: 'var(--dp-ink)' }}>
              {guidance}
            </p>
            {guidanceSuggestions.length > 0 && onQuickAsk && (
              <div className="dp-suggest-row" aria-label="推荐分析方向">
                {guidanceSuggestions.map((idea) => (
                  <button
                    key={idea}
                    type="button"
                    className="dp-suggest-chip"
                    disabled={busy}
                    onClick={() => onQuickAsk(idea)}
                  >
                    <Sparkles size={12} />
                    <span>{idea}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : <>
        {/* Collapsible Execution Strip */}
        <button
          type="button"
          className="dp-exec-strip"
          onClick={() => setExecExpanded((prev) => !prev)}
          aria-expanded={execExpanded}
        >
          <span className="dp-exec-strip-left">
            {execExpanded ? <ChevronDown size={15} color="var(--dp-muted)" /> : <ChevronRight size={15} color="var(--dp-muted)" />}
            {stripIcon}
            <span className="dp-exec-strip-text">{execHeadline}</span>
          </span>
          {duration && <span className="dp-exec-strip-meta">({duration})</span>}
        </button>

        {execExpanded && (
          <div className="dp-exec-details">
            <div className="dp-stage-row">
              {STAGE_STEPS.map((stage) => {
                const state = computeStageState(eventsToDisplay, stage.nodes);
                return (
                  <div key={stage.key} className={`dp-stage-pill is-${state}`}>
                    {state === 'active' ? (
                      <Loader2 size={12} className="dp-spin" />
                    ) : state === 'done' ? (
                      <CheckCircle2 size={12} />
                    ) : state === 'failed' ? (
                      <XCircle size={12} />
                    ) : (
                      <span className="dp-dot" />
                    )}
                    <span>{stage.label}</span>
                  </div>
                );
              })}
            </div>
            {planFailures.length > 0 && (
              <ol className="dp-plan-failures" aria-label="规划失败记录">
                {planFailures.map((code, index) => (
                  <li key={index}>第 {index + 1} 次规划 <code>{code}</code></li>
                ))}
              </ol>
            )}
            {(failed || boundary) && (diagnosticHint || (errorCode && !codeInPlanFailures)) && (
              <p className="dp-event-diagnostic">
                {errorCode && !codeInPlanFailures && !hintIncludesCode && (
                  <code>{errorCode}</code>
                )}
                {diagnosticHint && <span>{diagnosticHint}</span>}
              </p>
            )}
            {eventsToDisplay.length > 0 ? (
              <div className="dp-event-log">
                {eventsToDisplay.map((ev) => (
                  <div key={`${ev.run_id}-${ev.event_seq}`} className="dp-event-line">
                    <span style={{ color: 'var(--dp-muted)' }}>#{ev.event_seq}</span>
                    <span style={{ color: 'var(--dp-ink)', fontWeight: 550 }}>
                      {ev.state ?? ev.event_type}
                    </span>
                    <span>{ev.status}</span>
                  </div>
                ))}
              </div>
            ) : (
              <div style={{ fontSize: 12.5, color: traceError ? 'var(--dp-red)' : 'var(--dp-muted)' }}>
                {traceLoading ? '正在加载执行轨迹…' : traceError ?? '暂无详细阶段事件。'}
              </div>
            )}
          </div>
        )}

        {/* Executive Summary & Trust Badges */}
        {isCompletedAnswer(answer) && (
          <>
            {run?.narration?.text ? (
              <div className="dp-narration-box" aria-label="AI 业务解读">
                <div className="dp-narration-head">
                  <Sparkles size={13} />
                  <span>AI 解读 · 基于已验核数据</span>
                  {run.narration.model && (
                    <span className="dp-narration-model">{run.narration.model}</span>
                  )}
                </div>
                <p className="dp-narration-text">{run.narration.text}</p>
              </div>
            ) : (
              <div className="dp-summary-blocks">
                {answer.blocks.map((block, idx) => (
                  <p key={block.claim_id} className="dp-summary-line">
                    {humanizeBlockText(block.text, columnLabelMap)}
                    {block.evidence.length > 0 && (
                      <span
                        className="dp-cite"
                        title={block.evidence
                          .map((ev) => `${ev.artifact_id} · ${ev.entry_id}`)
                          .join(' | ')}
                      >
                        [{idx + 1}]
                      </span>
                    )}
                  </p>
                ))}
              </div>
            )}

            <div className="dp-badge-row">
              <div className="dp-badge-group">
                {effectiveLevel && (
                  <span
                    className={`dp-verified-pill ${
                      effectiveLevel === 'verified_dsl' ? '' : 'is-audit'
                    }`}
                  >
                    {effectiveLevel === 'verified_dsl' ? (
                      <CheckCircle2 size={14} />
                    ) : (
                      <ShieldAlert size={14} />
                    )}
                    <span>{effectiveLevel === 'verified_dsl' ? '已验核 DSL' : '沙箱审计'}</span>
                  </span>
                )}
                {ragSources.map((src) => {
                  const isSemantic = src.startsWith('semantic:');
                  const label = isSemantic ? src.slice('semantic:'.length) : src;
                  return (
                    <span key={src} className="dp-chip">
                      {isSemantic ? `业务口径: ${label}` : `词典: ${label}`}
                    </span>
                  );
                })}
                {run?.stale_inputs && (
                  <span className="dp-chip is-amber">源数据集已变更</span>
                )}
              </div>

              <div style={{ display: 'inline-flex', alignItems: 'center', gap: 10 }}>
                <a
                  className="dp-ghost-link"
                  href={runBriefUrl(sessionId, runId, 'markdown')}
                  download
                  title="导出 Markdown 审计简报"
                >
                  <Download size={13} />
                  <span>简报 MD</span>
                </a>
                <a
                  className="dp-ghost-link"
                  href={runBriefUrl(sessionId, runId, 'html')}
                  download
                  title="导出可打印 HTML 审计报告"
                >
                  <Download size={13} />
                  <span>HTML</span>
                </a>
                {manifest && !run?.stale_inputs && (() => {
                  const isRouteB = effectiveLevel === 'sandbox_audited';
                  const actionLabel = isRouteB ? '重新生成并运行' : '重放验证';
                  return (
                    <button
                      type="button"
                      className="dp-ghost-link"
                      disabled={busy}
                      onClick={() => onReplay(runId, actionLabel)}
                      title={
                        isRouteB
                          ? '基于同一冻结输入重新生成沙箱 Python 并运行（仅用于核验可复现性，结果维持 sandbox_audited）'
                          : '基于同一冻结输入与已审 DSL 计划进行确定性重放验证'
                      }
                    >
                      <RefreshCw size={13} />
                      <span>{actionLabel}</span>
                    </button>
                  );
                })()}
              </div>
            </div>
          </>
        )}

        {/* Boundary / Error Display */}
        {(boundary || failed) && (() => {
          const needsPythonApproval =
            reasonCode === 'PYTHON_APPROVAL_REQUIRED' ||
            (reasonCode === 'POLICY_DENIED' && /python route requires explicit run-bound approval/i.test(errorHint ?? ''));
          const isErrorTone = !needsPythonApproval && (failed || boundary?.outcome.status === 'refused');
          const rerunQuestion = summary.question;
          return (
          <div className={`dp-boundary-box ${isErrorTone ? 'is-error' : 'is-warn'}`}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span className={`dp-chip ${isErrorTone ? 'is-red' : 'is-amber'}`}>
                {needsPythonApproval ? '需要沙箱 Python 授权' : boundaryLabel(boundary?.outcome.status ?? effectiveStatus)}
              </span>
            </div>
            <p className="dp-section-text" style={{ color: 'var(--dp-ink)' }}>
              {friendlyReasonHint(reasonCode, errorHint, failureStage)}
            </p>
            {needsPythonApproval && isLatest && onAuthorizePythonRun && rerunQuestion && (
              <div style={{ marginTop: 4 }}>
                <button
                  type="button"
                  className="dp-btn-primary"
                  disabled={busy}
                  onClick={() => onAuthorizePythonRun(rerunQuestion)}
                >
                  <Sparkles size={13} />
                  <span>本次允许沙箱 Python 并重新运行</span>
                </button>
              </div>
            )}
            {missingFields.length > 0 && (
              <p className="dp-section-text">
                缺失字段：{missingFields.join('、')}
              </p>
            )}
            {offerStructure && !needsPythonApproval && (failureSuggestions.length > 0 ? (
              <div className="dp-suggest-row" aria-label="建议尝试的问题">
                <span className="dp-suggest-label">可以试试：</span>
                {failureSuggestions.map((item) =>
                  onQuickAsk ? (
                    <button
                      key={item}
                      type="button"
                      className="dp-suggest-chip"
                      disabled={busy}
                      onClick={() => onQuickAsk(item)}
                    >
                      <Sparkles size={12} />
                      <span>{item}</span>
                    </button>
                  ) : (
                    <span key={item} className="dp-chip">“{item}”</span>
                  ),
                )}
              </div>
            ) : (
              <div><button type="button" className="dp-btn-secondary" onClick={onViewStructure}>查看表结构</button></div>
            ))}
          </div>
          );
        })()}

        {/* Standalone Row-Followup Snapshot */}
        {run?.row_evidence && !hasTable && (
          <div className="dp-kv-list" style={{ borderTop: '1px solid var(--dp-subtle)', paddingTop: 6 }}>
            {Object.entries(run.row_evidence.values).map(([k, v]) => (
              <div key={k} className="dp-kv-row">
                <span className="dp-kv-k">{k}</span>
                <span className="dp-kv-v">{formatCellValue(v)}</span>
              </div>
            ))}
          </div>
        )}

        {/* Segmented Tabs + Structured Result Body */}
        {manifest && (
          <>
            <div className="dp-tab-bar">
              <div className="dp-segmented" role="tablist" aria-label="报告视图">
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === 'overview'}
                  className={`dp-seg-btn ${tab === 'overview' ? 'is-active' : ''}`}
                  onClick={() => {
                    setUserPickedTab(true);
                    setTab('overview');
                  }}
                >
                  概览与口径
                </button>
                {hasTable && (
                  <button
                    type="button"
                    role="tab"
                    aria-selected={tab === 'table'}
                    className={`dp-seg-btn ${tab === 'table' ? 'is-active' : ''}`}
                    onClick={() => {
                      setUserPickedTab(true);
                      setTab('table');
                    }}
                  >
                    数据表
                  </button>
                )}
                {canShowChartTab && (
                  <button
                    type="button"
                    role="tab"
                    aria-selected={tab === 'chart'}
                    className={`dp-seg-btn ${tab === 'chart' ? 'is-active' : ''}`}
                    onClick={() => {
                      setUserPickedTab(true);
                      setTab('chart');
                    }}
                  >
                    图表
                  </button>
                )}
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === 'audit'}
                  className={`dp-seg-btn ${tab === 'audit' ? 'is-active' : ''}`}
                  onClick={() => {
                    setUserPickedTab(true);
                    setTab('audit');
                  }}
                >
                  审计下载
                </button>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                {(() => {
                  const tableColMeta = tableData
                    ? resolveTableColumnScaling(
                        tableData.columns,
                        tableData.rows,
                        tableData.units,
                        displayScale,
                      )
                    : {};
                  const hasMonetaryMetric = Boolean(
                    manifest.metrics.some(
                      (m) =>
                        isMonetaryColumn(m.metric_id, m.unit, m.currency) &&
                        parseNumericValue(m.canonical_value ?? m.value) !== null,
                    ),
                  );
                  const hasMonetaryTableCol = Boolean(
                    tableData?.columns.some((col) => tableColMeta[col]?.isMonetary),
                  );
                  const hasMonetaryPlot = Boolean(
                    plotData && isMonetaryColumn(plotData.y, plotData.unit),
                  );
                  if (!hasMonetaryMetric && !hasMonetaryTableCol && !hasMonetaryPlot) {
                    return null;
                  }
                  return (
                    <div className="dp-segmented" role="group" aria-label="金额显示单位">
                      <button
                        type="button"
                        className={`dp-seg-btn dp-seg-btn-sm ${displayScale === 'exact' ? 'is-active' : ''}`}
                        onClick={() => setDisplayScale('exact')}
                      >
                        精确原值
                      </button>
                      <button
                        type="button"
                        className={`dp-seg-btn dp-seg-btn-sm ${displayScale === 'wan' ? 'is-active' : ''}`}
                        onClick={() => setDisplayScale('wan')}
                        title="按万元统一展示金额，点击或悬停数值可查看精确原值（CSV 导出始终为无损原值）"
                      >
                        万元视图
                      </button>
                    </div>
                  );
                })()}

                {tab === 'table' && tableData && tableData.rows.length > 0 && (() => {
                  const publishedRows = tableData.published_rows ?? tableData.total_rows;
                  const isTruncated = Boolean(tableData.truncated || publishedRows < tableData.total_rows);
                  const exportTitle = isTruncated
                    ? `共 ${tableData.total_rows.toLocaleString()} 行，导出已发布的前 ${publishedRows.toLocaleString()} 行`
                    : `无损导出全部 ${tableData.total_rows.toLocaleString()} 行已验核数据`;
                  const exportLabel = isTruncated
                    ? `导出已发布前 ${publishedRows.toLocaleString()} 行 CSV`
                    : '导出完整 CSV';
                  return (
                    <a
                      className="dp-ghost-link"
                      style={{ textDecoration: 'none' }}
                      href={tableCsvUrl(sessionId, runId, tableData.artifact_id)}
                      download={`datapilot_${runId.slice(0, 10)}_${tableData.artifact_id}.csv`}
                      title={exportTitle}
                    >
                      <Download size={14} />
                      <span>{exportLabel}</span>
                    </a>
                  );
                })()}
              </div>
            </div>

            {copiedNotice && (
              <div className="dp-exact-toast" role="status">
                {copiedNotice}（已复制）
              </div>
            )}

            {/* Tab 1: Overview & Basis Card */}
            {tab === 'overview' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                {manifest.metrics.length > 0 && (
                  <div className="dp-metrics-grid">
                    {manifest.metrics.map((m) => {
                      const rawVal = m.canonical_value ?? m.value;
                      const isMoney = isMonetaryColumn(m.metric_id, m.unit, m.currency);
                      const wan =
                        displayScale === 'wan' && isMoney ? formatWanNumber(rawVal) : null;
                      const exactDisplay =
                        parseNumericValue(rawVal) !== null
                          ? formatExactNumber(rawVal)
                          : m.canonical_value ?? formatCellValue(m.value);
                      const unitText = wan
                        ? ['万元', m.currency, m.unit && m.unit !== m.currency ? m.unit : null]
                            .filter(Boolean)
                            .join(' · ')
                        : [m.currency, m.unit].filter(Boolean).join(' · ');

                      return (
                        <div
                          key={m.metric_id}
                          className={`dp-metric-tile ${wan ? 'is-clickable' : ''}`}
                          title={
                            wan
                              ? `精确原值：${wan.exact}${m.currency ? ` ${m.currency}` : ''}（点击查看/复制原值）`
                              : undefined
                          }
                          onClick={() => {
                            if (wan) {
                              copyExactValue(`${wan.exact}${m.currency ? ` ${m.currency}` : ''}`);
                            }
                          }}
                        >
                          <span className="dp-metric-name">{m.metric_id}</span>
                          <span className="dp-metric-val">
                            {wan ? `${wan.display} 万` : exactDisplay}
                          </span>
                          {unitText && <span className="dp-metric-unit">{unitText}</span>}
                        </div>
                      );
                    })}
                  </div>
                )}

                {basisCard && (
                  <div className="dp-basis-list">
                    {renderBasisLines(basisCard, buildColumnLabelMap(datasets, run?.column_labels)).map(
                      ([k, v]) => (
                        <div key={k} className="dp-basis-row">
                          <span className="dp-basis-key">{k}</span>
                          <span className="dp-basis-val">{v}</span>
                        </div>
                      ),
                    )}
                  </div>
                )}

                {isCompletedAnswer(answer) && run?.narration?.text && answer.blocks.length > 0 && (
                  <div className="dp-summary-blocks" style={{ paddingTop: 4 }}>
                    <div className="dp-section-label" style={{ marginBottom: 4 }}>审计核验摘要</div>
                    {answer.blocks.map((block, idx) => (
                      <p key={block.claim_id} className="dp-summary-line" style={{ fontSize: 13, color: 'var(--dp-muted)' }}>
                        {humanizeBlockText(block.text, columnLabelMap)}
                        {block.evidence.length > 0 && (
                          <span
                            className="dp-cite"
                            title={block.evidence
                              .map((ev) => `${ev.artifact_id} · ${ev.entry_id}`)
                              .join(' | ')}
                          >
                            [{idx + 1}]
                          </span>
                        )}
                      </p>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Tab 2: Spacious Verified Data Table */}
            {tab === 'table' && (
              <div>
                {tableLoading && !tableData && (
                  <div className="dp-hint-box">正在读取已验核结果表…</div>
                )}
                {tableError && <div className="dp-banner is-error">{tableError}</div>}
                {tableData && (() => {
                  const tableColMeta = resolveTableColumnScaling(
                    tableData.columns,
                    tableData.rows,
                    tableData.units,
                    displayScale,
                  );
                  return (
                  <>
                    <div className="dp-table-wrap">
                      <table className="dp-table">
                        <thead>
                          <tr>
                            {tableData.columns.map((col) => {
                              const colMeta = tableColMeta[col];
                              return (
                                <th key={col} className={colMeta?.hasNumeric ? 'is-num' : ''}>
                                  {columnLabelMap[col] ?? col}
                                  {colMeta?.headerUnit ? ` (${colMeta.headerUnit})` : ''}
                                </th>
                              );
                            })}
                            <th style={{ textAlign: 'right' }}>操作</th>
                          </tr>
                        </thead>
                        <tbody>
                          {tableData.rows.map((row, rowIndex) => {
                            const rowKey = extractRowKey(row, tableData.key_columns);
                            const rowKeyToken = tableData.row_key_tokens?.[rowIndex];
                            const rowLabel = formatRowKeyLabel(rowKey);
                            const isSelected =
                              selectedEvidenceRunId === runId &&
                              selectedEvidencePage === tableData.page &&
                              selectedEvidenceRowIndex === rowIndex;

                            return (
                              <tr key={rowIndex} className={isSelected ? 'is-selected' : ''}>
                                {tableData.columns.map((col) => {
                                  const val = row[col];
                                  const isNum = isNumericValue(val);
                                  const colMeta = tableColMeta[col];
                                  const unit = colMeta?.unit;
                                  const wan =
                                    colMeta?.useWan && isNum
                                      ? formatWanNumber(val)
                                      : null;
                                  return (
                                    <td
                                      key={col}
                                      className={`${isNum ? 'is-num' : ''} ${wan ? 'is-wan-cell' : ''}`}
                                      title={
                                        wan
                                          ? `精确原值：${wan.exact}${unit ? ` ${unit}` : ''}（点击复制原值）`
                                          : undefined
                                      }
                                      onClick={() => {
                                        if (wan) {
                                          copyExactValue(`${wan.exact}${unit ? ` ${unit}` : ''}`);
                                        }
                                      }}
                                    >
                                      {wan
                                        ? wan.display
                                        : isNum
                                          ? formatExactNumber(val)
                                          : formatCellValue(val)}
                                    </td>
                                  );
                                })}
                                <td style={{ textAlign: 'right' }}>
                                  <span className="dp-table-actions">
                                    <button
                                      ref={(el) => {
                                        rowBtnRefs.current[rowIndex] = el;
                                      }}
                                      type="button"
                                      className="dp-row-action"
                                      onClick={() =>
                                        onInspectRow({
                                          runId,
                                          artifactId: tableData.artifact_id,
                                          rowKey,
                                          rowKeyToken,
                                          rowLabel,
                                          page: tableData.page,
                                          rowIndex,
                                        })
                                      }
                                    >
                                      查证据
                                    </button>
                                    <span className="dp-row-divider" aria-hidden="true" />
                                    <button
                                      type="button"
                                      className="dp-row-action"
                                      disabled={busy}
                                      onClick={() =>
                                        onFollowupRow({
                                          runId,
                                          artifactId: tableData.artifact_id,
                                          rowKey,
                                          rowKeyToken,
                                          rowLabel,
                                        })
                                      }
                                    >
                                      追问此行
                                    </button>
                                  </span>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>

                    {(() => {
                      const publishedRows = tableData.published_rows ?? tableData.total_rows;
                      const isTruncated = Boolean(
                        tableData.truncated || publishedRows < tableData.total_rows,
                      );
                      const maxPage = Math.max(1, Math.ceil(publishedRows / tableData.page_size));
                      if (publishedRows <= tableData.page_size && !isTruncated) {
                        return null;
                      }
                      return (
                        <div className="dp-pagination">
                          <span>
                            {isTruncated
                              ? `第 ${tableData.page} / ${maxPage} 页 · 共 ${tableData.total_rows.toLocaleString()} 行（已发布前 ${publishedRows.toLocaleString()} 行）`
                              : `第 ${tableData.page} / ${maxPage} 页 · 共 ${tableData.total_rows.toLocaleString()} 行`}
                          </span>
                          {publishedRows > tableData.page_size && (
                            <div style={{ display: 'flex', gap: 6 }}>
                              <button
                                type="button"
                                className="dp-btn-secondary"
                                style={{ height: 30, padding: '0 12px', fontSize: 12.5 }}
                                disabled={tablePage <= 1 || tableLoading}
                                onClick={() => setTablePage((p) => Math.max(1, p - 1))}
                              >
                                上一页
                              </button>
                              <button
                                type="button"
                                className="dp-btn-secondary"
                                style={{ height: 30, padding: '0 12px', fontSize: 12.5 }}
                                disabled={tablePage >= maxPage || tableLoading}
                                onClick={() => setTablePage((p) => Math.min(maxPage, p + 1))}
                              >
                                下一页
                              </button>
                            </div>
                          )}
                        </div>
                      );
                    })()}
                  </>
                  );
                })()}
              </div>
            )}

            {/* Tab 3: Chart */}
            {tab === 'chart' && canShowChartTab && (
              <InteractiveChart
                plotData={hasChart ? plotData : derivedTablePlot}
                loading={hasChart ? plotLoading : tableLoading}
                pngUrl={hasChart ? artifactUrl(sessionId, runId, 'chart.png') : undefined}
                downloadName={`datapilot_${runId.slice(0, 10)}_chart.png`}
                displayScale={displayScale}
                question={summary.question ?? undefined}
                columnLabelMap={columnLabelMap}
              />
            )}

            {/* Tab 4: Audit & Artifacts */}
            {tab === 'audit' && (
              <div className="dp-audit-grid">
                <div className="dp-basis-list">
                  <div className="dp-basis-row">
                    <span className="dp-basis-key">运行 ID</span>
                    <span className="dp-basis-val" style={{ fontFamily: 'var(--dp-mono)', fontSize: 12 }}>
                      {runId}
                    </span>
                  </div>
                  <div className="dp-basis-row">
                    <span className="dp-basis-key">计划 SHA-256</span>
                    <span className="dp-basis-val" style={{ fontFamily: 'var(--dp-mono)', fontSize: 12 }}>
                      {manifest.plan_sha256.slice(0, 24)}…
                    </span>
                  </div>
                  <div className="dp-basis-row">
                    <span className="dp-basis-key">引擎摘要</span>
                    <span className="dp-basis-val" style={{ fontFamily: 'var(--dp-mono)', fontSize: 12 }}>
                      {manifest.engine_digest.slice(0, 24)}…
                    </span>
                  </div>
                </div>

                {run && run.artifacts.length > 0 && (
                  <div className="dp-artifact-list">
                    {run.artifacts.map((art) => (
                      <a
                        key={art.name}
                        className="dp-artifact-link"
                        href={artifactUrl(sessionId, runId, art.name)}
                        download={art.name}
                      >
                        <Download size={13} />
                        <span>{art.name}</span>
                        <span style={{ color: 'var(--dp-muted)' }}>({formatBytes(art.size_bytes)})</span>
                      </a>
                    ))}
                  </div>
                )}
              </div>
            )}
            {followupSuggestions.length > 0 && onQuickAsk && (
              <div className="dp-suggest-row dp-suggest-footer" aria-label="下一步追问建议">
                <span className="dp-suggest-label">继续追问：</span>
                {followupSuggestions.map((item) => (
                  <button
                    key={item}
                    type="button"
                    className="dp-suggest-chip"
                    disabled={busy}
                    onClick={() => onQuickAsk(item)}
                  >
                    <Sparkles size={12} />
                    <span>{item}</span>
                  </button>
                ))}
              </div>
            )}
          </>
        )}
        </>}
      </div>
    </article>
  );
}
