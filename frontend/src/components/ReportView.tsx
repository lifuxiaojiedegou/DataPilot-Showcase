import { useEffect, useRef, useState } from 'react';
import { BarChart3, CheckCircle2, FileSearch, LayoutDashboard, RefreshCw, Table2 } from 'lucide-react';
import { artifactUrl, getRowEvidence, getRunTable, getRunTrace } from '../api';
import type {
  BasisCard,
  BoundaryAnswer,
  CompletedAnswer,
  PaginatedTableResponse,
  RowEvidenceResult,
  RunDetailResponse,
  RunTraceResponse,
} from '../types';

type ResultTab = 'overview' | 'table' | 'chart' | 'evidence';

interface ReportViewProps {
  sessionId: string;
  run: RunDetailResponse;
  onReplay: (runId: string) => void;
  onRowFollowup: (params: {
    runId: string;
    artifactId: string;
    rowKey: string | unknown[];
    rowKeyToken?: string;
    label: string;
  }) => void;
  busy: boolean;
}

const TAB_LIST: { id: ResultTab; label: string }[] = [
  { id: 'overview', label: '概览' },
  { id: 'table', label: '结果表' },
  { id: 'chart', label: '图表' },
  { id: 'evidence', label: '证据与复现' },
];

function isBoundaryAnswer(answer: CompletedAnswer | BoundaryAnswer | null): answer is BoundaryAnswer {
  return Boolean(answer && 'outcome' in answer);
}

function isCompletedAnswer(answer: CompletedAnswer | BoundaryAnswer | null): answer is CompletedAnswer {
  return Boolean(answer && 'blocks' in answer);
}

function formatCellValue(value: unknown): string {
  if (value === null || value === undefined) return '— (空)';
  if (typeof value === 'boolean') return value ? '是' : '否';
  if (typeof value === 'number') {
    return Number.isInteger(value)
      ? value.toLocaleString('zh-CN')
      : value.toLocaleString('zh-CN', { maximumFractionDigits: 6 });
  }
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function isNumericValue(value: unknown): boolean {
  if (typeof value === 'number') return true;
  if (typeof value === 'string') return /^-?\d+(?:\.\d+)?$/.test(value.trim());
  return false;
}

function renderBasisLines(basis: BasisCard): [string, string][] {
  const rows: [string, string][] = [];
  if (basis.filters.length) {
    rows.push([
      '筛选条件',
      basis.filters.map((f) => `${f.column_id} ${f.operator} ${f.value ?? ''}`.trim()).join('；'),
    ]);
  } else {
    rows.push(['筛选条件', '无显式筛选']);
  }
  if (basis.deduplication) {
    rows.push([
      '去重规则',
      `键 ${basis.deduplication.keys.join('、')}，保留 ${basis.deduplication.keep === 'first' ? '首行' : '末行'}`,
    ]);
  }
  if (basis.alignment) {
    const a = basis.alignment;
    rows.push([
      '跨表对齐',
      `${a.mode}（${a.left_time} vs ${a.right_time}${a.tolerance_calendar_days !== null ? `，容差 ${a.tolerance_calendar_days} 天` : ''}）`,
    ]);
  }
  if (basis.denominator) {
    rows.push(['分母口径', basis.denominator]);
  }
  if (basis.annualization_k !== null) {
    rows.push(['年化因子 K', String(basis.annualization_k)]);
  }
  if (basis.warning_codes.length) {
    rows.push(['高危/口径提示', basis.warning_codes.join('、')]);
  }
  if (basis.rag_sources && basis.rag_sources.length) {
    rows.push(['词典引用来源', basis.rag_sources.join('、')]);
  }
  return rows;
}

function extractRowKey(row: Record<string, unknown>, keyColumns: string[]): string | unknown[] {
  if (keyColumns.length === 1) {
    const value = row[keyColumns[0]];
    if (typeof value === 'string' && value.length > 0) {
      return value;
    }
    return [value];
  }
  if (keyColumns.length > 1) {
    return keyColumns.map((col) => row[col]);
  }
  if (typeof row.row_key === 'string' && row.row_key.length > 0) {
    return row.row_key;
  }
  if (Array.isArray(row.row_key) && row.row_key.length > 0) {
    return row.row_key;
  }
  const firstKey = Object.keys(row)[0];
  return firstKey ? String(row[firstKey] ?? '') : '';
}

export default function ReportView({
  sessionId,
  run,
  onReplay,
  onRowFollowup,
  busy,
}: ReportViewProps) {
  const [tab, setTab] = useState<ResultTab>('overview');
  const [tableData, setTableData] = useState<PaginatedTableResponse | null>(null);
  const [tablePage, setTablePage] = useState(1);
  const [tableLoading, setTableLoading] = useState(false);
  const [tableError, setTableError] = useState<string | null>(null);
  const [selectedRowEvidence, setSelectedRowEvidence] = useState<RowEvidenceResult | null>(null);
  const [returnRowContext, setReturnRowContext] = useState<{ page: number; rowIndex: number } | null>(null);
  const [traceData, setTraceData] = useState<RunTraceResponse | null>(null);
  const [evidenceError, setEvidenceError] = useState<string | null>(null);

  const tabRefs = useRef<Record<ResultTab, HTMLButtonElement | null>>({
    overview: null,
    table: null,
    chart: null,
    evidence: null,
  });
  const rowButtonRefs = useRef<Record<number, HTMLButtonElement | null>>({});

  const hasTableArtifact = Boolean(
    run.manifest && (run.manifest.tables.length > 0 || run.artifacts.some((a) => a.name === 'table.json')),
  );
  const hasChartArtifact = Boolean(
    run.manifest && (run.manifest.charts.length > 0 || run.artifacts.some((a) => a.name === 'chart.png')),
  );

  // Reset tab to overview whenever viewing a different run
  useEffect(() => {
    setTab('overview');
    setTableData(null);
    setTablePage(1);
    setTableError(null);
    setSelectedRowEvidence(run.row_evidence ?? null);
    setReturnRowContext(null);
    setTraceData(null);
    setEvidenceError(null);
  }, [run.run_id, run.row_evidence]);

  useEffect(() => {
    if (tab !== 'table' || !hasTableArtifact) return;
    let cancelled = false;
    setTableLoading(true);
    setTableError(null);
    getRunTable(sessionId, run.run_id, { page: tablePage, page_size: 50 })
      .then((res) => {
        if (!cancelled) setTableData(res);
      })
      .catch((err: unknown) => {
        if (!cancelled) setTableError(err instanceof Error ? err.message : '加载结果表失败');
      })
      .finally(() => {
        if (!cancelled) setTableLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [tab, hasTableArtifact, sessionId, run.run_id, tablePage]);

  useEffect(() => {
    if (tab !== 'evidence') return;
    let cancelled = false;
    getRunTrace(sessionId, run.run_id)
      .then((res) => {
        if (!cancelled) setTraceData(res);
      })
      .catch(() => {
        // non-fatal
      });
    return () => {
      cancelled = true;
    };
  }, [tab, sessionId, run.run_id]);

  const handleTabKeyDown = (e: React.KeyboardEvent, currentIndex: number) => {
    let nextIndex = currentIndex;
    if (e.key === 'ArrowRight') nextIndex = (currentIndex + 1) % TAB_LIST.length;
    else if (e.key === 'ArrowLeft') nextIndex = (currentIndex - 1 + TAB_LIST.length) % TAB_LIST.length;
    else if (e.key === 'Home') nextIndex = 0;
    else if (e.key === 'End') nextIndex = TAB_LIST.length - 1;
    else return;
    e.preventDefault();
    const nextTab = TAB_LIST[nextIndex].id;
    setTab(nextTab);
    tabRefs.current[nextTab]?.focus();
  };

  const handleInspectRow = async (row: Record<string, unknown>, rowIndex: number) => {
    if (!tableData) return;
    const rowKey = extractRowKey(row, tableData.key_columns);
    const rowKeyToken = tableData.row_key_tokens?.[rowIndex];
    setEvidenceError(null);
    try {
      const evidence = await getRowEvidence(
        sessionId,
        run.run_id,
        tableData.artifact_id,
        rowKey,
        undefined,
        rowKeyToken,
      );
      setSelectedRowEvidence(evidence);
      setReturnRowContext({ page: tableData.page, rowIndex });
      setTab('evidence');
    } catch (err: unknown) {
      setEvidenceError(err instanceof Error ? err.message : '读取行级证据失败');
      setTab('evidence');
    }
  };

  const handleReturnToRow = () => {
    if (!returnRowContext) return;
    setTablePage(returnRowContext.page);
    setTab('table');
    const targetIdx = returnRowContext.rowIndex;
    window.setTimeout(() => {
      rowButtonRefs.current[targetIdx]?.focus();
    }, 80);
  };

  const verificationLabel =
    run.verification_level === 'verified_dsl'
      ? 'DSL 已验证 (verified_dsl)'
      : run.verification_level === 'sandbox_audited'
        ? '沙箱已审计 (sandbox_audited)'
        : run.route === 'row_followup'
          ? '已发布证据回查 (0 容器)'
          : null;

  const verificationDesc =
    run.verification_level === 'verified_dsl'
      ? '受审 DSL 计划基于冻结输入执行一次，可按相同版本重放。'
      : run.verification_level === 'sandbox_audited'
        ? '已核验输出结构、数据来源与获准不变量，自定义公式未独立复算。'
        : null;

  const primaryMetric = run.manifest?.metrics?.[0] ?? null;

  return (
    <div>
      <div className="ar-report-head">
        <div>
          <div className="ar-row">
            <h3 className="ar-report-title">{run.question || '分析报告'}</h3>
            {verificationLabel && (
              <span
                className="ar-status"
                data-kind={run.verification_level === 'verified_dsl' ? 'good' : 'warn'}
              >
                {verificationLabel}
              </span>
            )}
          </div>
          <p className="ar-caption" style={{ marginTop: 4 }}>
            运行标识 <span className="ar-identifier">{run.run_id}</span>
            {run.parent_run_id && (
              <>
                {' · '}继承自 <span className="ar-identifier">{run.parent_run_id}</span>
              </>
            )}
            {verificationDesc && <> · {verificationDesc}</>}
          </p>
        </div>
        <div className="ar-row">
          {run.route !== 'row_followup' && run.question && (
            <button
              type="button"
              className="ar-button"
              disabled={busy}
              onClick={() => onReplay(run.run_id)}
            >
              <RefreshCw size={14} aria-hidden="true" />
              重放为新运行
            </button>
          )}
        </div>
      </div>

      {run.stale_inputs && (
        <div className="ar-alert" data-kind="warn" role="status">
          <strong>此报告使用上次运行的数据</strong>
          <span className="ar-sub">
            当前会话选用的数据集版本或解析配置已发生变化，请重新运行分析以获取最新口径结果。
          </span>
        </div>
      )}

      {run.status === 'FAILED' || run.status === 'CANCELLED' || run.status === 'INTERRUPTED' ? (
        <div className="ar-alert" data-kind={run.status === 'FAILED' ? 'bad' : 'warn'} role="alert">
          <strong>
            {run.status === 'CANCELLED'
              ? '运行已取消'
              : run.status === 'INTERRUPTED'
                ? '运行在重启清场时中断'
                : `运行失败 · ${run.error_code ?? 'INFRA_ERROR'}`}
          </strong>
          <p className="ar-sub">{run.error_hint || '仅展示该状态下获准返回的诊断信息。'}</p>
        </div>
      ) : null}

      {isBoundaryAnswer(run.answer) && (
        <div className="ar-alert" data-kind="warn" role="status">
          <strong>
            分析边界 · {run.answer.outcome.status} / {run.answer.outcome.reason_code}
          </strong>
          <p className="ar-sub">
            {run.answer.details.missing_fields?.length
              ? `缺少字段：${run.answer.details.missing_fields.join('、')}`
              : run.answer.details.matched_rows === 0
                ? '当前筛选条件下匹配行数为 0。'
                : run.answer.details.clarification_fields?.length
                  ? `待确认口径字段：${run.answer.details.clarification_fields.join('、')}`
                  : '该问题命中受控分析边界，未生成无证估计值。'}
          </p>
        </div>
      )}

      <div className="ar-tabs" role="tablist" aria-label="报告视图切换">
        {TAB_LIST.map((item, idx) => {
          const selected = tab === item.id;
          const Icon =
            item.id === 'overview'
              ? LayoutDashboard
              : item.id === 'table'
                ? Table2
                : item.id === 'chart'
                  ? BarChart3
                  : FileSearch;
          return (
            <button
              key={item.id}
              ref={(node) => {
                tabRefs.current[item.id] = node;
              }}
              type="button"
              role="tab"
              id={`tab-${item.id}`}
              aria-selected={selected}
              aria-controls={`panel-${item.id}`}
              tabIndex={selected ? 0 : -1}
              className="ar-link"
              onClick={() => setTab(item.id)}
              onKeyDown={(e) => handleTabKeyDown(e, idx)}
            >
              <Icon size={17} aria-hidden="true" />
              {item.label}
            </button>
          );
        })}
      </div>

      {/* Overview panel */}
      <div
        id="panel-overview"
        role="tabpanel"
        aria-labelledby="tab-overview"
        hidden={tab !== 'overview'}
        style={{ paddingTop: 12 }}
      >
        {primaryMetric && (
          <div className="ar-metric">
            <div className="ar-caption">核心指标 · {primaryMetric.metric_id}</div>
            <div className="ar-number-row">
              <span className="ar-number">
                {formatCellValue(primaryMetric.canonical_value ?? primaryMetric.value)}
              </span>
              {primaryMetric.unit && <span className="ar-unit">{primaryMetric.unit}</span>}
            </div>
          </div>
        )}

        {isCompletedAnswer(run.answer) && (
          <div className="ar-stack" style={{ marginTop: 12 }}>
            {run.answer.blocks.map((block) => (
              <div key={block.claim_id} className="ar-drawer" style={{ marginTop: 0 }}>
                <div className="ar-row ar-between">
                  <h4>陈述 · {block.claim_id}</h4>
                  <span className="ar-caption">{block.evidence.length} 条证据引用</span>
                </div>
                <p style={{ marginTop: 6 }}>{block.text}</p>
              </div>
            ))}
          </div>
        )}

        {run.basis_card && (
          <div className="ar-method">
            <h4>默认展开口径卡（BasisCard）</h4>
            <dl className="ar-evidence">
              {renderBasisLines(run.basis_card).map(([label, value]) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd>{value}</dd>
                </div>
              ))}
            </dl>
          </div>
        )}
      </div>

      {/* Table panel */}
      <div
        id="panel-table"
        role="tabpanel"
        aria-labelledby="tab-table"
        hidden={tab !== 'table'}
        style={{ paddingTop: 12 }}
      >
        {!hasTableArtifact ? (
          <p className="ar-sub">本次运行未发布表格产物（可查看概览中的标量指标或口径卡）。</p>
        ) : tableLoading ? (
          <p className="ar-sub">正在核验 SHA-256 并加载结果表…</p>
        ) : tableError ? (
          <p className="ar-inline-error" role="alert">
            {tableError}
          </p>
        ) : tableData ? (
          <>
            <div className="ar-row ar-between">
              <span className="ar-caption">
                第 {(tableData.page - 1) * tableData.page_size + 1}–
                {Math.min(tableData.page * tableData.page_size, tableData.total_rows)} 条，共{' '}
                {tableData.total_rows} 条{tableData.truncated ? '（已按发布上限截断）' : ''}
              </span>
              <div className="ar-row">
                <button
                  type="button"
                  className="ar-button"
                  disabled={tableData.page <= 1}
                  onClick={() => setTablePage((p) => Math.max(1, p - 1))}
                >
                  上一页
                </button>
                <button
                  type="button"
                  className="ar-button"
                  disabled={tableData.page * tableData.page_size >= tableData.total_rows}
                  onClick={() => setTablePage((p) => p + 1)}
                >
                  下一页
                </button>
              </div>
            </div>

            <div className="ar-table-wrap">
              {(() => {
                const cols = Array.isArray(tableData.columns)
                  ? tableData.columns
                  : Object.keys(tableData.columns as Record<string, unknown>);
                const numericCols = new Set(
                  cols.filter((col) => {
                    const nonNull = tableData.rows
                      .map((r) => r[col])
                      .filter((v) => v !== null && v !== undefined);
                    return nonNull.length > 0 && nonNull.every(isNumericValue);
                  }),
                );
                return (
                  <table className="ar-result-table">
                    <thead>
                      <tr>
                        {cols.map((col) => {
                          const numeric = numericCols.has(col);
                          const unit = tableData.units?.[col];
                          return (
                            <th key={col} scope="col" className={numeric ? 'ar-numeric' : undefined}>
                              {col}
                              {unit ? ` (${unit})` : ''}
                            </th>
                          );
                        })}
                        <th scope="col" className="ar-table-actions">
                          查证与追问
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {tableData.rows.map((row, rowIdx) => {
                        const rowKey = extractRowKey(row, tableData.key_columns);
                        const rowLabel = Array.isArray(rowKey) ? rowKey.join(' / ') : String(rowKey);
                        return (
                          <tr key={`${rowLabel}-${rowIdx}`}>
                            {cols.map((col) => {
                              const val = row[col];
                              return (
                                <td key={col} className={numericCols.has(col) ? 'ar-numeric' : undefined}>
                                  {formatCellValue(val)}
                                </td>
                              );
                            })}
                            <td className="ar-table-actions">
                              <div className="ar-table-action-group">
                                <button
                                  ref={(node) => {
                                    rowButtonRefs.current[rowIdx] = node;
                                  }}
                                  type="button"
                                  className="ar-link"
                                  onClick={() => handleInspectRow(row, rowIdx)}
                                >
                                  查看证据
                                </button>
                                <button
                                  type="button"
                                  className="ar-link"
                                  disabled={busy}
                                  onClick={() =>
                                    onRowFollowup({
                                      runId: run.run_id,
                                      artifactId: tableData.artifact_id,
                                      rowKey,
                                      rowKeyToken: tableData.row_key_tokens?.[rowIdx],
                                      label: rowLabel,
                                    })
                                  }
                                >
                                  追问此行
                                </button>
                              </div>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                );
              })()}
            </div>
          </>
        ) : null}
      </div>

      {/* Chart panel */}
      <div
        id="panel-chart"
        role="tabpanel"
        aria-labelledby="tab-chart"
        hidden={tab !== 'chart'}
        style={{ paddingTop: 12 }}
      >
        {hasChartArtifact ? (
          <div>
            <p className="ar-caption">
              图表由独立容器在数据校验通过后渲染生成，与结果表共享同一次运行证据。
            </p>
            <img
              className="ar-chart-img"
              src={artifactUrl(sessionId, run.run_id, 'chart.png')}
              alt={`${run.question || '分析'} 可视化图表`}
            />
          </div>
        ) : (
          <p className="ar-sub">本次运行未生成图表产物，可通过「概览」或「结果表」核对数值。</p>
        )}
      </div>

      {/* Evidence & Replay panel */}
      <div
        id="panel-evidence"
        role="tabpanel"
        aria-labelledby="tab-evidence"
        hidden={tab !== 'evidence'}
        style={{ paddingTop: 12 }}
      >
        {returnRowContext && (
          <div style={{ marginBottom: 10 }}>
            <button type="button" className="ar-button" onClick={handleReturnToRow}>
              ← 返回该行（第 {returnRowContext.page} 页）
            </button>
          </div>
        )}

        {evidenceError && (
          <p className="ar-inline-error" role="alert">
            {evidenceError}
          </p>
        )}

        {selectedRowEvidence && (
          <div className="ar-drawer" style={{ marginTop: 0, marginBottom: 12 }}>
            <div className="ar-row ar-between">
              <h4>
                <CheckCircle2 size={15} aria-hidden="true" style={{ verticalAlign: '-2px', marginRight: 5 }} />
                单行已核验证据（行键：{JSON.stringify(selectedRowEvidence.row_key)}）
              </h4>
              <span className="ar-status" data-kind="good">
                零容器回查 · SHA-256 已验
              </span>
            </div>
            <dl className="ar-evidence" style={{ marginTop: 8 }}>
              {Object.entries(selectedRowEvidence.values).map(([col, val]) => (
                <div key={col}>
                  <dt>{col}</dt>
                  <dd className="ar-identifier">{formatCellValue(val)}</dd>
                </div>
              ))}
              <div>
                <dt>证据引用</dt>
                <dd className="ar-identifier">
                  {selectedRowEvidence.evidence
                    .map((e) => `${e.run_id}:${e.artifact_id}#${e.entry_id}.${e.column_id ?? '*'}`)
                    .join(' · ')}
                </dd>
              </div>
            </dl>
          </div>
        )}

        <h4>已登记产物与复现清单（不含原始输入文件）</h4>
        {run.artifacts.length > 0 ? (
          <div className="ar-table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">产物名</th>
                  <th scope="col">SHA-256</th>
                  <th scope="col" className="ar-numeric">
                    大小
                  </th>
                  <th scope="col">操作</th>
                </tr>
              </thead>
              <tbody>
                {run.artifacts.map((art) => (
                  <tr key={art.name}>
                    <td className="ar-identifier">{art.name}</td>
                    <td className="ar-identifier">{art.sha256.slice(0, 16)}…</td>
                    <td className="ar-numeric">{art.size_bytes.toLocaleString('zh-CN')} B</td>
                    <td>
                      <a
                        className="ar-link"
                        href={artifactUrl(sessionId, run.run_id, art.name)}
                        target="_blank"
                        rel="noreferrer"
                      >
                        打开/下载
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="ar-sub" style={{ marginTop: 6 }}>
            本次运行无已登记产物文件。
          </p>
        )}

        {run.replay_summary && (
          <div className="ar-method">
            <h4>冻结计划 / 复现清单摘要</h4>
            <pre className="ar-json">{JSON.stringify(run.replay_summary, null, 2)}</pre>
          </div>
        )}

        {traceData && traceData.events.length > 0 && (
          <div className="ar-method">
            <h4>执行事件轨迹（{traceData.events.length} 条）</h4>
            <pre className="ar-json">{JSON.stringify(traceData.events, null, 2)}</pre>
          </div>
        )}
      </div>
    </div>
  );
}
