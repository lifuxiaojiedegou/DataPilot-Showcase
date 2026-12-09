import { useMemo, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  Layers,
  Loader2,
  Sparkles,
  XCircle,
} from 'lucide-react';
import { runBriefUrl } from '../api';
import type { InvestigationReport, InvestigationStepResult, RunEventRecord } from '../types';
import { formatCellValue, formatExactNumber, isNumericValue, parseNumericValue } from '../utils';

interface InvestigationCardProps {
  sessionId?: string;
  runId?: string;
  investigation: InvestigationReport | null;
  liveEvents: RunEventRecord[];
  isLiveRunning: boolean;
  busy: boolean;
  onQuickAsk?: (question: string) => void;
}

interface LiveStepItem {
  step_index: number;
  title: string;
  rationale: string;
  state: 'running' | 'completed' | 'empty' | 'failed';
  route?: 'dsl' | 'python';
  basis_text?: string;
  row_count?: number;
  elapsed_ms?: number;
}

function deriveLiveProgress(events: RunEventRecord[]): {
  steps: LiveStepItem[];
  synthesizing: boolean;
  maxSteps: number;
} {
  const byIndex = new Map<number, LiveStepItem>();
  let synthesizing = false;
  let maxSteps = 4;

  for (const ev of events) {
    if (ev.state !== 'INVESTIGATE') continue;
    const payload = (ev.payload ?? {}) as Record<string, unknown>;
    if (typeof payload.max_steps === 'number') {
      maxSteps = payload.max_steps;
    }
    if (ev.event_type === 'step_start' && typeof payload.step_index === 'number') {
      byIndex.set(payload.step_index, {
        step_index: payload.step_index,
        title: String(payload.title ?? `步骤 ${payload.step_index}`),
        rationale: String(payload.rationale ?? ''),
        state: 'running',
        route: payload.route === 'python' ? 'python' : 'dsl',
      });
    } else if (ev.event_type === 'step_done' && typeof payload.step_index === 'number') {
      const status = String(payload.status ?? 'completed');
      byIndex.set(payload.step_index, {
        step_index: payload.step_index,
        title: String(payload.title ?? `步骤 ${payload.step_index}`),
        rationale: String(payload.rationale ?? ''),
        state: status === 'failed' ? 'failed' : status === 'empty' ? 'empty' : 'completed',
        route: payload.route === 'python' ? 'python' : 'dsl',
        basis_text: typeof payload.basis_text === 'string' ? payload.basis_text : undefined,
        row_count: typeof payload.row_count === 'number' ? payload.row_count : undefined,
        elapsed_ms: typeof payload.elapsed_ms === 'number' ? payload.elapsed_ms : undefined,
      });
    } else if (ev.event_type === 'synthesize_start') {
      synthesizing = true;
    }
  }

  const steps = Array.from(byIndex.values()).sort((a, b) => a.step_index - b.step_index);
  return { steps, synthesizing, maxSteps };
}

function formatStepElapsed(ms?: number): string {
  if (!ms || ms <= 0) return '';
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`;
}

export default function InvestigationCard({
  sessionId,
  runId,
  investigation,
  liveEvents,
  isLiveRunning,
  busy,
  onQuickAsk,
}: InvestigationCardProps) {
  const [expandedSteps, setExpandedSteps] = useState<Record<number, boolean>>({});
  const [highlightedStep, setHighlightedStep] = useState<number | null>(null);

  const liveProgress = useMemo(() => deriveLiveProgress(liveEvents), [liveEvents]);

  const toggleStep = (idx: number) => {
    setExpandedSteps((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  const jumpToStep = (idx: number) => {
    setExpandedSteps((prev) => ({ ...prev, [idx]: true }));
    setHighlightedStep(idx);
    window.setTimeout(() => {
      setHighlightedStep((cur) => (cur === idx ? null : cur));
    }, 1800);
  };

  if (isLiveRunning && !investigation) {
    return (
      <div className="dp-inv-card" aria-label="多步自主归因进行中">
        <div className="dp-inv-live-bar">
          <Loader2 size={15} className="dp-spin" color="var(--dp-ink)" />
          <span>
            {liveProgress.synthesizing
              ? '正在汇总已验核证据并生成归因结论…'
              : `正在自主拆解并验证多步分析（最多 ${liveProgress.maxSteps} 步）…`}
          </span>
        </div>

        <div className="dp-inv-steps">
          {liveProgress.steps.length === 0 ? (
            <div className="dp-inv-step-row is-running">
              <Loader2 size={13} className="dp-spin" />
              <span>正在规划第 1 步验证查询…</span>
            </div>
          ) : (
            liveProgress.steps.map((step) => (
              <div key={step.step_index} className={`dp-inv-step-row is-${step.state}`}>
                {step.state === 'running' ? (
                  <Loader2 size={14} className="dp-spin" color="var(--dp-ink)" />
                ) : step.state === 'failed' ? (
                  <XCircle size={14} color="var(--dp-red)" />
                ) : step.state === 'empty' ? (
                  <AlertCircle size={14} color="var(--dp-amber)" />
                ) : (
                  <CheckCircle2 size={14} color="var(--dp-green)" />
                )}
                <div className="dp-inv-step-row-text">
                  <div className="dp-inv-step-title">
                    <span className="dp-inv-step-num">步骤 {step.step_index}</span>
                    {step.route === 'python' && (
                      <span className="dp-chip is-amber" style={{ fontSize: 10.5, padding: '1px 6px' }}>
                        沙箱 Python
                      </span>
                    )}
                    <span>{step.title}</span>
                  </div>
                  {step.rationale && <div className="dp-inv-step-rationale">{step.rationale}</div>}
                  {step.basis_text && (
                    <div className="dp-inv-step-meta">
                      {step.basis_text}
                      {step.elapsed_ms ? ` · ${formatStepElapsed(step.elapsed_ms)}` : ''}
                    </div>
                  )}
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    );
  }

  if (!investigation) return null;

  const verifiedSteps = investigation.steps.filter((s) => s.status !== 'failed');
  const verifiedCount = verifiedSteps.length;
  const pythonStepCount = verifiedSteps.filter((s) => s.route === 'python').length;
  const dslStepCount = verifiedCount - pythonStepCount;
  const isAuditedMix =
    pythonStepCount > 0 || investigation.verification_level === 'sandbox_audited';
  const trustLabel =
    pythonStepCount > 0
      ? dslStepCount > 0
        ? `多步自主归因 · ${dslStepCount} 步 DSL + ${pythonStepCount} 步沙箱 Python`
        : `多步自主归因 · ${pythonStepCount} 步沙箱 Python 审计`
      : `多步自主归因 · ${verifiedCount} 步已验核 DSL`;

  return (
    <div className="dp-inv-card" aria-label="多步自主归因报告">
      {/* Trust Header */}
      <div className="dp-inv-header">
        <span className={`dp-verified-pill ${isAuditedMix ? 'is-audit' : ''}`}>
          <Layers size={13} />
          <span>{trustLabel}</span>
        </span>
        <span className="dp-inv-header-meta" style={{ display: 'inline-flex', alignItems: 'center', gap: 10 }}>
          <span>
            {investigation.model ? `${investigation.model} · ` : ''}
            {formatStepElapsed(investigation.total_elapsed_ms)}
          </span>
          {sessionId && runId && (
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <a
                className="dp-ghost-link"
                href={runBriefUrl(sessionId, runId, 'markdown')}
                download
                title="导出 Markdown 审计简报"
              >
                <Download size={12} />
                <span>MD</span>
              </a>
              <a
                className="dp-ghost-link"
                href={runBriefUrl(sessionId, runId, 'html')}
                download
                title="导出可打印 HTML 审计报告"
              >
                <Download size={12} />
                <span>HTML</span>
              </a>
            </span>
          )}
        </span>
      </div>

      {/* Executive Hero Summary */}
      <div className="dp-inv-hero">
        <h3 className="dp-inv-headline">{investigation.headline}</h3>
        <p className="dp-inv-summary">{investigation.summary}</p>
        {investigation.rag_sources && investigation.rag_sources.length > 0 && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 10 }}>
            {investigation.rag_sources.map((src) => {
              const isSemantic = src.startsWith('semantic:');
              const label = isSemantic ? src.slice('semantic:'.length) : src;
              return (
                <span
                  key={src}
                  style={{
                    fontSize: 11,
                    padding: '2px 8px',
                    borderRadius: 999,
                    background: isSemantic ? 'rgba(0, 113, 227, 0.08)' : 'rgba(0, 0, 0, 0.05)',
                    color: isSemantic ? '#0071e3' : 'var(--dp-muted)',
                    fontWeight: 500,
                  }}
                >
                  {isSemantic ? `业务口径 · ${label}` : `词典 · ${label}`}
                </span>
              );
            })}
          </div>
        )}
      </div>

      {/* Findings with Interactive Step Citations */}
      {investigation.findings.length > 0 && (
        <div className="dp-inv-section">
          <div className="dp-inv-section-title">核心归因发现</div>
          <ol className="dp-inv-findings">
            {investigation.findings.map((finding, idx) => (
              <li key={idx} className="dp-inv-finding-item">
                <span>{finding.claim}</span>
                {finding.evidence_steps.length > 0 && (
                  <span className="dp-inv-cite-group">
                    {finding.evidence_steps.map((stepIdx) => (
                      <button
                        key={stepIdx}
                        type="button"
                        className="dp-inv-cite-btn"
                        onClick={() => jumpToStep(stepIdx)}
                        title={`展开查看步骤 ${stepIdx} 的已验核证据`}
                      >
                        步骤 {stepIdx}
                      </button>
                    ))}
                  </span>
                )}
              </li>
            ))}
          </ol>
        </div>
      )}

      {/* Actionable Business Recommendations */}
      {investigation.recommendations && investigation.recommendations.length > 0 && (
        <div className="dp-inv-section">
          <div className="dp-inv-section-title" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
            <Sparkles size={13} color="#047857" />
            <span>业务改进建议</span>
          </div>
          <ol className="dp-inv-recs">
            {investigation.recommendations.map((rec, idx) => (
              <li key={idx} className="dp-inv-rec-item">
                {rec}
              </li>
            ))}
          </ol>
        </div>
      )}

      {/* Caveats */}
      {investigation.caveats.length > 0 && (
        <div className="dp-inv-caveats">
          {investigation.caveats.map((note, idx) => (
            <div key={idx} className="dp-inv-caveat-line">
              <AlertCircle size={13} />
              <span>{note}</span>
            </div>
          ))}
        </div>
      )}

      {/* Verified Steps Accordion */}
      <div className="dp-inv-section">
        <div className="dp-inv-section-title">
          已验核探索步骤（点击展开数据与口径）
        </div>
        <div className="dp-inv-steps">
          {investigation.steps.map((step: InvestigationStepResult) => {
            const open = Boolean(expandedSteps[step.step_index]);
            const highlighted = highlightedStep === step.step_index;
            return (
              <div
                key={step.step_index}
                className={`dp-inv-step-item ${highlighted ? 'is-highlighted' : ''}`}
              >
                <button
                  type="button"
                  className="dp-inv-step-toggle"
                  aria-expanded={open}
                  onClick={() => toggleStep(step.step_index)}
                >
                  <span className="dp-inv-step-toggle-left">
                    {open ? (
                      <ChevronDown size={14} color="var(--dp-muted)" />
                    ) : (
                      <ChevronRight size={14} color="var(--dp-muted)" />
                    )}
                    {step.status === 'failed' ? (
                      <XCircle size={14} color="var(--dp-red)" />
                    ) : step.status === 'empty' ? (
                      <AlertCircle size={14} color="var(--dp-amber)" />
                    ) : (
                      <CheckCircle2 size={14} color="var(--dp-green)" />
                    )}
                    <span className="dp-inv-step-num">步骤 {step.step_index}</span>
                    {step.route === 'python' && (
                      <span className="dp-chip is-amber" style={{ fontSize: 10.5, padding: '1px 6px' }}>
                        沙箱 Python
                      </span>
                    )}
                    <span className="dp-inv-step-title-text">{step.title}</span>
                  </span>
                  <span className="dp-inv-step-toggle-meta">
                    {step.status === 'completed'
                      ? `${step.row_count} 行 · ${formatStepElapsed(step.elapsed_ms)}`
                      : step.status === 'empty'
                        ? '0 行'
                        : step.error_code ?? '已跳过'}
                  </span>
                </button>

                {open && (
                  <div className="dp-inv-step-body">
                    <div className="dp-inv-step-rationale">探索意图：{step.rationale}</div>
                    {step.basis_text && (
                      <div className="dp-inv-step-basis">{step.basis_text}</div>
                    )}

                    {step.metrics.length > 0 && (
                      <div className="dp-inv-metric-row">
                        {step.metrics.map((m, mIdx) => {
                          const display =
                            parseNumericValue(m.value) !== null
                              ? formatExactNumber(m.value)
                              : formatCellValue(m.value);
                          return (
                            <div key={mIdx} className="dp-inv-metric-chip">
                              <span className="dp-inv-metric-k">{m.name ?? '指标'}</span>
                              <span className="dp-inv-metric-v">
                                {display}
                                {m.unit ? ` ${m.unit}` : ''}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {step.table_columns.length > 0 && step.table_rows.length > 0 && (
                      <div className="dp-table-wrap" style={{ marginTop: 6 }}>
                        <table className="dp-table">
                          <thead>
                            <tr>
                              {step.table_columns.map((col) => (
                                <th key={col}>
                                  {col}
                                  {step.table_units[col] ? ` (${step.table_units[col]})` : ''}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {step.table_rows.map((row, rIdx) => (
                              <tr key={rIdx}>
                                {step.table_columns.map((col) => {
                                  const val = row[col];
                                  const numeric = isNumericValue(val);
                                  return (
                                    <td key={col} className={numeric ? 'is-num' : ''}>
                                      {numeric ? formatExactNumber(val) : formatCellValue(val)}
                                    </td>
                                  );
                                })}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {step.plan_sha256 && (
                      <div className="dp-inv-step-hash">
                        计划 SHA-256: <code>{step.plan_sha256.slice(0, 16)}…</code>
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Discovery-Driven Next Questions */}
      {investigation.next_questions.length > 0 && onQuickAsk && (
        <div className="dp-suggest-row dp-suggest-footer" aria-label="深入追问建议">
          <span className="dp-suggest-label">深入追问：</span>
          {investigation.next_questions.map((q) => (
            <button
              key={q}
              type="button"
              className="dp-suggest-chip"
              disabled={busy}
              onClick={() => onQuickAsk(q)}
            >
              <Sparkles size={12} />
              <span>{q}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
