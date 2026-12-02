import { CheckCircle2, ShieldAlert, X } from 'lucide-react';
import type { RowEvidenceResult } from '../types';
import { formatCellValue, formatRowKeyLabel, renderBasisLines } from '../utils';

export interface ActiveEvidenceContext {
  runId: string;
  artifactId: string;
  rowKey: string | unknown[];
  rowKeyToken?: string;
  rowLabel: string;
  page: number;
  rowIndex: number;
  loading: boolean;
  error: string | null;
  data: RowEvidenceResult | null;
}

interface EvidenceDrawerProps {
  context: ActiveEvidenceContext;
  columnLabels?: Record<string, string>;
  busy: boolean;
  onClose: () => void;
  onReturnToRow: () => void;
  onFollowupRow: () => void;
}

export default function EvidenceDrawer({
  context,
  columnLabels,
  busy,
  onClose,
  onReturnToRow,
  onFollowupRow,
}: EvidenceDrawerProps) {
  const { data, loading, error } = context;
  const titleLabel = data ? formatRowKeyLabel(data.row_key) : context.rowLabel;
  const isVerifiedDsl = data?.verification_level === 'verified_dsl';
  const basisLines = data ? renderBasisLines(data.basis_card, columnLabels) : [];

  return (
    <div className="dp-drawer-shell">
      <aside className="dp-drawer" aria-label="行级证据抽屉">
        <div className="dp-drawer-head">
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8, minWidth: 0 }}>
            <h2 className="dp-drawer-title">行级证据 · {titleLabel}</h2>
            {data && (
              <div>
                <span className={`dp-verified-pill ${isVerifiedDsl ? '' : 'is-audit'}`}>
                  {isVerifiedDsl ? <CheckCircle2 size={14} /> : <ShieldAlert size={14} />}
                  <span>{isVerifiedDsl ? '已验核 DSL' : '沙箱审计'}</span>
                </span>
              </div>
            )}
          </div>
          <button
            type="button"
            className="dp-icon-btn"
            onClick={onClose}
            aria-label="关闭行级证据"
            title="关闭"
          >
            <X size={18} />
          </button>
        </div>

        <div className="dp-drawer-body">
          {loading && (
            <div className="dp-hint-box">正在从已发布工件读取该行证据（零模型调用、零容器启动）…</div>
          )}

          {error && <div className="dp-banner is-error">{error}</div>}

          {data && !loading && (
            <>
              <div className="dp-kv-list">
                {Object.entries(data.values).map(([k, v]) => (
                  <div key={k} className="dp-kv-row">
                    <span className="dp-kv-k">{k}</span>
                    <span className="dp-kv-v">{formatCellValue(v)}</span>
                  </div>
                ))}
              </div>

              <div>
                <div className="dp-section-label">筛选口径与分母定义</div>
                <div className="dp-basis-list">
                  {basisLines.map(([label, val]) => (
                    <div key={label} className="dp-basis-row">
                      <span className="dp-basis-key">{label}</span>
                      <span className="dp-basis-val">{val}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <div className="dp-section-label">执行血缘</div>
                <p className="dp-section-text">
                  路径：{data.replay_summary.route === 'dsl' ? '确定性 DSL' : '隔离沙箱 Python'} · 来源步骤{' '}
                  <code style={{ fontFamily: 'var(--dp-mono)', fontSize: 12 }}>
                    {data.replay_summary.source_step_id}
                  </code>
                </p>
                {data.verification_level === 'sandbox_audited' && (
                  <p className="dp-section-text" style={{ marginTop: 6, color: 'var(--dp-amber)' }}>
                    说明：该结果来自沙箱审计路径（Route B），本行证据读取自已签章发布表，不触发独立复算。
                  </p>
                )}
              </div>
            </>
          )}
        </div>

        <div className="dp-drawer-footer">
          <button
            type="button"
            className="dp-btn-primary"
            disabled={busy || loading}
            onClick={onFollowupRow}
          >
            追问这一行
          </button>
          <button type="button" className="dp-btn-secondary" onClick={onReturnToRow}>
            返回该行
          </button>
        </div>
      </aside>
    </div>
  );
}
