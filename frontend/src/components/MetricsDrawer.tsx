import { useEffect, useState } from 'react';
import { Activity, BookOpen, Check, Plus, RefreshCw, SlidersHorizontal, Sparkles, Trash2, X } from 'lucide-react';
import { getObservabilitySummary } from '../api';
import type {
  MetricDefinition,
  MetricDefinitionInput,
  ObservabilitySummary,
  SemanticPresetPack,
  WorkspacePreferences,
  WorkspacePreferencesInput,
} from '../types';

interface MetricsDrawerProps {
  sessionId: string | null;
  metrics: MetricDefinition[];
  presets: SemanticPresetPack[];
  preferences: WorkspacePreferences;
  saving: boolean;
  error: string | null;
  busy: boolean;
  onClose: () => void;
  onUpsertMetric: (metricId: string, body: MetricDefinitionInput) => Promise<void>;
  onDeleteMetric: (metricId: string) => Promise<void>;
  onApplyPreset: (packId: string) => Promise<void>;
  onSavePreferences: (body: WorkspacePreferencesInput) => Promise<void>;
}

const ROUTE_LABELS: Record<'auto' | 'dsl' | 'python', string> = {
  auto: '自动选择',
  dsl: '确定性 DSL',
  python: '沙箱 Python',
};

function slugifyMetricId(name: string): string {
  const ascii = name
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, '_')
    .replace(/^[^a-z]+/, '')
    .slice(0, 48);
  return ascii || `biz.metric_${Date.now().toString(36).slice(-4)}`;
}

function fmtDurationMs(ms: number | null): string {
  if (ms === null || !Number.isFinite(ms)) return '—';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

function fmtPct(ratio: number | null): string {
  if (ratio === null || !Number.isFinite(ratio)) return '—';
  return `${(ratio * 100).toFixed(1)}%`;
}

export default function MetricsDrawer({
  sessionId,
  metrics,
  presets,
  preferences,
  saving,
  error,
  busy,
  onClose,
  onUpsertMetric,
  onDeleteMetric,
  onApplyPreset,
  onSavePreferences,
}: MetricsDrawerProps) {
  const [tab, setTab] = useState<'metrics' | 'presets' | 'preferences' | 'observability'>(
    metrics.length > 0 ? 'metrics' : 'presets',
  );
  const [obsScope, setObsScope] = useState<'session' | 'workspace'>(sessionId ? 'session' : 'workspace');
  const [obsDays, setObsDays] = useState<number>(7);
  const [obsData, setObsData] = useState<ObservabilitySummary | null>(null);
  const [obsLoading, setObsLoading] = useState(false);
  const [obsError, setObsError] = useState<string | null>(null);
  const [obsRefreshTick, setObsRefreshTick] = useState(0);

  useEffect(() => {
    if (tab !== 'observability') return;
    let cancelled = false;
    setObsLoading(true);
    setObsError(null);
    const effectiveScope = obsScope === 'session' && !sessionId ? 'workspace' : obsScope;
    void getObservabilitySummary(sessionId, { scope: effectiveScope, days: obsDays, recentLimit: 15 })
      .then((res) => {
        if (!cancelled) setObsData(res);
      })
      .catch((err) => {
        if (!cancelled) setObsError(err instanceof Error ? err.message : '加载运行观测指标失败');
      })
      .finally(() => {
        if (!cancelled) setObsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [tab, obsScope, obsDays, sessionId, obsRefreshTick]);
  const [prefScale, setPrefScale] = useState<'raw' | 'wan'>(preferences.default_unit_scale);
  const [prefGrain, setPrefGrain] = useState<'auto' | 'day' | 'week' | 'month' | 'quarter'>(
    preferences.preferred_date_grain,
  );
  const [prefExcludeRefunded, setPrefExcludeRefunded] = useState<boolean>(
    preferences.default_exclude_refunded,
  );
  const [prefNotesText, setPrefNotesText] = useState<string>(preferences.custom_notes.join('\n'));
  const [creating, setCreating] = useState(false);
  const [metricId, setMetricId] = useState('');
  const [name, setName] = useState('');
  const [aliasesText, setAliasesText] = useState('');
  const [formula, setFormula] = useState('');
  const [filtersHint, setFiltersHint] = useState('');
  const [unit, setUnit] = useState('');
  const [recommendedRoute, setRecommendedRoute] = useState<'auto' | 'dsl' | 'python'>('auto');
  const [notes, setNotes] = useState('');
  const [formError, setFormError] = useState<string | null>(null);

  const resetForm = () => {
    setMetricId('');
    setName('');
    setAliasesText('');
    setFormula('');
    setFiltersHint('');
    setUnit('');
    setRecommendedRoute('auto');
    setNotes('');
    setFormError(null);
  };

  const openEdit = (item: MetricDefinition) => {
    setTab('metrics');
    setCreating(true);
    setMetricId(item.metric_id);
    setName(item.name);
    setAliasesText(item.aliases.join(', '));
    setFormula(item.formula);
    setFiltersHint(item.filters_hint ?? '');
    setUnit(item.unit ?? '');
    setRecommendedRoute(item.recommended_route ?? 'auto');
    setNotes(item.notes ?? '');
    setFormError(null);
  };

  const handleSave = async (event: React.FormEvent) => {
    event.preventDefault();
    const cleanName = name.trim();
    const cleanFormula = formula.trim();
    const cleanId = (metricId.trim() || slugifyMetricId(cleanName)).toLowerCase();
    if (!cleanName || !cleanFormula) {
      setFormError('请填写指标名称和计算公式');
      return;
    }
    if (!/^[a-z][a-z0-9._-]{0,63}$/.test(cleanId)) {
      setFormError('指标 ID 需以小写字母开头，仅含小写字母、数字、点、下划线或短横线');
      return;
    }
    setFormError(null);
    const aliases = aliasesText
      .split(/[,，、/]/)
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 12);
    await onUpsertMetric(cleanId, {
      name: cleanName,
      aliases,
      formula: cleanFormula,
      filters_hint: filtersHint.trim() || null,
      recommended_route: recommendedRoute,
      unit: unit.trim() || null,
      notes: notes.trim() || null,
    });
    resetForm();
    setCreating(false);
  };

  return (
    <div className="dp-drawer-shell">
      <aside className="dp-drawer" aria-label="业务语义口径库">
        <div className="dp-drawer-head">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <BookOpen size={16} color="var(--dp-ink)" />
            <h2 className="dp-drawer-title">业务语义口径</h2>
          </div>
          <button
            type="button"
            className="dp-icon-btn"
            onClick={onClose}
            aria-label="关闭抽屉"
            title="关闭"
          >
            <X size={18} />
          </button>
        </div>

        <div style={{ padding: '0 18px 12px' }}>
          <p style={{ fontSize: 12, color: 'var(--dp-muted)', margin: '0 0 10px', lineHeight: 1.5 }}>
            在这里定义的业务指标公式与筛选规则会自动注入规划器、多步归因与沙箱代码生成，并在结果审计卡片中留痕。
          </p>
          <div className="dp-segmented" style={{ width: '100%' }}>
            <button
              type="button"
              className={`dp-seg-btn ${tab === 'metrics' ? 'is-active' : ''}`}
              style={{ flex: 1 }}
              onClick={() => setTab('metrics')}
            >
              口径 ({metrics.length})
            </button>
            <button
              type="button"
              className={`dp-seg-btn ${tab === 'presets' ? 'is-active' : ''}`}
              style={{ flex: 1 }}
              onClick={() => setTab('presets')}
            >
              预设 ({presets.length})
            </button>
            <button
              type="button"
              className={`dp-seg-btn ${tab === 'preferences' ? 'is-active' : ''}`}
              style={{ flex: 1 }}
              onClick={() => setTab('preferences')}
            >
              偏好记忆
            </button>
            <button
              type="button"
              className={`dp-seg-btn ${tab === 'observability' ? 'is-active' : ''}`}
              style={{ flex: 1 }}
              onClick={() => setTab('observability')}
            >
              运行观测
            </button>
          </div>
        </div>

        <div className="dp-drawer-body">
          {error && <div className="dp-banner is-error">{error}</div>}
          {formError && <div className="dp-banner is-error">{formError}</div>}

          {tab === 'metrics' ? (
            <>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                <span style={{ fontSize: 12, color: 'var(--dp-muted)' }}>
                  命中问题关键词时自动生效
                </span>
                <button
                  type="button"
                  className="dp-pill-btn"
                  disabled={saving || busy}
                  onClick={() => {
                    if (creating) {
                      resetForm();
                      setCreating(false);
                    } else {
                      resetForm();
                      setCreating(true);
                    }
                  }}
                >
                  <Plus size={13} />
                  <span>{creating ? '收起表单' : '新增指标'}</span>
                </button>
              </div>

              {creating && (
                <form
                  onSubmit={(e) => void handleSave(e)}
                  style={{
                    border: '1px solid var(--dp-border)',
                    borderRadius: 12,
                    padding: 12,
                    marginBottom: 12,
                    background: 'var(--dp-surface)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 8,
                  }}
                >
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                    <label style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
                      <span>指标名称 *</span>
                      <input
                        className="dp-input"
                        placeholder="例如：毛利率"
                        value={name}
                        onChange={(e) => setName(e.target.value)}
                        maxLength={64}
                      />
                    </label>
                    <label style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
                      <span>指标 ID</span>
                      <input
                        className="dp-input"
                        placeholder="例如：biz.gross_margin"
                        value={metricId}
                        onChange={(e) => setMetricId(e.target.value)}
                        maxLength={64}
                      />
                    </label>
                  </div>
                  <label style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
                    <span>计算公式 *</span>
                    <input
                      className="dp-input"
                      placeholder="例如：(sum(net_amount) - sum(cost_amount)) / sum(net_amount)"
                      value={formula}
                      onChange={(e) => setFormula(e.target.value)}
                      maxLength={256}
                    />
                  </label>
                  <label style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
                    <span>默认筛选口径</span>
                    <input
                      className="dp-input"
                      placeholder="例如：is_refunded = false"
                      value={filtersHint}
                      onChange={(e) => setFiltersHint(e.target.value)}
                      maxLength={160}
                    />
                  </label>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 90px 110px', gap: 8 }}>
                    <label style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
                      <span>同义词（逗号分隔）</span>
                      <input
                        className="dp-input"
                        placeholder="GM%, 毛利占比"
                        value={aliasesText}
                        onChange={(e) => setAliasesText(e.target.value)}
                      />
                    </label>
                    <label style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
                      <span>单位</span>
                      <input
                        className="dp-input"
                        placeholder="% / CNY"
                        value={unit}
                        onChange={(e) => setUnit(e.target.value)}
                        maxLength={24}
                      />
                    </label>
                    <label style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
                      <span>建议路径</span>
                      <select
                        className="dp-input"
                        value={recommendedRoute}
                        onChange={(e) => setRecommendedRoute(e.target.value as 'auto' | 'dsl' | 'python')}
                      >
                        <option value="auto">自动</option>
                        <option value="dsl">DSL</option>
                        <option value="python">Python</option>
                      </select>
                    </label>
                  </div>
                  <label style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
                    <span>口径备注</span>
                    <input
                      className="dp-input"
                      placeholder="例如：聚合后相除，分母为 0 返回 null"
                      value={notes}
                      onChange={(e) => setNotes(e.target.value)}
                      maxLength={240}
                    />
                  </label>
                  <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 4 }}>
                    <button
                      type="button"
                      className="dp-pill-btn"
                      onClick={() => {
                        resetForm();
                        setCreating(false);
                      }}
                    >
                      取消
                    </button>
                    <button type="submit" className="dp-pill-btn is-active" disabled={saving}>
                      <Check size={13} />
                      <span>{saving ? '保存中…' : '保存口径'}</span>
                    </button>
                  </div>
                </form>
              )}

              {metrics.length === 0 ? (
                <div
                  style={{
                    border: '1px dashed var(--dp-border)',
                    borderRadius: 12,
                    padding: '22px 16px',
                    textAlign: 'center',
                    color: 'var(--dp-muted)',
                    fontSize: 13,
                  }}
                >
                  <p style={{ margin: '0 0 10px' }}>当前会话尚未配置自定义业务口径</p>
                  <button
                    type="button"
                    className="dp-pill-btn"
                    onClick={() => setTab('presets')}
                  >
                    <Sparkles size={13} />
                    <span>去一键导入行业预设口径</span>
                  </button>
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {metrics.map((item) => (
                    <div
                      key={item.metric_id}
                      style={{
                        border: '1px solid var(--dp-border)',
                        borderRadius: 12,
                        padding: 12,
                        background: 'var(--dp-bg)',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 8 }}>
                        <div>
                          <div style={{ fontWeight: 600, fontSize: 13.5, color: 'var(--dp-ink)' }}>
                            {item.name}
                            {item.unit && (
                              <span style={{ marginLeft: 6, fontSize: 11, color: 'var(--dp-muted)', fontWeight: 400 }}>
                                ({item.unit})
                              </span>
                            )}
                          </div>
                          <div style={{ fontSize: 11, color: 'var(--dp-muted)', fontFamily: 'monospace' }}>
                            semantic:{item.metric_id} · {ROUTE_LABELS[item.recommended_route ?? 'auto']}
                          </div>
                        </div>
                        <div style={{ display: 'flex', gap: 4 }}>
                          <button
                            type="button"
                            className="dp-pill-btn"
                            style={{ padding: '3px 8px', fontSize: 11 }}
                            disabled={saving}
                            onClick={() => openEdit(item)}
                          >
                            编辑
                          </button>
                          <button
                            type="button"
                            className="dp-icon-btn"
                            aria-label={`删除 ${item.name}`}
                            disabled={saving}
                            onClick={() => void onDeleteMetric(item.metric_id)}
                          >
                            <Trash2 size={14} />
                          </button>
                        </div>
                      </div>
                      <div style={{ fontSize: 12.5, marginTop: 6, color: 'var(--dp-ink)' }}>
                        <strong>公式：</strong>
                        {item.formula}
                      </div>
                      {item.filters_hint && (
                        <div style={{ fontSize: 12, marginTop: 4, color: 'var(--dp-muted)' }}>
                          <strong>筛选：</strong>
                          {item.filters_hint}
                        </div>
                      )}
                      {item.notes && (
                        <div style={{ fontSize: 11.5, marginTop: 4, color: 'var(--dp-muted)' }}>
                          {item.notes}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </>
          ) : tab === 'presets' ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              {presets.map((pack) => (
                <div
                  key={pack.pack_id}
                  style={{
                    border: '1px solid var(--dp-border)',
                    borderRadius: 12,
                    padding: 14,
                    background: 'var(--dp-bg)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                    <div style={{ fontWeight: 600, fontSize: 14, color: 'var(--dp-ink)' }}>{pack.title}</div>
                    <button
                      type="button"
                      className="dp-pill-btn is-active"
                      disabled={saving || busy}
                      onClick={async () => {
                        await onApplyPreset(pack.pack_id);
                        setTab('metrics');
                      }}
                    >
                      <Sparkles size={13} />
                      <span>一键导入 ({pack.metrics.length})</span>
                    </button>
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--dp-muted)', margin: '6px 0 10px', lineHeight: 1.5 }}>
                    {pack.description}
                  </p>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {pack.metrics.map((m) => (
                      <span
                        key={m.metric_id}
                        style={{
                          fontSize: 11.5,
                          padding: '3px 8px',
                          borderRadius: 999,
                          background: 'var(--dp-surface)',
                          border: '1px solid var(--dp-border)',
                          color: 'var(--dp-ink)',
                        }}
                        title={m.formula}
                      >
                        {m.name}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          ) : tab === 'preferences' ? (
            <form
              onSubmit={async (e) => {
                e.preventDefault();
                const custom_notes = prefNotesText
                  .split(/\r?\n/)
                  .map((s) => s.trim())
                  .filter(Boolean)
                  .slice(0, 8);
                await onSavePreferences({
                  default_unit_scale: prefScale,
                  preferred_date_grain: prefGrain,
                  default_exclude_refunded: prefExcludeRefunded,
                  custom_notes,
                });
              }}
              style={{ display: 'flex', flexDirection: 'column', gap: 14 }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--dp-muted)' }}>
                <SlidersHorizontal size={13} />
                <span>跨会话生效的显式分析偏好（所有筛选与口径仍在审计卡片中透明展示）</span>
              </div>

              <label style={{ fontSize: 12.5, display: 'flex', flexDirection: 'column', gap: 5 }}>
                <span>默认数值展示尺度</span>
                <select
                  className="dp-input"
                  value={prefScale}
                  onChange={(e) => setPrefScale(e.target.value as 'raw' | 'wan')}
                >
                  <option value="raw">精确原值</option>
                  <option value="wan">万元视图</option>
                </select>
              </label>

              <label style={{ fontSize: 12.5, display: 'flex', flexDirection: 'column', gap: 5 }}>
                <span>时间趋势默认汇总粒度</span>
                <select
                  className="dp-input"
                  value={prefGrain}
                  onChange={(e) =>
                    setPrefGrain(e.target.value as 'auto' | 'day' | 'week' | 'month' | 'quarter')
                  }
                >
                  <option value="auto">自动按问题决定</option>
                  <option value="day">按天 (day)</option>
                  <option value="week">按周 (ISO week)</option>
                  <option value="month">按月 (month)</option>
                  <option value="quarter">按季度 (quarter)</option>
                </select>
              </label>

              <label style={{ fontSize: 12.5, display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
                <input
                  type="checkbox"
                  checked={prefExcludeRefunded}
                  onChange={(e) => setPrefExcludeRefunded(e.target.checked)}
                />
                <span>销售额统计默认优先排除已退款订单</span>
              </label>

              <label style={{ fontSize: 12.5, display: 'flex', flexDirection: 'column', gap: 5 }}>
                <span>自定义分析习惯（每行 1 条，最多 8 条）</span>
                <textarea
                  className="dp-input"
                  rows={4}
                  placeholder={'例如：\n多维诊断优先按渠道与品类拆解\n关注异常退款率和低毛利品类'}
                  value={prefNotesText}
                  onChange={(e) => setPrefNotesText(e.target.value)}
                  style={{ resize: 'vertical', fontFamily: 'inherit' }}
                />
              </label>

              <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                <button
                  type="button"
                  className="dp-pill-btn"
                  disabled={saving}
                  onClick={async () => {
                    setPrefScale('raw');
                    setPrefGrain('auto');
                    setPrefExcludeRefunded(false);
                    setPrefNotesText('');
                    await onSavePreferences({
                      default_unit_scale: 'raw',
                      preferred_date_grain: 'auto',
                      default_exclude_refunded: false,
                      custom_notes: [],
                    });
                  }}
                >
                  恢复默认
                </button>
                <button type="submit" className="dp-pill-btn is-active" disabled={saving}>
                  <Check size={13} />
                  <span>{saving ? '保存中…' : '保存偏好'}</span>
                </button>
              </div>
            </form>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--dp-muted)' }}>
                  <Activity size={13} />
                  <span>LLM 遥测、缓存命中与延迟分布</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <select
                    className="dp-input"
                    style={{ width: 'auto', padding: '4px 8px', fontSize: 12 }}
                    value={obsScope}
                    onChange={(e) => setObsScope(e.target.value as 'session' | 'workspace')}
                  >
                    {sessionId && <option value="session">当前会话</option>}
                    <option value="workspace">全局工作区</option>
                  </select>
                  <select
                    className="dp-input"
                    style={{ width: 'auto', padding: '4px 8px', fontSize: 12 }}
                    value={obsDays}
                    onChange={(e) => setObsDays(Number(e.target.value))}
                  >
                    <option value={7}>近 7 天</option>
                    <option value={30}>近 30 天</option>
                    <option value={0}>全部</option>
                  </select>
                  <button
                    type="button"
                    className="dp-pill-btn"
                    disabled={obsLoading}
                    onClick={() => setObsRefreshTick((n) => n + 1)}
                    title="刷新观测数据"
                  >
                    <RefreshCw size={12} />
                  </button>
                </div>
              </div>

              {obsError && <div className="dp-banner is-error">{obsError}</div>}

              {obsLoading && !obsData ? (
                <div style={{ fontSize: 12, color: 'var(--dp-muted)', padding: '16px 0', textAlign: 'center' }}>
                  正在聚合遥测指标…
                </div>
              ) : obsData ? (
                <>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                    <div style={{ border: '1px solid var(--dp-border)', borderRadius: 10, padding: 10, background: 'var(--dp-surface)' }}>
                      <div style={{ fontSize: 11, color: 'var(--dp-muted)' }}>运行成功率</div>
                      <div style={{ fontSize: 18, fontWeight: 600, marginTop: 2 }}>
                        {fmtPct(obsData.runs.success_rate)}
                      </div>
                      <div style={{ fontSize: 11, color: 'var(--dp-muted)', marginTop: 2 }}>
                        成功 {obsData.runs.succeeded} / 总计 {obsData.runs.total}
                        {obsData.runs.failed > 0 ? ` · 失败 ${obsData.runs.failed}` : ''}
                      </div>
                    </div>

                    <div style={{ border: '1px solid var(--dp-border)', borderRadius: 10, padding: 10, background: 'var(--dp-surface)' }}>
                      <div style={{ fontSize: 11, color: 'var(--dp-muted)', whiteSpace: 'nowrap' }}>Prompt Cache 命中率</div>
                      <div style={{ fontSize: 18, fontWeight: 600, marginTop: 2 }}>
                        {fmtPct(obsData.tokens_and_cost.prompt_cache_hit_rate)}
                      </div>
                      <div style={{ fontSize: 11, color: 'var(--dp-muted)', marginTop: 2 }}>
                        缓存 {obsData.tokens_and_cost.total_cached_input_tokens.toLocaleString()} / 输入{' '}
                        {obsData.tokens_and_cost.total_input_tokens.toLocaleString()}
                      </div>
                    </div>

                    <div style={{ border: '1px solid var(--dp-border)', borderRadius: 10, padding: 10, background: 'var(--dp-surface)' }}>
                      <div style={{ fontSize: 11, color: 'var(--dp-muted)', whiteSpace: 'nowrap' }}>端到端耗时 (P50 / P95)</div>
                      <div style={{ fontSize: 14, fontWeight: 600, marginTop: 5, whiteSpace: 'nowrap' }}>
                        {fmtDurationMs(obsData.latency_ms.overall.p50)} / {fmtDurationMs(obsData.latency_ms.overall.p95)}
                      </div>
                      <div style={{ fontSize: 11, color: 'var(--dp-muted)', marginTop: 2 }}>
                        单轮 {fmtDurationMs(obsData.latency_ms.single_turn.p50)} · 归因{' '}
                        {fmtDurationMs(obsData.latency_ms.investigation.p50)}
                      </div>
                    </div>

                    <div style={{ border: '1px solid var(--dp-border)', borderRadius: 10, padding: 10, background: 'var(--dp-surface)' }}>
                      <div style={{ fontSize: 11, color: 'var(--dp-muted)' }}>Token 费用与调用</div>
                      <div style={{ fontSize: 16, fontWeight: 600, marginTop: 3 }}>
                        ${obsData.tokens_and_cost.total_cost_usd.toFixed(4)}
                      </div>
                      <div style={{ fontSize: 11, color: 'var(--dp-muted)', marginTop: 2 }}>
                        {obsData.tokens_and_cost.total_model_calls} 次调用 · 均 {obsData.tokens_and_cost.avg_calls_per_run}/次
                        {obsData.tokens_and_cost.self_heal_calls > 0
                          ? ` · 自愈 ${obsData.tokens_and_cost.self_heal_calls}`
                          : ''}
                      </div>
                    </div>
                  </div>

                  {Object.keys(obsData.runs.by_route).length > 0 && (
                    <div style={{ border: '1px solid var(--dp-border)', borderRadius: 10, padding: 10 }}>
                      <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 6 }}>执行路径分布</div>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                        {Object.entries(obsData.runs.by_route).map(([route, count]) => (
                          <span key={route} className="dp-badge">
                            {route}: {count}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {Object.keys(obsData.runs.failures_by_code).length > 0 && (
                    <div style={{ border: '1px solid var(--dp-border)', borderRadius: 10, padding: 10 }}>
                      <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 6 }}>失败原因分布</div>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                        {Object.entries(obsData.runs.failures_by_code).map(([code, count]) => (
                          <span key={code} className="dp-badge is-warn">
                            {code}: {count}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  <div style={{ border: '1px solid var(--dp-border)', borderRadius: 10, padding: 10 }}>
                    <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 6 }}>
                      最近运行明细 ({obsData.recent_runs.length})
                    </div>
                    {obsData.recent_runs.length === 0 ? (
                      <div style={{ fontSize: 12, color: 'var(--dp-muted)' }}>当前筛选范围内暂无运行记录。</div>
                    ) : (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                        {obsData.recent_runs.map((item) => (
                          <div
                            key={item.run_id}
                            style={{
                              border: '1px solid var(--dp-border)',
                              borderRadius: 8,
                              padding: '7px 9px',
                              fontSize: 11.5,
                              background: 'var(--dp-surface)',
                            }}
                          >
                            <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, alignItems: 'center' }}>
                              <span
                                style={{
                                  fontWeight: 500,
                                  overflow: 'hidden',
                                  textOverflow: 'ellipsis',
                                  whiteSpace: 'nowrap',
                                }}
                                title={item.question}
                              >
                                {item.question || item.run_id}
                              </span>
                              <span
                                className={`dp-badge ${item.status === 'SUCCEEDED' ? '' : 'is-warn'}`}
                                style={{ flexShrink: 0 }}
                              >
                                {item.route} · {item.status}
                              </span>
                            </div>
                            <div style={{ fontSize: 11, color: 'var(--dp-muted)', marginTop: 4, display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                              <span>耗时 {fmtDurationMs(item.duration_ms)}</span>
                              <span>调用 {item.model_calls}</span>
                              <span>缓存 {fmtPct(item.cache_hit_rate)}</span>
                              <span>${item.cost_usd.toFixed(4)}</span>
                              {item.error_code && <span>错误: {item.error_code}</span>}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </>
              ) : null}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
