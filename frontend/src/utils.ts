import type {
  BasisCard,
  BoundaryAnswer,
  CompletedAnswer,
  DatasetView,
  FilterRule,
  PaginatedTableResponse,
  RunEventRecord,
  SessionInfo,
} from './types';

export const STAGE_STEPS = [
  { key: 'PROFILE', label: '探查输入', nodes: ['PROFILE'] },
  { key: 'PLAN', label: '规划与口径校验', nodes: ['PLAN', 'CLARIFY', 'CODEGEN'] },
  { key: 'EXEC', label: '隔离沙箱执行', nodes: ['DSL_RUN', 'SANDBOX_RUN', 'SELF_HEAL', 'FOLLOWUP'] },
  { key: 'VERIFY', label: '验核与发布', nodes: ['VERIFY', 'SYNTHESIZE'] },
] as const;

export function isBoundaryAnswer(
  answer: CompletedAnswer | BoundaryAnswer | null,
): answer is BoundaryAnswer {
  return Boolean(answer && 'outcome' in answer);
}

export function isCompletedAnswer(
  answer: CompletedAnswer | BoundaryAnswer | null,
): answer is CompletedAnswer {
  return Boolean(answer && 'blocks' in answer);
}

export function computeStageState(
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

export function nextSessionTitle(list: SessionInfo[]): string {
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

export function sessionDisplayTitle(session: SessionInfo, index?: number): string {
  const trimmed = (session.title ?? '').trim();
  if (trimmed) return trimmed;
  if (index !== undefined) return `会话 ${index + 1}`;
  return `会话 ${session.session_id.slice(0, 8)}`;
}

export function formatCellValue(value: unknown): string {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'boolean') return value ? '是' : '否';
  if (typeof value === 'number') {
    return Number.isInteger(value)
      ? value.toLocaleString('zh-CN')
      : value.toLocaleString('zh-CN', { maximumFractionDigits: 6 });
  }
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

export function isNumericValue(value: unknown): boolean {
  if (typeof value === 'number') return Number.isFinite(value);
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (/^[+-]?0[0-9]+$/.test(trimmed)) return false;
    return /^[+-]?\d+(?:\.\d+)?%?$/.test(trimmed);
  }
  return false;
}

export interface CanonicalDecimal {
  sign: 1 | -1;
  digits: string;
  scale: number;
}

const CANONICAL_DEC_RE = /^([+-])?(?:(\d+)(?:\.(\d+))?|\.(\d+))(?:[eE]([+-]?\d+))?$/;

export function parseCanonicalDecimal(val: unknown): CanonicalDecimal | null {
  let raw: string;
  if (typeof val === 'number') {
    if (!Number.isFinite(val)) return null;
    raw = String(val);
  } else if (typeof val === 'string') {
    raw = val.trim();
    if (!raw || /^[+-]?0[0-9]+$/.test(raw) || raw.endsWith('%')) return null;
  } else {
    return null;
  }
  const match = CANONICAL_DEC_RE.exec(raw);
  if (!match) return null;
  const sign: 1 | -1 = match[1] === '-' ? -1 : 1;
  const intPart = match[2] ?? '0';
  const fracPart = match[3] ?? match[4] ?? '';
  const exp = match[5] ? Number.parseInt(match[5], 10) : 0;
  if (!Number.isSafeInteger(exp) || Math.abs(exp) > 1000) return null;

  const combined = `${intPart}${fracPart}`.replace(/^0+/, '') || '0';
  if (combined === '0') {
    return { sign: 1, digits: '0', scale: 0 };
  }
  const rawScale = fracPart.length - exp;
  if (rawScale < 0) {
    return { sign, digits: `${combined}${'0'.repeat(-rawScale)}`, scale: 0 };
  }
  return { sign, digits: combined, scale: rawScale };
}

export function compareCanonicalDecimals(a: CanonicalDecimal, b: CanonicalDecimal): number {
  if (a.digits === '0' && b.digits === '0') return 0;
  if (a.sign !== b.sign) return a.sign - b.sign;
  const maxScale = Math.max(a.scale, b.scale);
  const aScaled = BigInt(`${a.digits}${'0'.repeat(maxScale - a.scale)}`);
  const bScaled = BigInt(`${b.digits}${'0'.repeat(maxScale - b.scale)}`);
  if (aScaled === bScaled) return 0;
  const magCmp = aScaled < bScaled ? -1 : 1;
  return a.sign * magCmp;
}

export function parseNumericValue(val: unknown): number | null {
  const dec = parseCanonicalDecimal(val);
  if (!dec) return null;
  const raw = typeof val === 'number' ? val : Number(String(val).trim());
  return Number.isFinite(raw) ? raw : null;
}

const RATIO_OR_RATE_UNIT_RE = /(%|\bbp\b|\bbps\b|pct|percent|ratio|pp|基点|百分点|率|倍|\/|／)/i;
const NON_MONETARY_UNIT_RE = /(次|笔|条|件|人|家|天|日|月|年|\brows?\b|\bcount\b)/i;
const MONETARY_UNIT_RE = /(cny|rmb|usd|eur|hkd|jpy|gbp|元|圆|人民币|美元|港币|港元)/i;
const NON_MONETARY_NAME_RE = /(rate|ratio|margin|pct|percent|roe|roa|count|qty|quantity|num|rows|days|months|years|index|seq|id|code|率|占比|比重|同比|环比|增幅|个数|数量|笔数|单数|次数|天数|序号|编号|编码)/i;
const MONETARY_NAME_RE = /(amount|revenue|sales|gmv|profit|cost|price|income|balance|cash|asset|equity|liability|ebitda|spend|fee|tax|net_?sales|gross_?profit|销售额|金额|营收|营业收入|收入|利润|净利|毛利|成本|费用|单价|总额|成交额|回款|现金|资产|负债|权益)/i;

export function isMonetaryColumn(
  name: string,
  unit?: string | null,
  currency?: string | null,
): boolean {
  const trimmedUnit = unit?.trim() ?? '';
  const trimmedCurrency = currency?.trim() ?? '';
  if (trimmedUnit) {
    if (RATIO_OR_RATE_UNIT_RE.test(trimmedUnit)) return false;
    if (MONETARY_UNIT_RE.test(trimmedUnit)) return true;
    if (NON_MONETARY_UNIT_RE.test(trimmedUnit)) return false;
    return false;
  }
  if (trimmedCurrency) return true;
  if (NON_MONETARY_NAME_RE.test(name)) return false;
  return MONETARY_NAME_RE.test(name);
}

export function formatExactNumber(val: unknown): string {
  if (val === null || val === undefined) return '—';
  const raw = typeof val === 'number' ? String(val) : String(val).trim();
  if (!/^[+-]?\d+(\.\d+)?$/.test(raw)) {
    return raw;
  }
  const sign = raw.startsWith('-') || raw.startsWith('+') ? raw[0] : '';
  const body = sign ? raw.slice(1) : raw;
  const [intPart, fracPart] = body.split('.');
  const grouped = intPart.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return fracPart !== undefined ? `${sign}${grouped}.${fracPart}` : `${sign}${grouped}`;
}

export function formatWanNumber(val: unknown): { display: string; exact: string } | null {
  const dec = parseCanonicalDecimal(val);
  if (!dec) return null;
  const wanScale = dec.scale + 4;
  const drop = wanScale - 2; // always >= 2 since dec.scale >= 0
  const unscaled = BigInt(dec.digits);
  const divisor = 10n ** BigInt(drop);
  let roundedCents = unscaled / divisor;
  const remainder = unscaled % divisor;
  if (remainder * 2n >= divisor) {
    roundedCents += 1n;
  }
  const padded = roundedCents.toString().padStart(3, '0');
  const intPart = padded.slice(0, -2);
  const fracPart = padded.slice(-2);
  const grouped = intPart.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  const signPrefix = dec.sign < 0 && roundedCents > 0n ? '-' : '';
  return {
    display: `${signPrefix}${grouped}.${fracPart}`,
    exact: formatExactNumber(val),
  };
}

export interface TableColumnScaleMeta {
  hasNumeric: boolean;
  isMonetary: boolean;
  useWan: boolean;
  unit?: string | null;
  headerUnit?: string | null;
}

export function resolveTableColumnScaling(
  columns: string[],
  rows: Array<Record<string, unknown>>,
  units: Record<string, string | null | undefined>,
  displayScale: 'exact' | 'wan',
): Record<string, TableColumnScaleMeta> {
  const meta: Record<string, TableColumnScaleMeta> = {};
  for (const col of columns) {
    const unit = units[col];
    const hasNumeric = rows.some((row) => isNumericValue(row[col]));
    const isMonetary = hasNumeric && isMonetaryColumn(col, unit);
    const useWan = displayScale === 'wan' && isMonetary;
    const headerUnit = useWan ? (unit ? `万元 · ${unit}` : '万元') : unit;
    meta[col] = { hasNumeric, isMonetary, useWan, unit, headerUnit };
  }
  return meta;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatDuration(startIso: string | null, endIso: string | null): string | null {
  if (!startIso || !endIso) return null;
  const start = Date.parse(startIso);
  const end = Date.parse(endIso);
  if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) return null;
  const sec = (end - start) / 1000;
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const min = Math.floor(sec / 60);
  const rem = Math.round(sec % 60);
  return `${min}m ${rem}s`;
}

export function formatTimeShort(iso: string | null | undefined): string {
  if (!iso) return '';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
}

export function extractRowKey(row: Record<string, unknown>, keyColumns: string[]): string | unknown[] {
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

export function formatRowKeyLabel(rowKey: string | unknown[]): string {
  if (Array.isArray(rowKey)) {
    return rowKey.map((item) => formatCellValue(item)).join(' / ');
  }
  return String(rowKey);
}

export function buildColumnLabelMap(
  datasets: DatasetView[],
  runColumnLabels?: Record<string, string> | null,
): Record<string, string> {
  if (runColumnLabels && Object.keys(runColumnLabels).length > 0) {
    const resolved: Record<string, string> = {};
    for (const [key, label] of Object.entries(runColumnLabels)) {
      if (label && label.trim()) {
        resolved[key] = label.trim();
      }
    }
    return resolved;
  }

  const merged: Record<string, string> = {};
  const bareCandidates = new Map<string, Set<string>>();

  for (const ds of datasets) {
    const cols = ds.cached_profile?.columns ?? [];
    for (const col of cols) {
      const label = (col.label ?? '').trim();
      if (!label) continue;
      merged[`${ds.dataset_id}.${col.id}`] = label;
      let set = bareCandidates.get(col.id);
      if (!set) {
        set = new Set<string>();
        bareCandidates.set(col.id, set);
      }
      set.add(label);
    }
  }

  for (const [colId, labels] of bareCandidates.entries()) {
    if (labels.size === 1) {
      merged[colId] = Array.from(labels)[0];
    }
  }

  return merged;
}

function resolveColumnName(columnId: string, columnLabels?: Record<string, string>): string {
  if (!columnLabels) return columnId;
  const direct = columnLabels[columnId];
  if (direct) return direct;
  if (columnId.includes('.')) {
    const bare = columnId.split('.').pop();
    if (bare && columnLabels[bare]) return columnLabels[bare];
  }
  return columnId;
}

function formatFilterValue(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (Array.isArray(value)) {
    return value.map((item) => formatFilterValue(item)).join('、');
  }
  if (typeof value === 'boolean') return value ? '是' : '否';
  return String(value);
}

function formatFilterRule(rule: FilterRule, columnLabels?: Record<string, string>): string {
  const col = resolveColumnName(rule.column_id, columnLabels);
  const val = formatFilterValue(rule.value);
  switch (rule.operator) {
    case 'eq':
      return `${col} 等于 ${val}`;
    case 'ne':
    case 'neq':
      return `${col} 不等于 ${val}`;
    case 'gt':
      return `${col} 大于 ${val}`;
    case 'gte':
      return `${col} 大于等于 ${val}`;
    case 'lt':
      return `${col} 小于 ${val}`;
    case 'lte':
      return `${col} 小于等于 ${val}`;
    case 'in':
      return `${col} 属于 ${val}`;
    case 'not_in':
      return `${col} 不属于 ${val}`;
    case 'is_null':
      return `${col} 为空`;
    case 'is_not_null':
      return `${col} 不为空`;
    case 'contains':
      return `${col} 包含 ${val}`;
    case 'starts_with':
      return `${col} 以 ${val} 开头`;
    case 'ends_with':
      return `${col} 以 ${val} 结尾`;
    default:
      return `${col} ${rule.operator} ${val}`.trim();
  }
}

export function renderBasisLines(
  basis: BasisCard,
  columnLabels?: Record<string, string>,
): [string, string][] {
  const rows: [string, string][] = [];
  if (basis.filters.length) {
    rows.push([
      '筛选条件',
      basis.filters.map((f) => formatFilterRule(f, columnLabels)).join('；'),
    ]);
  } else {
    rows.push(['筛选条件', '无显式筛选']);
  }
  if (basis.deduplication) {
    const dedup = basis.deduplication;
    const keys = dedup.keys.map((k) => resolveColumnName(k, columnLabels)).join('、');
    const orderBy = dedup.order_by ?? [];
    const keepFirst = dedup.keep === 'first';
    let dedupText: string;
    if (orderBy.length === 1) {
      const sortCol = resolveColumnName(orderBy[0].column_id, columnLabels);
      const isAsc = orderBy[0].direction !== 'desc';
      dedupText = `同一「${keys}」有多条记录时，按「${sortCol}」${isAsc ? '升序' : '降序'}（空值排在末尾），保留${keepFirst ? '首条' : '末条'}记录`;
    } else if (orderBy.length > 1) {
      const orderDesc = orderBy
        .map(
          (item) =>
            `「${resolveColumnName(item.column_id, columnLabels)}」${item.direction === 'desc' ? '降序' : '升序'}`,
        )
        .join('、');
      dedupText = `同一「${keys}」有多条记录时，按 ${orderDesc}（空值排在末尾），保留${keepFirst ? '首条' : '末条'}记录`;
    } else {
      dedupText = `同一「${keys}」有多条记录时，按原表顺序保留${keepFirst ? '首条' : '末条'}记录`;
    }
    rows.push(['去重规则', dedupText]);
  }
  if (basis.alignment) {
    const a = basis.alignment;
    const leftTime = resolveColumnName(a.left_time, columnLabels);
    const rightTime = resolveColumnName(a.right_time, columnLabels);
    rows.push([
      '跨表对齐',
      `${a.mode}（${leftTime} vs ${rightTime}${a.tolerance_calendar_days !== null ? `，容差 ${a.tolerance_calendar_days} 天` : ''}）`,
    ]);
  }
  if (basis.denominator) {
    rows.push(['分母口径', basis.denominator]);
  }
  if (basis.annualization_k !== null) {
    rows.push(['年化因子 K', String(basis.annualization_k)]);
  }
  if (basis.warning_codes.length) {
    rows.push(['风险提示', basis.warning_codes.join('、')]);
  }
  if (basis.rag_sources && basis.rag_sources.length) {
    rows.push(['词典引用', basis.rag_sources.join('、')]);
  }
  return rows;
}

export function exportTableToCsv(table: PaginatedTableResponse, filenamePrefix: string): void {
  const escapeCsv = (val: unknown): string => {
    const raw = val === null || val === undefined ? '' : typeof val === 'object' ? JSON.stringify(val) : String(val);
    if (/[",\r\n]/.test(raw)) {
      return `"${raw.replace(/"/g, '""')}"`;
    }
    return raw;
  };
  const header = table.columns.map(escapeCsv).join(',');
  const lines = table.rows.map((row) => table.columns.map((col) => escapeCsv(row[col])).join(','));
  const csv = `\uFEFF${[header, ...lines].join('\r\n')}`;
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `${filenamePrefix}_${table.artifact_id}_p${table.page}.csv`;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}

export function boundaryLabel(status: string): string {
  switch (status) {
    case 'refused':
      return '策略拒绝';
    case 'empty':
      return '结果为空';
    case 'undefined':
      return '指标无定义';
    case 'clarification':
      return '需要确认口径';
    case 'unavailable':
      return '暂不可用';
    default:
      return status;
  }
}

export function friendlyReasonHint(reasonCode: string | null | undefined, errorHint?: string | null): string {
  if (reasonCode === 'unsupported_forecast') {
    return '当前系统专注于基于已有数据的可验证分析，不支持对未来数据做主观预测（零幻觉策略已拦截）。';
  }
  if (reasonCode === 'POLICY_DENIED' && errorHint && errorHint.toLowerCase().includes('approval')) {
    return '该问题需要使用隔离沙箱 Python 计算，请先勾选输入框下方的“本次允许沙箱 Python（一次性）”后再发送。';
  }
  if (errorHint) return errorHint;
  if (!reasonCode) return '本次请求未能生成可验核结论。';
  switch (reasonCode) {
    case 'PYTHON_APPROVAL_REQUIRED':
      return '该问题需要使用隔离沙箱 Python 计算，请勾选输入框下方的“本次允许沙箱 Python（一次性）”后重新发送。';
    case 'missing_field':
    case 'MISSING_FIELDS':
      return '当前数据集缺少完成该计算所需的字段，请核对已挂载的数据表或查看字段探查结果。';
    case 'no_matching_rows':
      return '按当前筛选口径未匹配到任何有效数据行。';
    case 'zero_denominator':
      return '该指标计算中分母为零，按严谨财务口径判定为无定义。';
    case 'no_published_report':
      return '在指定截止日期前未找到已披露的财报记录。';
    case 'UNSUPPORTED_QUESTION':
    case 'PLAN_REJECTED':
      return '当前处于离线确定性演示模式，仅内置支持常见零售/财务/基金分析场景；若为自定义上传表格，可先在右上角“数据集”中点击“探查结构”查看沙箱解析结果。';
    default:
      return `系统返回边界码：${reasonCode}`;
  }
}

export function resolveImportOptionsSubmission(params: {
  activeHeaderCount: number;
  isHeaderInPreview: boolean;
  truncatedCols: boolean;
  textColumns: readonly string[];
  publishedAtColumn: string | null;
}): { text_columns: string[]; published_at_column: string | null } {
  const validColIds = new Set(
    Array.from({ length: params.activeHeaderCount }, (_, idx) => `c${String(idx + 1).padStart(2, '0')}`),
  );
  const isColumnAllowed = (colId: string): boolean =>
    !params.isHeaderInPreview ||
    validColIds.size === 0 ||
    validColIds.has(colId) ||
    params.truncatedCols;
  const filteredTextCols = params.textColumns.filter(isColumnAllowed);
  const filteredPublishedAtCol =
    params.publishedAtColumn &&
    isColumnAllowed(params.publishedAtColumn) &&
    !filteredTextCols.includes(params.publishedAtColumn)
      ? params.publishedAtColumn
      : null;
  return {
    text_columns: filteredTextCols,
    published_at_column: filteredPublishedAtCol,
  };
}
