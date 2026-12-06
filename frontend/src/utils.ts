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

export function humanizeBlockText(
  text: string,
  columnLabels?: Record<string, string>,
): string {
  if (!text) return text;
  let result = text;
  if (columnLabels && Object.keys(columnLabels).length > 0) {
    result = result.replace(/(?<![A-Za-z0-9_])(c\d{2,})(?![A-Za-z0-9_])/g, (match, id: string) => {
      return columnLabels[id] ?? match;
    });
  }
  result = result.replace(/=\s*false(?![A-Za-z0-9_])/gi, '= 否');
  result = result.replace(/=\s*true(?![A-Za-z0-9_])/gi, '= 是');
  return result;
}

export function extractGuidanceSuggestions(guidance: string): string[] {
  if (!guidance) return [];
  const results: string[] = [];
  for (const line of guidance.split(/\r?\n/)) {
    const match = line.trim().match(/^\d+\.\s+(.+)$/);
    if (match && match[1].trim()) {
      results.push(match[1].trim());
    }
  }
  return results.slice(0, 4);
}

export function buildFollowupSuggestions(params: {
  datasets: DatasetView[];
  hasChart: boolean;
  basisCard: BasisCard | null;
  columnLabels?: Record<string, string>;
  currentQuestion?: string;
  askedQuestions?: string[];
  usedColumns?: string[];
}): string[] {
  const {
    datasets,
    hasChart,
    basisCard,
    columnLabels,
    currentQuestion = '',
    askedQuestions = [],
    usedColumns = [],
  } = params;
  const pickDataset = () => {
    const withCols = datasets.filter((ds) => (ds.cached_profile?.columns?.length ?? 0) > 0);
    if (withCols.length <= 1) return withCols[0];
    const usedSet = new Set(usedColumns.map((c) => c.trim().toLowerCase()).filter(Boolean));
    const qLow = currentQuestion.toLowerCase();
    let best = withCols[withCols.length - 1];
    let bestScore = -1;
    for (const ds of withCols) {
      let score = 0;
      for (const col of ds.cached_profile?.columns ?? []) {
        const lbl = col.label.trim().toLowerCase();
        if (lbl && (usedSet.has(lbl) || qLow.includes(lbl))) score += 2;
      }
      if (score > bestScore || (score === bestScore && ds === withCols[withCols.length - 1])) {
        bestScore = score;
        best = ds;
      }
    }
    return best;
  };
  const activeDs = pickDataset();
  const columns = activeDs?.cached_profile?.columns ?? [];
  if (columns.length === 0) return [];
  const norm = (s: string) => s.replace(/[\s「」"'，,。？！?!]/g, '').toLowerCase();
  const historyNorms = [currentQuestion, ...askedQuestions]
    .map((q) => norm(q))
    .filter(Boolean);
  const usedNorm = new Set(usedColumns.map((col) => col.trim().toLowerCase()).filter(Boolean));
  const resolveColLabel = (col: { id: string; label: string }) =>
    col.label.trim() || columnLabels?.[col.id]?.trim() || col.id;
  const isAlreadyUsed = (col: { id: string; label: string }) => {
    const idLow = col.id.trim().toLowerCase();
    const label = resolveColLabel(col);
    const labelLow = label.toLowerCase();
    return (
      usedNorm.has(idLow) ||
      usedNorm.has(labelLow) ||
      (labelLow.length > 0 && historyNorms.some((q) => q.includes(labelLow)))
    );
  };

  const suggestions: string[] = [];
  const pushUnique = (item: string) => {
    if (!item || suggestions.length >= 3) return;
    const itemNorm = norm(item);
    if (historyNorms.some((q) => q === itemNorm || q.includes(itemNorm))) return;
    if (!suggestions.some((existing) => norm(existing) === itemNorm)) {
      suggestions.push(item);
    }
  };

  const filteredIds = new Set((basisCard?.filters ?? []).map((f) => f.column_id));
  const dateCol = columns.find((c) => c.kind === 'date' || c.kind === 'timestamp');
  const numericCandidates = columns.filter(
    (c) =>
      (c.kind === 'integer' || c.kind === 'decimal') &&
      !/(?:_id|_seq|_code|编号|序号|编码)$/i.test(c.label.trim()),
  );
  const numericCol =
    numericCandidates.find((c) =>
      /(?:revenue|sales|amount|gmv|profit|income|price|销售额|营收|金额|毛利)/i.test(c.label),
    ) ?? numericCandidates[0];
  const textCols = columns.filter(
    (c) =>
      c.kind === 'text' &&
      !/(?:_id|编号|序号)$/i.test(c.label.trim()),
  );
  const refundCol = columns.find(
    (c) => c.kind === 'boolean' && /(?:refund|退款|退货)/i.test(c.label),
  );

  if (dateCol && filteredIds.has(dateCol.id)) {
    pushUnique('看整张表的全量数据');
  }
  if (!hasChart && dateCol && numericCol) {
    const dLabel = resolveColLabel(dateCol);
    const nLabel = resolveColLabel(numericCol);
    pushUnique(`按「${dLabel}」画「${nLabel}」的趋势图`);
  }
  for (const dim of textCols) {
    if (!filteredIds.has(dim.id) && !isAlreadyUsed(dim) && numericCol) {
      const dimLabel = resolveColLabel(dim);
      const nLabel = resolveColLabel(numericCol);
      pushUnique(`按「${dimLabel}」汇总「${nLabel}」`);
      break;
    }
  }
  if (refundCol && !filteredIds.has(refundCol.id) && !isAlreadyUsed(refundCol)) {
    pushUnique('排除退款订单重算');
  }
  return suggestions;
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
    const semanticSources = basis.rag_sources
      .filter((item) => item.startsWith('semantic:'))
      .map((item) => item.slice('semantic:'.length));
    const dictSources = basis.rag_sources.filter((item) => !item.startsWith('semantic:'));
    if (semanticSources.length) {
      rows.push(['业务口径引用', semanticSources.join('、')]);
    }
    if (dictSources.length) {
      rows.push(['词典引用', dictSources.join('、')]);
    }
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
    case 'CANCELLED':
      return '已取消';
    case 'INTERRUPTED':
      return '运行中断';
    default:
      return '分析未完成';
  }
}

const GUIDANCE_QUESTIONS = new Set(['你好', '您好', '在吗', 'hi', 'hello', '帮助', '怎么用', '你能做什么']);
const GUIDANCE_EDGE = /^[\p{White_Space}\p{P}\u001C-\u001F\u{1F1E6}-\u{1F1FF}\u{1F300}-\u{1FAFF}\u2600-\u27BF\u200D\uFE0E\uFE0F\uFEFF]+|[\p{White_Space}\p{P}\u001C-\u001F\u{1F1E6}-\u{1F1FF}\u{1F300}-\u{1FAFF}\u2600-\u27BF\u200D\uFE0E\uFE0F\uFEFF]+$/gu;

export function isGuidanceQuestion(question: string): boolean {
  return GUIDANCE_QUESTIONS.has(question.replace(GUIDANCE_EDGE, '').toLowerCase());
}

export function planningFailureCodes(
  events: readonly RunEventRecord[], trace: readonly Record<string, unknown>[] = [],
): string[] {
  const exitCodes = (records: { seq: unknown; state: unknown; event: unknown; status: unknown; code: unknown }[]) => {
    const failures = new Map<number, string>();
    for (const { seq, state, event, status, code } of records) {
      if (state === 'PLAN' && event === 'exit' && (status === 'retrying' || status === 'failed') &&
          typeof seq === 'number' && typeof code === 'string' && code) failures.set(seq, code);
    }
    return [...failures].sort(([a], [b]) => a - b).map(([, code]) => code);
  };
  const fromEvents = exitCodes(events.map((e) => ({
    seq: e.event_seq, state: e.state, event: e.event_type, status: e.status, code: e.payload.reason_code,
  })));
  const fromTrace = exitCodes(trace.map((e) => ({
    seq: e.event_seq, state: e.state, event: e.event, status: e.status, code: e.reason_code,
  })));
  return fromTrace.length > fromEvents.length ? fromTrace : fromEvents;
}

const GENERIC_FAILURE_HINT = '本次分析未能完成，可展开执行详情查看原因。';

export function friendlyReasonHint(
  reasonCode: string | null | undefined, errorHint?: string | null, failureStage?: string | null,
): string {
  if (reasonCode === 'PYTHON_APPROVAL_REQUIRED' ||
      (reasonCode === 'POLICY_DENIED' && /python route requires explicit run-bound approval/i.test(errorHint ?? ''))) {
    return '这个问题需要通过隔离沙箱运行 Python。请勾选输入框下方的“本次允许沙箱 Python（一次性）”，然后重新发送。';
  }
  switch (reasonCode) {
    case 'SCHEMA_INVALID':
    case 'TYPE_ERROR':
    case 'UNSUPPORTED_QUESTION':
    case 'PLAN_REJECTED':
      if (failureStage === 'PLAN') {
        return '这次没能生成可执行的分析方案。可以写清想看哪个指标、按什么分组，再发送一次。';
      }
      if (failureStage === 'PROFILE') {
        return '这次没能识别数据表的结构。请检查导入设置，或展开执行详情查看原因。';
      }
      if (failureStage === 'CODEGEN' || failureStage === 'SELF_HEAL') {
        return '生成沙箱代码时失败。可以重新发送，或展开执行详情查看原因。';
      }
      return GENERIC_FAILURE_HINT;
    case 'POLICY_DENIED':
      return failureStage === 'PLAN'
        ? '这次请求超出了允许的分析范围。请确认使用当前会话的数据，并把问题限定在表里已有的信息。'
        : '本次操作未通过安全校验，可展开执行详情查看原因。';
    case 'BUDGET_EXHAUSTED':
      return '本次运行已达到时间或模型调用预算。请检查预算设置后重试。';
    case 'CANCELLED':
      return '本次分析已取消。想继续时，可以重新发送问题。';
    case 'INTERRUPTED':
      return '本次分析运行中断。请确认服务已恢复，再重新发送问题。';
    case 'missing_field':
    case 'MISSING_FIELDS':
      return '这次分析用到的字段与表结构对不上。请核对表和列名，再重新发送。';
    case 'COLUMN_MISMATCH':
      return failureStage === 'PLAN'
        ? '这次分析用到的字段与表结构对不上。请核对表和列名，再重新发送。'
        : GENERIC_FAILURE_HINT;
    case 'unsupported_forecast':
      return '当前支持分析已有数据。可以改问历史走势、各期对比或当前汇总。';
    case 'no_matching_rows':
      return '按当前筛选口径未匹配到任何有效数据行。';
    case 'zero_denominator':
      return '该指标计算中分母为零，按严谨财务口径判定为无定义。';
    case 'no_published_report':
      return '在指定截止日期前未找到已披露的财报记录。';
    default:
      return GENERIC_FAILURE_HINT;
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
