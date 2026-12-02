import type {
  BasisCard,
  BoundaryAnswer,
  CompletedAnswer,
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
  if (typeof value === 'number') return true;
  if (typeof value === 'string') return /^-?\d+(?:\.\d+)?%?$/.test(value.trim());
  return false;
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

export function renderBasisLines(basis: BasisCard): [string, string][] {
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
      `主键 ${basis.deduplication.keys.join('、')}，保留${basis.deduplication.keep === 'first' ? '首行' : '末行'}`,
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
