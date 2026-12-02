import { useEffect, useMemo, useState } from 'react';
import { Check, FileSpreadsheet, Hash, Loader2, RefreshCw, X } from 'lucide-react';
import type { DatasetPreviewResponse, DatasetView, ProfileOut } from '../types';

interface ImportPreviewModalProps {
  dataset: DatasetView;
  busy: boolean;
  onClose: () => void;
  onPreview: (
    datasetId: string,
    opts: { parser_profile_id?: string; sheet?: string | null; max_rows?: number },
  ) => Promise<DatasetPreviewResponse>;
  onApply: (
    datasetId: string,
    opts: {
      parser_profile_id?: string;
      sheet?: string | null;
      header_row: number;
      text_columns: string[];
      auto_profile: boolean;
    },
  ) => Promise<{ dataset: DatasetView; profile: ProfileOut | null }>;
}

function colIdForIndex(index: number): string {
  return `c${String(index + 1).padStart(2, '0')}`;
}

export default function ImportPreviewModal({
  dataset,
  busy,
  onClose,
  onPreview,
  onApply,
}: ImportPreviewModalProps) {
  const isExcel =
    dataset.parser_profile_id.startsWith('xlsx') || /\.xlsx$/i.test(dataset.original_name);

  const [parserProfile, setParserProfile] = useState<string>(dataset.parser_profile_id);
  const [sheet, setSheet] = useState<string | null>(dataset.sheet ?? null);
  const [headerRow, setHeaderRow] = useState<number>(dataset.header_row ?? 1);
  const [textColumns, setTextColumns] = useState<string[]>(dataset.text_columns ?? []);

  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadPreview = async (nextProfile: string, nextSheet: string | null) => {
    setLoading(true);
    setError(null);
    try {
      const res = await onPreview(dataset.dataset_id, {
        parser_profile_id: nextProfile,
        sheet: isExcel ? nextSheet : undefined,
        max_rows: 15,
      });
      setPreview(res);
      if (isExcel && res.resolved_sheet) {
        setSheet(res.resolved_sheet);
      }
      if (res.rows.length > 0 && !res.rows.some((r) => r.row_number === headerRow)) {
        setHeaderRow(res.rows[0].row_number);
      }
    } catch (err) {
      const raw = err instanceof Error ? err.message : '沙箱预览失败';
      const isAmbiguous = /ambiguous between utf-8 and gb18030/i.test(raw);
      setError(
        isAmbiguous
          ? '自动识别编码存在歧义：请在上方下拉框切换 UTF-8 或 GB18030，直接查看中文列名是否正常。'
          : raw,
      );
      setPreview(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadPreview(dataset.parser_profile_id, dataset.sheet ?? null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataset.dataset_id, dataset.version]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !saving) {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onClose, saving]);

  const activeHeaderCells = useMemo(() => {
    if (!preview) return [];
    const found = preview.rows.find((r) => r.row_number === headerRow);
    return found?.cells ?? [];
  }, [preview, headerRow]);

  const maxColCount = useMemo(() => {
    if (!preview) return 0;
    return preview.rows.reduce((acc, row) => Math.max(acc, row.cells.length), 0);
  }, [preview]);

  const previewDataRowCount = useMemo(() => {
    if (!preview) return 0;
    return preview.rows.filter((r) => r.row_number > headerRow).length;
  }, [preview, headerRow]);

  const toggleTextColumn = (colId: string) => {
    setTextColumns((prev) =>
      prev.includes(colId) ? prev.filter((id) => id !== colId) : [...prev, colId],
    );
  };

  const handleConfirm = async () => {
    if (saving || busy) return;
    setSaving(true);
    setError(null);
    try {
      const validColIds = new Set(
        activeHeaderCells.map((_, index) => colIdForIndex(index)),
      );
      const filteredTextCols =
        validColIds.size > 0
          ? textColumns.filter((id) => validColIds.has(id))
          : textColumns;
      await onApply(dataset.dataset_id, {
        parser_profile_id: parserProfile,
        sheet: isExcel ? sheet : null,
        header_row: headerRow,
        text_columns: filteredTextCols,
        auto_profile: true,
      });
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : '应用导入配置失败');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className="dp-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="导入确认预览"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !saving) onClose();
      }}
    >
      <div className="dp-modal">
        <div className="dp-modal-head">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
            <span className="dp-modal-icon">
              <FileSpreadsheet size={17} />
            </span>
            <div style={{ minWidth: 0 }}>
              <h2 className="dp-modal-title">导入预览 · {dataset.original_name}</h2>
              <div className="dp-modal-sub">
                点选表头行（跳过合并标题）并将门店号/工号等编号列锁定为文本
              </div>
            </div>
          </div>
          <button
            type="button"
            className="dp-icon-btn"
            disabled={saving}
            onClick={onClose}
            aria-label="关闭预览"
          >
            <X size={18} />
          </button>
        </div>

        <div className="dp-modal-toolbar">
          {!isExcel ? (
            <label className="dp-modal-control">
              <span>CSV 编码</span>
              <select
                className="dp-input-small"
                style={{ width: 220 }}
                value={parserProfile}
                disabled={loading || saving}
                onChange={(e) => {
                  const next = e.target.value;
                  setParserProfile(next);
                  void loadPreview(next, null);
                }}
              >
                <option value="csv_auto_v1">自动识别（UTF-8 / GB18030）</option>
                <option value="csv_utf8_v1">UTF-8（逗号分隔）</option>
                <option value="csv_gb18030_v1">GB18030 中文（逗号分隔）</option>
              </select>
            </label>
          ) : (
            <label className="dp-modal-control">
              <span>工作表</span>
              <select
                className="dp-input-small"
                style={{ width: 200 }}
                value={sheet ?? preview?.resolved_sheet ?? ''}
                disabled={loading || saving || !preview?.sheets?.length}
                onChange={(e) => {
                  const nextSheet = e.target.value || null;
                  setSheet(nextSheet);
                  setHeaderRow(1);
                  setTextColumns([]);
                  void loadPreview(parserProfile, nextSheet);
                }}
              >
                {(preview?.sheets ?? (sheet ? [sheet] : [])).map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
          )}

          {preview?.resolved_encoding && (
            <span className="dp-chip">
              识别：{preview.resolved_encoding}
              {preview.resolved_delimiter
                ? ` · ${
                    preview.resolved_delimiter === '\t'
                      ? '制表符'
                      : preview.resolved_delimiter === ';'
                        ? '分号'
                        : '逗号'
                  }`
                : ''}
            </span>
          )}

          <button
            type="button"
            className="dp-ghost-link"
            style={{ marginLeft: 'auto' }}
            disabled={loading || saving}
            onClick={() => void loadPreview(parserProfile, sheet)}
          >
            <RefreshCw size={13} />
            <span>重新预览</span>
          </button>
        </div>

        <div className="dp-modal-body">
          {error && <div className="dp-banner is-error">{error}</div>}

          {loading ? (
            <div className="dp-modal-loading">
              <Loader2 size={18} className="dp-spin" />
              <span>正在隔离 Docker 沙箱内读取前 15 行预览…</span>
            </div>
          ) : preview && preview.rows.length > 0 ? (
            <>
              <div className="dp-preview-summary">
                <span>
                  当前选择：<strong>第 {headerRow} 行</strong>作为列名 · 预览{' '}
                  <strong>{activeHeaderCells.length}</strong> 列、至少{' '}
                  <strong>{previewDataRowCount}</strong> 条数据
                  {preview.truncated_cols ? '（宽表仅预览前 30 列）' : ''}
                </span>
                {textColumns.length > 0 && (
                  <span className="dp-chip is-accent">
                    已锁定 {textColumns.length} 列为编号文本
                  </span>
                )}
              </div>

              {activeHeaderCells.length > 0 && (
                <div className="dp-preview-col-chips">
                  <span className="dp-preview-col-hint">
                    <Hash size={12} />
                    点击列名可锁定为「编号（文本）」，防止前导零丢失或按数值合并：
                  </span>
                  <div className="dp-preview-chip-list">
                    {activeHeaderCells.map((cell, index) => {
                      const colId = colIdForIndex(index);
                      const pinned = textColumns.includes(colId);
                      const label = cell.trim() || `未命名列 ${index + 1}`;
                      return (
                        <button
                          key={colId}
                          type="button"
                          className={`dp-col-pin-btn ${pinned ? 'is-pinned' : ''}`}
                          disabled={saving}
                          onClick={() => toggleTextColumn(colId)}
                          title={
                            pinned
                              ? '已锁定为编号文本（点击恢复自动类型推断）'
                              : '点击将此列指定为编号文本（保留前导零且不转为数值）'
                          }
                        >
                          {pinned && <Check size={12} />}
                          <span className="dp-col-pin-id">{colId}</span>
                          <span>{label}</span>
                          {pinned && <span className="dp-col-pin-tag">编号</span>}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="dp-preview-table-wrap">
                <table className="dp-preview-table">
                  <thead>
                    <tr>
                      <th style={{ width: 112 }}>列名行选择</th>
                      {Array.from({ length: maxColCount }, (_, idx) => {
                        const colId = colIdForIndex(idx);
                        const pinned = textColumns.includes(colId);
                        return (
                          <th key={colId} className={pinned ? 'is-pinned-col' : ''}>
                            {colId}
                            {pinned ? ' · 编号' : ''}
                          </th>
                        );
                      })}
                    </tr>
                  </thead>
                  <tbody>
                    {preview.rows.map((row) => {
                      const isHeader = row.row_number === headerRow;
                      const isSkipped = row.row_number < headerRow;
                      return (
                        <tr
                          key={row.row_number}
                          className={
                            isHeader ? 'is-header-row' : isSkipped ? 'is-skipped-row' : ''
                          }
                          onClick={() => {
                            if (!saving) setHeaderRow(row.row_number);
                          }}
                        >
                          <td className="dp-preview-row-pick">
                            <label
                              style={{
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: 6,
                                cursor: 'pointer',
                              }}
                              onClick={(e) => e.stopPropagation()}
                            >
                              <input
                                type="radio"
                                name="dp-preview-header-row"
                                checked={isHeader}
                                disabled={saving}
                                onChange={() => setHeaderRow(row.row_number)}
                              />
                              <span>第 {row.row_number} 行</span>
                            </label>
                            {isHeader && <span className="dp-preview-badge">列名</span>}
                            {isSkipped && <span className="dp-preview-badge is-skip">跳过</span>}
                          </td>
                          {Array.from({ length: maxColCount }, (_, idx) => {
                            const colId = colIdForIndex(idx);
                            const pinned = textColumns.includes(colId);
                            const text = row.cells[idx] ?? '';
                            return (
                              <td
                                key={colId}
                                className={pinned ? 'is-pinned-col' : ''}
                                title={text}
                              >
                                {text === '' ? <span className="dp-cell-empty">—</span> : text}
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            !error && <div className="dp-hint-box">该文件暂无可预览的数据行。</div>
          )}
        </div>

        <div className="dp-modal-foot">
          <span className="dp-modal-foot-hint">
            所有预览与探查均在隔离 Docker 沙箱完成；应用后将生成不可变新版本供后续分析与回放沿用。
          </span>
          <div style={{ display: 'flex', gap: 8, flexShrink: 0 }}>
            <button
              type="button"
              className="dp-btn-secondary"
              disabled={saving}
              onClick={onClose}
            >
              取消
            </button>
            <button
              type="button"
              className="dp-btn-primary"
              disabled={loading || saving || busy || !preview || activeHeaderCells.length === 0}
              onClick={() => void handleConfirm()}
            >
              {saving ? '正在应用并探查…' : '应用设置并探查结构'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
