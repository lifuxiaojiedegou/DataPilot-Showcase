import { useEffect, useMemo, useRef, useState } from 'react';
import { Calendar, Check, FileSpreadsheet, Hash, Loader2, RefreshCw, X } from 'lucide-react';
import type { DatasetPreviewResponse, DatasetView, ProfileOut } from '../types';
import { resolveImportOptionsSubmission } from '../utils';

interface ImportPreviewModalProps {
  sessionId: string;
  dataset: DatasetView;
  busy: boolean;
  onClose: () => void;
  onPreview: (
    expectedSessionId: string,
    datasetId: string,
    opts: { parser_profile_id?: string; sheet?: string | null; max_rows?: number },
  ) => Promise<DatasetPreviewResponse>;
  onApply: (
    expectedSessionId: string,
    datasetId: string,
    opts: {
      parser_profile_id?: string;
      sheet?: string | null;
      header_row: number;
      text_columns: string[];
      published_at_column: string | null;
      auto_profile: boolean;
    },
  ) => Promise<{ dataset: DatasetView; profile: ProfileOut | null }>;
}

function colIdForIndex(index: number): string {
  return `c${String(index + 1).padStart(2, '0')}`;
}

const FOCUSABLE_SELECTOR =
  'button:not([disabled]), select:not([disabled]), input:not([disabled]), [href], [tabindex]:not([tabindex="-1"])';

export default function ImportPreviewModal({
  sessionId,
  dataset,
  busy,
  onClose,
  onPreview,
  onApply,
}: ImportPreviewModalProps) {
  const isExcel =
    dataset.parser_profile_id.startsWith('xlsx') || /\.xlsx$/i.test(dataset.original_name);

  const modalRef = useRef<HTMLDivElement | null>(null);
  const requestSeqRef = useRef(0);

  const [parserProfile, setParserProfile] = useState<string>(dataset.parser_profile_id);
  const [sheet, setSheet] = useState<string | null>(dataset.sheet ?? null);
  const [knownSheets, setKnownSheets] = useState<string[]>(() =>
    dataset.sheet ? [dataset.sheet] : [],
  );
  const [headerRow, setHeaderRow] = useState<number>(dataset.header_row ?? 1);
  const [textColumns, setTextColumns] = useState<string[]>(dataset.text_columns ?? []);
  const [publishedAtColumn, setPublishedAtColumn] = useState<string | null>(
    dataset.published_at_column ?? null,
  );

  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadPreview = async (nextProfile: string, nextSheet: string | null) => {
    const seq = ++requestSeqRef.current;
    setLoading(true);
    setError(null);
    try {
      const res = await onPreview(sessionId, dataset.dataset_id, {
        parser_profile_id: nextProfile,
        sheet: isExcel ? nextSheet : undefined,
        max_rows: 15,
      });
      if (requestSeqRef.current !== seq) return;
      setPreview(res);
      if (isExcel) {
        if (res.sheets.length > 0) {
          setKnownSheets(res.sheets);
        }
        if (res.resolved_sheet) {
          setSheet(res.resolved_sheet);
        }
      }
    } catch (err) {
      if (requestSeqRef.current !== seq) return;
      const raw = err instanceof Error ? err.message : '沙箱预览失败';
      const isAmbiguous = /ambiguous between utf-8 and gb18030/i.test(raw);
      setError(
        isAmbiguous
          ? '自动识别编码存在歧义：请在上方下拉框切换 UTF-8 或 GB18030，直接查看中文列名是否正常。'
          : raw,
      );
      setPreview(null);
    } finally {
      if (requestSeqRef.current === seq) {
        setLoading(false);
      }
    }
  };

  useEffect(() => {
    void loadPreview(dataset.parser_profile_id, dataset.sheet ?? null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId, dataset.dataset_id, dataset.version]);

  // Focus trap + Escape handling inside modal dialog
  useEffect(() => {
    const prevFocused = document.activeElement as HTMLElement | null;
    const root = modalRef.current;
    const initialFocusables = root
      ? Array.from(root.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR))
      : [];
    if (initialFocusables.length > 0) {
      initialFocusables[0].focus();
    } else {
      root?.focus();
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !saving) {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key !== 'Tab') return;
      const modal = modalRef.current;
      if (!modal) return;
      const focusables = Array.from(modal.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR));
      if (focusables.length === 0) {
        e.preventDefault();
        modal.focus();
        return;
      }
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const active = document.activeElement as HTMLElement | null;
      if (!active || active === modal || !modal.contains(active)) {
        e.preventDefault();
        (e.shiftKey ? last : first).focus();
        return;
      }
      if (e.shiftKey && active === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && active === last) {
        e.preventDefault();
        first.focus();
      }
    };

    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
      prevFocused?.focus?.();
    };
  }, [onClose, saving]);

  const activeHeaderRowObj = useMemo(() => {
    if (!preview) return null;
    return preview.rows.find((r) => r.row_number === headerRow) ?? null;
  }, [preview, headerRow]);

  const activeHeaderCells = useMemo(
    () => activeHeaderRowObj?.cells ?? [],
    [activeHeaderRowObj],
  );

  const isHeaderInPreview = activeHeaderRowObj !== null;
  const isHeaderRowEmpty =
    isHeaderInPreview && !activeHeaderCells.some((cell) => cell.trim() !== '');

  const maxColCount = useMemo(() => {
    if (!preview) return 0;
    return preview.rows.reduce((acc, row) => Math.max(acc, row.cells.length), 0);
  }, [preview]);

  const previewDataRowCount = useMemo(() => {
    if (!preview) return 0;
    return preview.rows.filter(
      (r) => r.row_number > headerRow && r.cells.some((c) => c.trim() !== ''),
    ).length;
  }, [preview, headerRow]);

  const sheetOptions = useMemo(() => {
    const list = [...knownSheets];
    if (sheet && !list.includes(sheet)) {
      list.push(sheet);
    }
    return list;
  }, [knownSheets, sheet]);

  const cachedColumnKinds = useMemo(() => {
    const map: Record<string, string> = {};
    if (
      dataset.cached_profile &&
      (dataset.header_row ?? 1) === headerRow &&
      (dataset.sheet ?? null) === sheet
    ) {
      for (const col of dataset.cached_profile.columns) {
        map[col.id] = col.kind;
      }
    }
    return map;
  }, [dataset.cached_profile, dataset.header_row, dataset.sheet, headerRow, sheet]);

  const toggleTextColumn = (colId: string) => {
    setTextColumns((prev) => {
      const next = prev.includes(colId) ? prev.filter((id) => id !== colId) : [...prev, colId];
      if (next.includes(colId) && publishedAtColumn === colId) {
        setPublishedAtColumn(null);
      }
      return next;
    });
  };

  const handleSelectPublishedAtColumn = (nextCol: string | null) => {
    setPublishedAtColumn(nextCol);
    if (nextCol) {
      setTextColumns((prev) => prev.filter((id) => id !== nextCol));
    }
  };

  const canApply =
    !loading &&
    !saving &&
    !busy &&
    headerRow >= 1 &&
    Boolean(preview) &&
    !isHeaderRowEmpty;

  const handleConfirm = async () => {
    if (!canApply) return;
    setSaving(true);
    setError(null);
    try {
      const resolved = resolveImportOptionsSubmission({
        activeHeaderCount: activeHeaderCells.length,
        isHeaderInPreview,
        truncatedCols: Boolean(preview?.truncated_cols),
        textColumns,
        publishedAtColumn,
      });
      await onApply(sessionId, dataset.dataset_id, {
        parser_profile_id: parserProfile,
        sheet: isExcel ? sheet : null,
        header_row: headerRow,
        text_columns: resolved.text_columns,
        published_at_column: resolved.published_at_column,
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
      <div className="dp-modal" ref={modalRef} tabIndex={-1}>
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
                disabled={loading || saving || sheetOptions.length === 0}
                onChange={(e) => {
                  const nextSheet = e.target.value || null;
                  setSheet(nextSheet);
                  setHeaderRow(1);
                  setTextColumns([]);
                  setPublishedAtColumn(null);
                  void loadPreview(parserProfile, nextSheet);
                }}
              >
                {sheetOptions.map((name) => (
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
                  {isHeaderInPreview ? (
                    <>
                      当前选择：<strong>第 {headerRow} 行</strong>作为列名 · 预览{' '}
                      <strong>{activeHeaderCells.length}</strong> 列、至少{' '}
                      <strong>{previewDataRowCount}</strong> 条数据
                      {preview.truncated_cols ? '（宽表仅预览前 30 列）' : ''}
                    </>
                  ) : (
                    <>
                      当前已保留原设置：<strong>第 {headerRow} 行</strong>作为列名（超出前{' '}
                      {preview.rows.length} 行预览窗口；可直接应用保留，或点选下方行替换）
                    </>
                  )}
                </span>
                {textColumns.length > 0 && (
                  <span className="dp-chip is-accent">
                    已锁定 {textColumns.length} 列为编号文本
                  </span>
                )}
                {publishedAtColumn && (
                  <span className="dp-chip is-accent">
                    披露日：{publishedAtColumn}
                  </span>
                )}
              </div>

              {isHeaderInPreview && activeHeaderCells.length > 0 && !isHeaderRowEmpty && (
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

                  <label
                    className="dp-modal-control"
                    style={{ marginTop: 8, flexWrap: 'wrap', gap: 8 }}
                  >
                    <span
                      className="dp-preview-col-hint"
                      style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}
                    >
                      <Calendar size={12} />
                      财报披露日期列（防未来数据）：
                    </span>
                    <select
                      className="dp-input-small"
                      style={{ width: 280 }}
                      value={publishedAtColumn ?? ''}
                      disabled={saving}
                      onChange={(e) =>
                        handleSelectPublishedAtColumn(e.target.value || null)
                      }
                    >
                      <option value="">自动识别（默认 published_at）</option>
                      {activeHeaderCells.map((cell, index) => {
                        const colId = colIdForIndex(index);
                        const label = cell.trim() || `未命名列 ${index + 1}`;
                        const isPeriodEnd =
                          cell.trim().toLowerCase().replace(/[\s_-]+/g, '_') === 'period_end';
                        const kind = cachedColumnKinds[colId];
                        const kindTag = isPeriodEnd
                          ? ' · 期末日（不可作为披露日）'
                          : kind === 'date' || kind === 'timestamp'
                            ? ' · 日期'
                            : '';
                        return (
                          <option key={colId} value={colId} disabled={isPeriodEnd}>
                            {colId} · {label}
                            {kindTag}
                          </option>
                        );
                      })}
                      {publishedAtColumn &&
                        !activeHeaderCells.some(
                          (_, idx) => colIdForIndex(idx) === publishedAtColumn,
                        ) && (
                          <option value={publishedAtColumn}>
                            {publishedAtColumn}（已保留原设置）
                          </option>
                        )}
                    </select>
                  </label>
                </div>
              )}

              <div className="dp-preview-table-wrap">
                <table className="dp-preview-table">
                  <thead>
                    <tr>
                      <th style={{ width: 122 }}>列名行选择</th>
                      {Array.from({ length: maxColCount }, (_, idx) => {
                        const colId = colIdForIndex(idx);
                        const pinned = textColumns.includes(colId);
                        const isDisclosure = publishedAtColumn === colId;
                        return (
                          <th
                            key={colId}
                            className={pinned || isDisclosure ? 'is-pinned-col' : ''}
                          >
                            {colId}
                            {pinned ? ' · 编号' : ''}
                            {isDisclosure ? ' · 披露日' : ''}
                          </th>
                        );
                      })}
                    </tr>
                  </thead>
                  <tbody>
                    {preview.rows.map((row) => {
                      const isBlank = !row.cells.some((c) => c.trim() !== '');
                      const isHeader = row.row_number === headerRow;
                      const isSkipped = row.row_number < headerRow;
                      return (
                        <tr
                          key={row.row_number}
                          className={
                            isHeader
                              ? 'is-header-row'
                              : isSkipped || isBlank
                                ? 'is-skipped-row'
                                : ''
                          }
                          onClick={() => {
                            if (!saving && !isBlank) setHeaderRow(row.row_number);
                          }}
                        >
                          <td className="dp-preview-row-pick">
                            <label
                              style={{
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: 6,
                                cursor: isBlank ? 'not-allowed' : 'pointer',
                              }}
                              onClick={(e) => e.stopPropagation()}
                            >
                              <input
                                type="radio"
                                name="dp-preview-header-row"
                                checked={isHeader}
                                disabled={saving || isBlank}
                                onChange={() => {
                                  if (!isBlank) setHeaderRow(row.row_number);
                                }}
                              />
                              <span>第 {row.row_number} 行</span>
                            </label>
                            {isHeader && <span className="dp-preview-badge">列名</span>}
                            {!isHeader && isBlank && (
                              <span className="dp-preview-badge is-skip">空行</span>
                            )}
                            {!isHeader && !isBlank && isSkipped && (
                              <span className="dp-preview-badge is-skip">跳过</span>
                            )}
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
              disabled={!canApply}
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
