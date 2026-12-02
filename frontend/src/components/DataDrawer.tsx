import { useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Database,
  FileSpreadsheet,
  Search,
  SlidersHorizontal,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type { DatasetView, LlmPublicInfo, ProfileOut, ScenarioView } from '../types';
import { formatBytes } from '../utils';

interface DataDrawerProps {
  initialTab: 'datasets' | 'scenarios';
  datasets: DatasetView[];
  selectedDatasetIds: string[];
  scenarios: ScenarioView[];
  llmInfo?: LlmPublicInfo | null;
  uploading: boolean;
  profilingId: string | null;
  dataError: string | null;
  busy: boolean;
  onClose: () => void;
  onToggleSelectDataset: (datasetId: string) => void;
  onUploadFile: (file: File, opts: { parser_profile_id?: string; sheet?: string }) => Promise<void>;
  onProfileDataset: (datasetId: string) => Promise<ProfileOut | null>;
  onOpenPreviewDataset: (dataset: DatasetView) => void;
  onDeleteDataset: (datasetId: string) => Promise<void>;
  onLoadScenario: (scenario: ScenarioView) => Promise<void>;
}

export default function DataDrawer({
  initialTab,
  datasets,
  selectedDatasetIds,
  scenarios,
  llmInfo,
  uploading,
  profilingId,
  dataError,
  busy,
  onClose,
  onToggleSelectDataset,
  onUploadFile,
  onProfileDataset,
  onOpenPreviewDataset,
  onDeleteDataset,
  onLoadScenario,
}: DataDrawerProps) {
  const [tab, setTab] = useState<'datasets' | 'scenarios'>(initialTab);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [parserProfile, setParserProfile] = useState('csv_auto_v1');
  const [sheetName, setSheetName] = useState('');
  const [expandedProfileKey, setExpandedProfileKey] = useState<string | null>(null);
  const [liveProfiles, setLiveProfiles] = useState<Record<string, ProfileOut>>({});
  const fileRef = useRef<HTMLInputElement | null>(null);

  const profileCacheKey = (ds: DatasetView): string =>
    `${ds.dataset_id}:v${ds.version}:${ds.sha256}:${ds.parser_profile_id}:${ds.sheet ?? ''}:h${ds.header_row ?? 1}:t${(ds.text_columns ?? []).join(',')}`;

  const handleFileChange = async (file: File | null) => {
    if (!file) return;
    const isExcel = /\.xlsx$/i.test(file.name);
    await onUploadFile(file, {
      parser_profile_id: isExcel ? 'xlsx_ooxml_v1' : parserProfile,
      sheet: isExcel && sheetName.trim() ? sheetName.trim() : undefined,
    });
    if (fileRef.current) fileRef.current.value = '';
  };

  const handleProfile = async (ds: DatasetView) => {
    const key = profileCacheKey(ds);
    if (ds.cached_profile || liveProfiles[key]) {
      setExpandedProfileKey((prev) => (prev === key ? null : key));
      return;
    }
    const profile = await onProfileDataset(ds.dataset_id);
    if (profile) {
      setLiveProfiles((prev) => ({ ...prev, [key]: profile }));
      setExpandedProfileKey(key);
    }
  };

  return (
    <div className="dp-drawer-shell">
      <aside className="dp-drawer" aria-label="数据集与示例场景">
        <div className="dp-drawer-head">
          <h2 className="dp-drawer-title">数据与示例场景</h2>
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
          <div className="dp-segmented" style={{ width: '100%' }}>
            <button
              type="button"
              className={`dp-seg-btn ${tab === 'datasets' ? 'is-active' : ''}`}
              style={{ flex: 1 }}
              onClick={() => setTab('datasets')}
            >
              当前数据 ({datasets.length})
            </button>
            <button
              type="button"
              className={`dp-seg-btn ${tab === 'scenarios' ? 'is-active' : ''}`}
              style={{ flex: 1 }}
              onClick={() => setTab('scenarios')}
            >
              示例场景 ({scenarios.length})
            </button>
          </div>
        </div>

        <div className="dp-drawer-body">
          {dataError && <div className="dp-banner is-error">{dataError}</div>}

          {tab === 'datasets' ? (
            <>
              <div className="dp-upload-drop">
                <input
                  ref={fileRef}
                  type="file"
                  accept=".csv,.xlsx"
                  style={{ display: 'none' }}
                  onChange={(e) => void handleFileChange(e.target.files?.[0] ?? null)}
                />
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                  <span style={{ fontSize: 13, fontWeight: 550 }}>上传本地表格（CSV / XLSX）</span>
                  <button
                    type="button"
                    className="dp-btn-primary"
                    style={{ height: 32, padding: '0 13px', fontSize: 12.5 }}
                    disabled={uploading || busy}
                    onClick={() => fileRef.current?.click()}
                  >
                    <Upload size={13} />
                    <span>{uploading ? '上传中…' : '选择文件'}</span>
                  </button>
                </div>

                <button
                  type="button"
                  className="dp-ghost-link"
                  style={{ alignSelf: 'flex-start', padding: '2px 4px' }}
                  onClick={() => setAdvancedOpen((v) => !v)}
                >
                  {advancedOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                  <span>高级解析选项（编码 / 工作表名）</span>
                </button>

                {advancedOpen && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                    <select
                      className="dp-input-small"
                      value={parserProfile}
                      onChange={(e) => setParserProfile(e.target.value)}
                    >
                      <option value="csv_auto_v1">CSV (自动识别 UTF-8 / GB18030 与分隔符 · 推荐)</option>
                      <option value="csv_utf8_v1">CSV (强制 UTF-8 · 逗号分隔)</option>
                      <option value="csv_gb18030_v1">CSV (强制 GB18030 中文 · 逗号分隔)</option>
                      <option value="xlsx_ooxml_v1">Excel (.xlsx)</option>
                    </select>
                    <input
                      type="text"
                      className="dp-input-small"
                      value={sheetName}
                      onChange={(e) => setSheetName(e.target.value)}
                      placeholder="Excel Sheet 名称（留空默认首表）"
                    />
                  </div>
                )}
              </div>

              {datasets.length === 0 ? (
                <div className="dp-hint-box">
                  当前会话还没有数据。你可以直接上传 CSV / Excel，或切到“示例场景”一键加载演示数据。
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <div style={{ fontSize: 12, color: 'var(--dp-muted)' }}>
                    勾选参与本次分析的数据集（最多 2 个）：
                  </div>
                  {datasets.map((ds) => {
                    const checked = selectedDatasetIds.includes(ds.dataset_id);
                    const key = profileCacheKey(ds);
                    const profile = liveProfiles[key] ?? ds.cached_profile;
                    const expanded = expandedProfileKey === key && Boolean(profile);
                    const isProfiling = profilingId === ds.dataset_id;

                    return (
                      <div key={ds.dataset_id} className={`dp-dataset-card ${checked ? 'is-selected' : ''}`}>
                        <div className="dp-dataset-head">
                          <label className="dp-dataset-check">
                            <input
                              type="checkbox"
                              checked={checked}
                              disabled={!checked && selectedDatasetIds.length >= 2}
                              onChange={() => onToggleSelectDataset(ds.dataset_id)}
                            />
                            <span style={{ minWidth: 0 }}>
                              <span className="dp-dataset-name">{ds.original_name}</span>
                              <div className="dp-dataset-meta">
                                {formatBytes(ds.byte_size)} · v{ds.version}
                                {profile ? ` · ${profile.row_count} 行 / ${profile.columns.length} 列` : ''}
                                {(ds.header_row ?? 1) > 1 ? ` · 表头第 ${ds.header_row} 行` : ''}
                                {(ds.text_columns?.length ?? 0) > 0
                                  ? ` · ${ds.text_columns?.length} 列编号文本`
                                  : ''}
                                {ds.published_at_column
                                  ? ` · 披露日 ${ds.published_at_column}`
                                  : ''}
                              </div>
                            </span>
                          </label>
                        </div>

                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 4, flexWrap: 'wrap' }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                            <button
                              type="button"
                              className="dp-ghost-link"
                              disabled={isProfiling || busy}
                              onClick={() => void handleProfile(ds)}
                            >
                              <Search size={13} />
                              <span>
                                {isProfiling ? '沙箱探查中…' : expanded ? '收起列结构' : '探查结构'}
                              </span>
                            </button>

                            <button
                              type="button"
                              className="dp-ghost-link"
                              disabled={busy}
                              onClick={() => onOpenPreviewDataset(ds)}
                              title="点选表头行、切换编码、锁定编号列或指定财报披露日期列"
                            >
                              <SlidersHorizontal size={13} />
                              <span>表头与编号</span>
                            </button>
                          </div>

                          <button
                            type="button"
                            className="dp-ghost-link"
                            style={{ color: 'var(--dp-red)' }}
                            disabled={busy}
                            onClick={() => void onDeleteDataset(ds.dataset_id)}
                          >
                            <Trash2 size={13} />
                            <span>删除</span>
                          </button>
                        </div>

                        {expanded && profile && (
                          <div className="dp-profile-box">
                            {profile.columns.map((col) => (
                              <div key={col.id} className="dp-profile-col">
                                <span className="dp-profile-col-name">{col.label || col.id}</span>
                                <span className="dp-profile-col-kind">
                                  {col.kind}
                                  {col.null_count > 0 ? ` · ${col.null_count} 空` : ''}
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}

              <div className="dp-hint-box">
                {llmInfo?.enabled
                  ? llmInfo.narrate
                    ? `已启用实时 LLM（${llmInfo.model ?? 'OpenAI 兼容'}）：规划与代码生成仅向模型发送表结构元数据，原始表格数据始终留在本地沙箱；开启 AI 解读后，结果发布时会将已验核结论、指标、口径卡及结果表/图前 20 条预览发送给模型生成总结。`
                    : `已启用实时 LLM（${llmInfo.model ?? 'OpenAI 兼容'}，AI 解读已关闭）：仅向模型发送表结构元数据，原始表格数据与结果明细均留在本地沙箱。`
                  : '提示：自定义上传表格均可在隔离 Docker 沙箱内完成结构探查；离线演示模式内置支持示例场景问答，如需自由问答可在本地 .env 开启 AGENT_LLM_ENABLED=true。'}
              </div>
            </>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              {scenarios.map((sc) => (
                <div key={sc.id} className="dp-scenario-item">
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                    <span style={{ fontSize: 13.5, fontWeight: 600 }}>{sc.title}</span>
                    <span
                      className={`dp-chip ${
                        sc.is_clarification_demo
                          ? 'is-amber'
                          : sc.route_hint === 'dsl'
                            ? 'is-green'
                            : ''
                      }`}
                    >
                      {sc.is_clarification_demo
                        ? '澄清演示'
                        : sc.requires_python_approval
                          ? 'Python'
                          : 'DSL'}
                    </span>
                  </div>
                  <p className="dp-section-text" style={{ fontSize: 12.5 }}>
                    {sc.description}
                  </p>
                  <div className="dp-meta-chips">
                    {sc.dataset_files.map((f) => (
                      <span key={f} className="dp-chip">
                        <FileSpreadsheet size={11} />
                        {f}
                      </span>
                    ))}
                  </div>
                  <button
                    type="button"
                    className="dp-btn-secondary"
                    style={{ height: 32, marginTop: 4, fontSize: 12.5 }}
                    disabled={busy}
                    onClick={() => void onLoadScenario(sc)}
                  >
                    <Database size={13} />
                    <span>装载并预填问题</span>
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
