import { useEffect, useRef, useState } from 'react';
import {
  Check,
  PanelLeftClose,
  PanelLeftOpen,
  Pencil,
  Plus,
  Trash2,
  X,
} from 'lucide-react';
import type { HealthStatus, SessionInfo } from '../types';
import { sessionDisplayTitle } from '../utils';

interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  sessions: SessionInfo[];
  activeSessionId: string;
  runningSessionId: string | null;
  deletingSessionId: string | null;
  health: HealthStatus | null;
  ragDocCount: number | null;
  onSelectSession: (sessionId: string) => void;
  onCreateSession: () => void;
  onRenameSession: (sessionId: string, newTitle: string) => Promise<void>;
  onDeleteSession: (sessionId: string) => void;
  busy: boolean;
}

export default function Sidebar({
  collapsed,
  onToggleCollapse,
  sessions,
  activeSessionId,
  runningSessionId,
  deletingSessionId,
  health,
  ragDocCount,
  onSelectSession,
  onCreateSession,
  onRenameSession,
  onDeleteSession,
  busy,
}: SidebarProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState('');
  const [savingRename, setSavingRename] = useState(false);
  const [statusOpen, setStatusOpen] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const footerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (editingId && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editingId]);

  useEffect(() => {
    if (!statusOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (footerRef.current && !footerRef.current.contains(e.target as Node)) {
        setStatusOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, [statusOpen]);

  const startRename = (session: SessionInfo, index: number) => {
    setEditingId(session.session_id);
    setDraftTitle(sessionDisplayTitle(session, index));
  };

  const commitRename = async () => {
    if (!editingId || savingRename) return;
    const trimmed = draftTitle.trim();
    const targetId = editingId;
    setEditingId(null);
    if (!trimmed) return;
    setSavingRename(true);
    try {
      await onRenameSession(targetId, trimmed);
    } finally {
      setSavingRename(false);
    }
  };

  const sandboxReady = Boolean(health?.ready);
  const ragReady = Boolean(health?.rag_available);
  const mcpReady = Boolean(health?.mcp_endpoint && health.mcp_tools.length > 0);

  return (
    <aside className={`dp-sidebar ${collapsed ? 'is-collapsed' : ''}`} aria-label="会话列表与系统状态">
      <div className="dp-sidebar-head">
        <div className="dp-brand" title="DataPilot">
          <span className="dp-brand-mark" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 32 32" fill="none">
              <polygon
                points="16,3 27,9.5 27,22.5 16,29 5,22.5 5,9.5"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinejoin="round"
              />
              <path
                d="M16 3V29M5 9.5L16 16L27 9.5"
                stroke="currentColor"
                strokeWidth="1.7"
                strokeLinejoin="round"
              />
            </svg>
          </span>
          {!collapsed && <span className="dp-brand-name">DataPilot</span>}
        </div>
        <button
          type="button"
          className="dp-icon-btn"
          onClick={onToggleCollapse}
          title={collapsed ? '展开侧边栏' : '收起侧边栏'}
          aria-label={collapsed ? '展开侧边栏' : '收起侧边栏'}
        >
          {collapsed ? <PanelLeftOpen size={17} /> : <PanelLeftClose size={17} />}
        </button>
      </div>

      <button
        type="button"
        className="dp-new-session-btn"
        onClick={onCreateSession}
        disabled={busy}
        title="新建会话"
      >
        <Plus size={16} strokeWidth={2.2} />
        {!collapsed && <span>新建会话</span>}
      </button>

      {!collapsed && (
        <nav className="dp-session-list" aria-label="历史会话">
          {sessions.map((session, idx) => {
            const isActive = session.session_id === activeSessionId;
            const isRunning = session.session_id === runningSessionId;
            const isEditing = editingId === session.session_id;
            const label = sessionDisplayTitle(session, idx);

            return (
              <div
                key={session.session_id}
                className={`dp-session-item ${isActive ? 'is-active' : ''}`}
              >
                {isEditing ? (
                  <>
                    <input
                      ref={inputRef}
                      className="dp-session-rename-input"
                      value={draftTitle}
                      maxLength={80}
                      onChange={(e) => setDraftTitle(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          void commitRename();
                        } else if (e.key === 'Escape') {
                          setEditingId(null);
                        }
                      }}
                      onBlur={() => void commitRename()}
                      aria-label="编辑会话名称"
                    />
                    <button
                      type="button"
                      className="dp-session-mini-btn"
                      onMouseDown={(e) => e.preventDefault()}
                      onClick={() => void commitRename()}
                      title="保存"
                    >
                      <Check size={14} />
                    </button>
                  </>
                ) : (
                  <>
                    <button
                      type="button"
                      className="dp-session-select"
                      onClick={() => onSelectSession(session.session_id)}
                      title={label}
                    >
                      {isRunning && <span className="dp-session-pulse" title="运行中" />}
                      <span className="dp-session-label">{label}</span>
                    </button>
                    <div className="dp-session-actions">
                      <button
                        type="button"
                        className="dp-session-mini-btn"
                        onClick={() => startRename(session, idx)}
                        title="重命名会话"
                        aria-label={`重命名 ${label}`}
                      >
                        <Pencil size={13} />
                      </button>
                      <button
                        type="button"
                        className="dp-session-mini-btn is-danger"
                        disabled={isRunning || deletingSessionId === session.session_id}
                        onClick={() => onDeleteSession(session.session_id)}
                        title={isRunning ? '运行中的会话无法删除' : '删除会话'}
                        aria-label={`删除 ${label}`}
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  </>
                )}
              </div>
            );
          })}
        </nav>
      )}

      {collapsed && <div className="dp-session-list" />}

      <div className="dp-sidebar-footer" ref={footerRef}>
        <button
          type="button"
          className="dp-status-trigger"
          onClick={() => setStatusOpen((prev) => !prev)}
          title="查看沙箱、词典 RAG 与 MCP 运行状态"
        >
          <span className="dp-status-dots" aria-hidden="true">
            <span className={`dp-dot ${sandboxReady ? 'is-ok' : 'is-bad'}`} />
            <span className={`dp-dot ${ragReady ? 'is-ok' : 'is-warn'}`} />
            <span className={`dp-dot ${mcpReady ? 'is-ok' : 'is-warn'}`} />
          </span>
          {!collapsed && (
            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {sandboxReady ? '沙箱就绪' : '沙箱未就绪'} · 词典 RAG · MCP
            </span>
          )}
        </button>

        {statusOpen && (
          <div className="dp-status-popover" role="dialog" aria-label="系统运行状态">
            <div className="dp-status-popover-head">
              <span>运行环境状态</span>
              <button
                type="button"
                className="dp-icon-btn"
                onClick={() => setStatusOpen(false)}
                aria-label="关闭状态弹窗"
              >
                <X size={15} />
              </button>
            </div>
            <div className="dp-status-kv">
              <div className="dp-status-kv-row">
                <span className="dp-status-kv-key">规划模型</span>
                <span className="dp-status-kv-val">
                  {health?.llm?.enabled
                    ? `实时 LLM · ${health.llm.model ?? 'configured'}`
                    : '离线演示模式'}
                </span>
              </div>
              {health?.llm?.enabled && (
                <div className="dp-status-kv-row">
                  <span className="dp-status-kv-key">AI 解读</span>
                  <span className="dp-status-kv-val">
                    {health.llm.narrate ? '已开启（数字落地校验）' : '已关闭'}
                  </span>
                </div>
              )}
              <div className="dp-status-kv-row">
                <span className="dp-status-kv-key">隔离沙箱</span>
                <span className="dp-status-kv-val">
                  {sandboxReady ? (health?.slot_busy ? '就绪（执行中）' : '就绪（空闲）') : '未就绪'}
                </span>
              </div>
              <div className="dp-status-kv-row">
                <span className="dp-status-kv-key">镜像摘要</span>
                <span className="dp-status-kv-val">
                  {health?.image_id ? health.image_id.slice(0, 22) + '…' : '—'}
                </span>
              </div>
              <div className="dp-status-kv-row">
                <span className="dp-status-kv-key">离线词典 RAG</span>
                <span className="dp-status-kv-val">
                  {ragReady ? `已校验${ragDocCount !== null ? ` (${ragDocCount} 词条)` : ''}` : '未加载'}
                </span>
              </div>
              <div className="dp-status-kv-row">
                <span className="dp-status-kv-key">MCP 端点</span>
                <span className="dp-status-kv-val">{health?.mcp_endpoint ?? '未启用'}</span>
              </div>
              {health?.mcp_tools && health.mcp_tools.length > 0 && (
                <div className="dp-status-kv-row">
                  <span className="dp-status-kv-key">MCP 工具</span>
                  <span className="dp-status-kv-val">{health.mcp_tools.join(', ')}</span>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
