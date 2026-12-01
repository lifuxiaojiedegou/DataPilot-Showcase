import { ArrowUpRight, ShieldCheck, Sparkles, Upload } from 'lucide-react';
import type { ScenarioView } from '../types';

interface WelcomeViewProps {
  scenarios: ScenarioView[];
  busy: boolean;
  onSelectScenario: (scenario: ScenarioView) => void;
  onOpenUpload: () => void;
}

export default function WelcomeView({
  scenarios,
  busy,
  onSelectScenario,
  onOpenUpload,
}: WelcomeViewProps) {
  const featured = scenarios.slice(0, 4);

  return (
    <section className="dp-welcome" aria-label="开始分析">
      <div className="dp-welcome-hero">
        <span className="dp-welcome-badge">
          <ShieldCheck size={14} />
          <span>确定性 DSL 验核 · 离线隔离沙箱 · 行级证据溯源</span>
        </span>
        <h1 className="dp-welcome-title">让每一笔经营与财务结论都有据可查</h1>
        <p className="dp-welcome-sub">
          选择一个内置示例场景立刻体验，或直接上传本地 CSV / Excel 表格。每个结论都会附上口径卡、可验证结果表与行级证据。
        </p>
      </div>

      {featured.length > 0 && (
        <div className="dp-scenario-grid">
          {featured.map((scenario) => (
            <button
              key={scenario.id}
              type="button"
              className="dp-scenario-card"
              disabled={busy}
              onClick={() => onSelectScenario(scenario)}
            >
              <div className="dp-scenario-card-head">
                <span className="dp-scenario-card-title">{scenario.title}</span>
                <ArrowUpRight size={16} color="var(--dp-muted)" />
              </div>
              <p className="dp-scenario-card-desc">{scenario.description}</p>
              <div className="dp-meta-chips">
                <span
                  className={`dp-chip ${
                    scenario.is_clarification_demo
                      ? 'is-amber'
                      : scenario.route_hint === 'dsl'
                        ? 'is-green'
                        : ''
                  }`}
                >
                  {scenario.is_clarification_demo
                    ? '口径澄清演示'
                    : scenario.route_hint === 'dsl'
                      ? '确定性 DSL'
                      : scenario.requires_python_approval
                        ? '沙箱 Python'
                        : '决策分析'}
                </span>
                {scenario.dataset_files.slice(0, 2).map((file) => (
                  <span key={file} className="dp-chip">
                    {file}
                  </span>
                ))}
              </div>
              <span className="dp-scenario-card-q">“{scenario.question}”</span>
            </button>
          ))}
        </div>
      )}

      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <button type="button" className="dp-btn-secondary" onClick={onOpenUpload} disabled={busy}>
          <Upload size={15} />
          <span>上传本地 CSV / Excel</span>
        </button>
        <span style={{ fontSize: 12.5, color: 'var(--dp-muted)', display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <Sparkles size={13} />
          <span>所有 Excel 解析均在离线 Docker 沙箱内完成，宿主机永不直接读取</span>
        </span>
      </div>
    </section>
  );
}
