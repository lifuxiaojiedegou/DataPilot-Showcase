import { useRef, useState } from 'react';
import { AlertCircle } from 'lucide-react';
import type { PendingInterruptView } from '../types';

const CLARIFICATION_FIELD_META: Record<string, { label: string; example: string }> = {
  date_range: { label: '统计期间', example: '例如：最近 30 天，或按表内日期填写起止时间' },
  time_range: { label: '时间范围', example: '例如：最近 30 天，或按表内日期填写起止时间' },
  period: { label: '统计周期', example: '例如：最近 30 天 / 表内某个季度或月份' },
  start_date: { label: '起始日期', example: '例如：按表内日期填写 YYYY-MM-DD' },
  end_date: { label: '截止日期', example: '例如：按表内日期填写 YYYY-MM-DD' },
  metric: { label: '统计指标', example: '例如：净销售额（剔除退单）' },
  compare_metric: { label: '比较指标', example: '例如：毛利率 / 订单总金额' },
  denominator: { label: '分母口径', example: '例如：期初期末平均所有者权益' },
  deduplication: { label: '去重口径', example: '例如：按订单号保留导入序号最小的一条' },
  dedup_rule: { label: '去重口径', example: '例如：按订单号保留最新一条' },
  group_by: { label: '分组维度', example: '例如：按城市 / 按门店品类' },
  dimension: { label: '分析维度', example: '例如：按区域与月份分组' },
  filter: { label: '筛选范围', example: '例如：仅统计已完成订单' },
  scope: { label: '统计范围', example: '例如：全部直营门店' },
  currency: { label: '币种口径', example: '例如：人民币（CNY）' },
  published_at_column: {
    label: '财报披露日期列',
    example: '例如：c04（公告日 / 披露日期，用于防未来数据）',
  },
  region: { label: '区域范围', example: '例如：华东区' },
  aggregation: { label: '汇总方式', example: '例如：求和 / 平均值' },
  clarification: { label: '补充口径说明', example: '例如：仅统计未退款订单的销售额' },
};

function getFieldMeta(field: string): { label: string; example: string } {
  const normalized = field.trim().toLowerCase();
  const known = CLARIFICATION_FIELD_META[normalized];
  if (known) return known;
  return {
    label: field,
    example: `请输入「${field}」的口径说明…`,
  };
}

interface ClarificationCardProps {
  pending: PendingInterruptView;
  busy: boolean;
  onResume: (payload: {
    interrupt_id: string;
    selected_option?: string;
    clarifications?: Record<string, string>;
    authorize_python?: boolean;
  }) => Promise<void>;
  onCancel: (interruptId: string) => Promise<void>;
}

/**
 * Caller MUST pass key={`${sessionId}:${pending.interrupt_id}`} so form state
 * is strictly isolated across sessions and interrupts.
 */
export default function ClarificationCard({
  pending,
  busy,
  onResume,
  onCancel,
}: ClarificationCardProps) {
  const fields =
    pending.clarification_fields.length > 0 ? pending.clarification_fields : ['clarification'];
  const useSingleSelectOptions = fields.length === 1 && pending.options.length > 0;

  const [selectedOption, setSelectedOption] = useState<string>(pending.options[0]?.id ?? '');
  const [fieldValues, setFieldValues] = useState<Record<string, string>>(() =>
    Object.fromEntries(fields.map((f) => [f, ''])),
  );
  const [confirmPythonAuth, setConfirmPythonAuth] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const isComposingRef = useRef(false);
  const inputRefs = useRef<Record<string, HTMLInputElement | null>>({});

  const canSubmit = useSingleSelectOptions
    ? Boolean(selectedOption)
    : fields.every((field) => Boolean((fieldValues[field] ?? '').trim()));

  const handleConfirm = async () => {
    if (!canSubmit || submitting || busy) return;
    setSubmitting(true);
    try {
      const authField = confirmPythonAuth ? { authorize_python: true } : {};
      if (useSingleSelectOptions) {
        await onResume({
          interrupt_id: pending.interrupt_id,
          selected_option: selectedOption,
          ...authField,
        });
      } else {
        const clarifications: Record<string, string> = {};
        for (const field of fields) {
          clarifications[field] = (fieldValues[field] ?? '').trim();
        }
        await onResume({
          interrupt_id: pending.interrupt_id,
          clarifications,
          ...authField,
        });
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section className="dp-clarify-card" aria-label="口径确认">
      <div className="dp-clarify-head">
        <span className="dp-clarify-title">
          <AlertCircle size={16} />
          <span>需要确认口径</span>
        </span>
        <button
          type="button"
          className="dp-ghost-link"
          disabled={busy || submitting}
          onClick={() => void onCancel(pending.interrupt_id)}
        >
          取消澄清
        </button>
      </div>

      <p className="dp-clarify-prompt">{pending.prompt_text}</p>

      {useSingleSelectOptions ? (
        <div className="dp-clarify-row">
          {pending.options.map((opt) => {
            const checked = selectedOption === opt.id;
            return (
              <label
                key={opt.id}
                className={`dp-clarify-option ${checked ? 'is-selected' : ''}`}
              >
                <input
                  type="radio"
                  name={`clarify-${pending.interrupt_id}`}
                  checked={checked}
                  disabled={busy || submitting}
                  onChange={() => setSelectedOption(opt.id)}
                />
                <span className="dp-clarify-option-body">
                  <span className="dp-clarify-option-label">{opt.label}</span>
                  {opt.impact && <span className="dp-clarify-option-impact">{opt.impact}</span>}
                </span>
              </label>
            );
          })}
          {pending.authorize_python_requested && (
            <label
              className="dp-clarify-option"
              style={{ marginTop: 4, borderStyle: 'dashed' }}
            >
              <input
                type="checkbox"
                checked={confirmPythonAuth}
                disabled={busy || submitting}
                onChange={(e) => setConfirmPythonAuth(e.target.checked)}
              />
              <span className="dp-clarify-option-body">
                <span className="dp-clarify-option-label">
                  为本次续跑重新确认一次性 Python 沙箱授权
                </span>
                <span className="dp-clarify-option-impact">
                  原提问曾开启一次性 Python 授权；因暂停澄清，需对本次新运行重新确认授权（仅本次有效）
                </span>
              </span>
            </label>
          )}
          <div className="dp-clarify-actions">
            <button
              type="button"
              className="dp-btn-primary"
              disabled={!canSubmit || busy || submitting}
              onClick={() => void handleConfirm()}
            >
              {submitting ? '正在继续…' : '确认并继续'}
            </button>
          </div>
        </div>
      ) : (
        <div className="dp-clarify-row">
          {fields.map((field, idx) => {
            const meta = getFieldMeta(field);
            const showLabel = fields.length > 1 || field !== 'clarification';
            return (
              <label key={field} className="dp-clarify-field">
                {showLabel && <span className="dp-clarify-field-label">{meta.label}</span>}
                <input
                  ref={(el) => {
                    inputRefs.current[field] = el;
                  }}
                  type="text"
                  className="dp-clarify-input"
                  value={fieldValues[field] ?? ''}
                  onChange={(e) =>
                    setFieldValues((prev) => ({
                      ...prev,
                      [field]: e.target.value,
                    }))
                  }
                  onCompositionStart={() => {
                    isComposingRef.current = true;
                  }}
                  onCompositionEnd={() => {
                    isComposingRef.current = false;
                  }}
                  placeholder={meta.example}
                  disabled={busy || submitting}
                  onKeyDown={(e) => {
                    if (e.key !== 'Enter') return;
                    if (
                      isComposingRef.current ||
                      e.nativeEvent.isComposing ||
                      e.keyCode === 229
                    ) {
                      return;
                    }
                    e.preventDefault();
                    if (canSubmit) {
                      void handleConfirm();
                      return;
                    }
                    const nextField = fields
                      .slice(idx + 1)
                      .find((f) => !(fieldValues[f] ?? '').trim());
                    if (nextField) {
                      inputRefs.current[nextField]?.focus();
                    }
                  }}
                />
              </label>
            );
          })}
          {pending.authorize_python_requested && (
            <label
              className="dp-clarify-option"
              style={{ marginTop: 4, borderStyle: 'dashed' }}
            >
              <input
                type="checkbox"
                checked={confirmPythonAuth}
                disabled={busy || submitting}
                onChange={(e) => setConfirmPythonAuth(e.target.checked)}
              />
              <span className="dp-clarify-option-body">
                <span className="dp-clarify-option-label">
                  为本次续跑重新确认一次性 Python 沙箱授权
                </span>
                <span className="dp-clarify-option-impact">
                  原提问曾开启一次性 Python 授权；因暂停澄清，需对本次新运行重新确认授权（仅本次有效）
                </span>
              </span>
            </label>
          )}
          <div className="dp-clarify-actions">
            <button
              type="button"
              className="dp-btn-primary"
              disabled={!canSubmit || busy || submitting}
              onClick={() => void handleConfirm()}
            >
              {submitting ? '正在继续…' : '确认并继续'}
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
