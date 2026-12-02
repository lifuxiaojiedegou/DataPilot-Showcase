import { useState } from 'react';
import { AlertCircle } from 'lucide-react';
import type { PendingInterruptView } from '../types';

interface ClarificationCardProps {
  pending: PendingInterruptView;
  busy: boolean;
  onResume: (payload: {
    interrupt_id: string;
    selected_option?: string;
    clarifications?: Record<string, string>;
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
  const [submitting, setSubmitting] = useState(false);

  const canSubmit = useSingleSelectOptions
    ? Boolean(selectedOption)
    : fields.every((field) => Boolean((fieldValues[field] ?? '').trim()));

  const handleConfirm = async () => {
    if (!canSubmit || submitting || busy) return;
    setSubmitting(true);
    try {
      if (useSingleSelectOptions) {
        await onResume({
          interrupt_id: pending.interrupt_id,
          selected_option: selectedOption,
        });
      } else {
        const clarifications: Record<string, string> = {};
        for (const field of fields) {
          clarifications[field] = (fieldValues[field] ?? '').trim();
        }
        await onResume({
          interrupt_id: pending.interrupt_id,
          clarifications,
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
          {fields.map((field) => (
            <label key={field} className="dp-clarify-field">
              {fields.length > 1 && <span className="dp-clarify-field-label">{field}</span>}
              <input
                type="text"
                className="dp-clarify-input"
                value={fieldValues[field] ?? ''}
                onChange={(e) =>
                  setFieldValues((prev) => ({
                    ...prev,
                    [field]: e.target.value,
                  }))
                }
                placeholder={
                  fields.length > 1 ? `请输入 ${field} 的口径说明…` : '请输入补充口径说明…'
                }
                disabled={busy || submitting}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    void handleConfirm();
                  }
                }}
              />
            </label>
          ))}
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
