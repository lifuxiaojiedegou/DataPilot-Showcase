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
  const [selectedOption, setSelectedOption] = useState<string>(pending.options[0]?.id ?? '');
  const [customText, setCustomText] = useState<string>('');
  const [submitting, setSubmitting] = useState(false);

  const hasOptions = pending.options.length > 0;
  const canSubmit = hasOptions ? Boolean(selectedOption) : Boolean(customText.trim());

  const handleConfirm = async () => {
    if (!canSubmit || submitting || busy) return;
    setSubmitting(true);
    try {
      if (hasOptions) {
        await onResume({
          interrupt_id: pending.interrupt_id,
          selected_option: selectedOption,
        });
      } else {
        const field = pending.clarification_fields[0] ?? 'clarification';
        await onResume({
          interrupt_id: pending.interrupt_id,
          clarifications: { [field]: customText.trim() },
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

      {hasOptions ? (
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
          <input
            type="text"
            className="dp-clarify-input"
            value={customText}
            onChange={(e) => setCustomText(e.target.value)}
            placeholder="请输入补充口径说明…"
            disabled={busy || submitting}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                void handleConfirm();
              }
            }}
          />
          <button
            type="button"
            className="dp-btn-primary"
            disabled={!canSubmit || busy || submitting}
            onClick={() => void handleConfirm()}
          >
            {submitting ? '正在继续…' : '确认并继续'}
          </button>
        </div>
      )}
    </section>
  );
}
