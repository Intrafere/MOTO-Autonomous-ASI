import React from 'react';
import CodexReasoningControl from './CodexReasoningControl';
import { normalizeOpenRouterReasoningEffort } from '../utils/openRouterSelection';
import { getCloudAccessProvider } from '../utils/oauthProviders';

// Reasoning-effort selector for a cloud subscription provider, driven by its
// registry entry. Renders nothing for providers or models without the control.
export default function CloudReasoningControl({
  provider,
  modelId,
  models = [],
  value,
  disabled = false,
  onChange,
}) {
  const entry = getCloudAccessProvider(provider);
  const reasoning = entry?.reasoning;
  if (!reasoning || !modelId) {
    return null;
  }
  if (reasoning.control === 'codex') {
    return (
      <CodexReasoningControl
        model={models.find((item) => item.id === modelId)}
        modelId={modelId}
        value={value}
        disabled={disabled}
        onChange={onChange}
      />
    );
  }
  if (reasoning.control === 'perModel') {
    return (
      <PerModelReasoningControl
        entry={entry}
        model={models.find((item) => item.id === modelId)}
        value={value}
        disabled={disabled}
        onChange={onChange}
      />
    );
  }
  if (reasoning.noEffortModels?.includes(modelId)) {
    return (
      <div className="settings-row">
        <label>Reasoning Effort</label>
        <small className="settings-hint">This model always reasons; it has no effort setting.</small>
      </div>
    );
  }
  return (
    <div className="settings-row">
      <label>Reasoning Effort</label>
      <select
        aria-label={reasoning.ariaLabel || `${entry.label} Reasoning Effort`}
        value={normalizeOpenRouterReasoningEffort(value, provider)}
        onChange={(event) => onChange(event.target.value)}
        disabled={disabled}
      >
        {reasoning.options.map((option) => (
          <option key={option.value} value={option.value}>{option.label}</option>
        ))}
      </select>
      {reasoning.hint && <small className="settings-hint">{reasoning.hint}</small>}
    </div>
  );
}

const EFFORT_ORDER = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'];

// Effort choices from the selected model's own setup: Auto (its highest level),
// each level it accepts from highest down, and none. A thinking-switch model
// offers only thinking on (Auto) or off (none).
function PerModelReasoningControl({ entry, model, value, disabled, onChange }) {
  const metadata = model?.provider_metadata || {};
  if (!metadata.supports_reasoning_effort) {
    return (
      <div className="settings-row">
        <label>Reasoning Effort</label>
        <small className="settings-hint">{entry.reasoning.setupHint}</small>
      </div>
    );
  }
  const thinkingSwitch = metadata.reasoning_style === 'thinking_switch';
  const levels = EFFORT_ORDER.filter((level) => (metadata.reasoning_efforts || []).includes(level)).reverse();
  const options = thinkingSwitch
    ? [
      { value: 'auto', label: 'Auto (thinking on)' },
      { value: 'none', label: 'none (thinking off)' },
    ]
    : [
      { value: 'auto', label: `Auto (${levels[0] || 'highest'})` },
      ...levels.map((level) => ({ value: level, label: level })),
      { value: 'none', label: 'none' },
    ];
  const current = String(value || '').trim().toLowerCase();
  const selected = options.some((option) => option.value === current) ? current : 'auto';
  return (
    <div className="settings-row">
      <label>Reasoning Effort</label>
      <select
        aria-label={entry.reasoning.ariaLabel || `${entry.label} Reasoning Effort`}
        value={selected}
        onChange={(event) => onChange(event.target.value)}
        disabled={disabled}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>{option.label}</option>
        ))}
      </select>
      <small className="settings-hint">
        {thinkingSwitch
          ? 'This model only turns thinking on or off; it has no effort levels.'
          : 'Auto uses the highest level this model is set up to accept.'}
      </small>
    </div>
  );
}
