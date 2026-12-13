import React from 'react';
import { OWN_SETUP_PROVIDERS } from '../utils/oauthProviders';

// One provider button per provider with its own setup window (vLLM local
// servers and OpenAI-compatible endpoints), shown beside LM Studio in every
// role's provider toggle. One that is not set up yet stays disabled and says
// where to add it.
export default function LocalServerProviderButtons({
  provider,
  statusByProvider = {},
  disabled = false,
  onSelect,
}) {
  return OWN_SETUP_PROVIDERS.map((entry) => {
    const configured = Boolean(statusByProvider?.[entry.id]?.configured);
    return (
      <button
        key={entry.id}
        type="button"
        className={`provider-toggle-btn${provider === entry.id ? ' active-lm' : ''}`}
        disabled={disabled || !configured}
        style={!configured ? { color: '#666' } : undefined}
        onClick={() => {
          if (configured && provider !== entry.id) {
            onSelect(entry.id);
          }
        }}
        title={configured ? `Use your ${entry.loginLabel || entry.label}` : entry.unavailableTitle}
      >
        {entry.label}
      </button>
    );
  });
}
