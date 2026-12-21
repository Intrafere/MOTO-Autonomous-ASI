import { describe, expect, test } from 'vitest';
import {
  normalizeProofSelection,
  proofSelectionProblem,
  proofSelectionStartRole,
} from './proofRunOverrides';

const ROLE = {
  provider: 'openai_codex_oauth',
  model_id: 'gpt-6.2-sol',
  openrouter_provider: null,
  openrouter_reasoning_effort: 'auto',
  lm_studio_fallback_id: null,
  context_window: 500000,
  max_output_tokens: 104000,
  supercharge_enabled: true,
  supercharge_acceptance_depth: 2,
  temperature: null,
  max_call_seconds: null,
};

describe('saved proof selection model', () => {
  test('is off unless explicitly enabled', () => {
    expect(normalizeProofSelection(undefined)).toEqual({ enabled: false, role: null });
    expect(proofSelectionStartRole({ enabled: false, role: ROLE })).toBeNull();
    expect(proofSelectionProblem({ enabled: false, role: null })).toBe('');
  });

  test('an enabled role becomes the start request role and keeps Supercharge', () => {
    expect(proofSelectionStartRole({ enabled: true, role: ROLE })).toEqual({
      provider: 'openai_codex_oauth',
      model_id: 'gpt-6.2-sol',
      openrouter_provider: null,
      openrouter_reasoning_effort: 'auto',
      lm_studio_fallback_id: null,
      context_window: 500000,
      max_output_tokens: 104000,
      supercharge_enabled: true,
      supercharge_acceptance_depth: 2,
      temperature: null,
      max_call_seconds: null,
    });
  });

  test('an enabled but incomplete role blocks Start with a clear message', () => {
    expect(proofSelectionProblem({ enabled: true, role: { ...ROLE, model_id: '' } }))
      .toMatch(/^Proof Selection Model: Choose a proof selection model/);
    expect(proofSelectionProblem({ enabled: true, role: { ...ROLE, max_output_tokens: 600000 } }))
      .toMatch(/smaller than its context window/);
  });
});
