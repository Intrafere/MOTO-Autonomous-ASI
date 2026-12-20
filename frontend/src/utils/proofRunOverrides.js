import { roleFromSettings, roleToSettings } from '../components/translation/translatorRoleConfig';
import { normalizeSuperchargeAcceptanceDepth } from './superchargeDepth';
import { parseConcurrentProofAttempts } from './proofRuntimeSettings';

// Per-run options of a user-started proof check (the proof-check menu's Advanced
// section): a different proof-solving or Validator model for this run only, how many
// rounds in a row may find nothing before a continuous run ends, and how many proof
// attempts run at once (Concurrent Proof Attempts) for this run.

export const DEFAULT_EMPTY_ROUND_LIMIT = 10;

// Text typed in the concurrent-attempts box -> null while blank (keep the saved
// setting), a whole number from 0 (no limit) to the setting's maximum, or NaN while invalid.
export function parseRunConcurrencyInput(text) {
  const trimmed = String(text ?? '').trim();
  if (trimmed === '') return null;
  const parsed = parseConcurrentProofAttempts(trimmed);
  return parsed === null ? Number.NaN : parsed;
}

export const PROOF_RUN_MODEL_TITLE = 'Proof Model for This Run';

export const PROOF_RUN_VALIDATOR_TITLE = 'Validator Model for This Run';

// snake_case proof role (as the proof runtime snapshot holds it) -> RoleModelEditor config.
// Supercharge always starts off for a per-run model, even when the saved role uses it;
// the saved Acceptance Depth is kept for when the user turns it on.
export function proofRoleToEditorConfig(role, options = {}) {
  return {
    ...roleFromSettings(role, options),
    superchargeEnabled: false,
    superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(role?.supercharge_acceptance_depth),
  };
}

// RoleModelEditor config -> the `proof_model_override` / `validator_model_override` request role.
export function editorConfigToProofRole(config, options = {}) {
  return {
    ...roleToSettings(config, options),
    supercharge_enabled: Boolean(config?.superchargeEnabled),
    supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(config?.superchargeAcceptanceDepth),
  };
}

const MODEL_PROBLEM_WORDING = {
  proof: { name: 'model', checkbox: 'Use a different proof model' },
  validator: { name: 'Validator model', checkbox: 'Use a different Validator model' },
};

// First problem that keeps the chosen model (kind 'proof' or 'validator') from
// starting, or '' when it is usable.
export function proofRunModelProblem(config, { lmStudioEnabled = true, kind = 'proof' } = {}) {
  const wording = MODEL_PROBLEM_WORDING[kind] || MODEL_PROBLEM_WORDING.proof;
  const role = editorConfigToProofRole(config, { lmStudioEnabled });
  if (!lmStudioEnabled && config?.provider && config.provider !== 'openrouter') {
    return 'This deployment runs proof models on OpenRouter only.';
  }
  if (!role.model_id) {
    return `Choose a ${wording.name} for this proof run, or turn off "${wording.checkbox}".`;
  }
  if (!role.context_window || !role.max_output_tokens) {
    return `Enter a context window and max output tokens greater than 0 for this proof run's ${wording.name}.`;
  }
  if (role.max_output_tokens >= role.context_window) {
    return `This proof run's ${wording.name} max output tokens must be smaller than its context window.`;
  }
  return '';
}

// Text typed in the empty-round box -> a whole number of 0 or more, or null while invalid.
export function parseEmptyRoundLimitInput(text) {
  const trimmed = String(text ?? '').trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const value = Number(trimmed);
  return Number.isSafeInteger(value) && value <= 1000000 ? value : null;
}
