import { roleFromSettings, roleToSettings } from '../components/translation/translatorRoleConfig';
import { normalizeSuperchargeAcceptanceDepth } from './superchargeDepth';

// Per-run options of a user-started proof check (the proof-check menu's Advanced
// section): a different proof-solving or Validator model for this run only, and how many
// rounds in a row may find nothing before a continuous run ends.

export const DEFAULT_EMPTY_ROUND_LIMIT = 10;

export const PROOF_RUN_MODEL_TITLE = 'Proof Model for This Run';

export const PROOF_RUN_VALIDATOR_TITLE = 'Validator Model for This Run';

// snake_case proof role (as the proof runtime snapshot holds it) -> RoleModelEditor config.
export function proofRoleToEditorConfig(role, options = {}) {
  return {
    ...roleFromSettings(role, options),
    superchargeEnabled: Boolean(role?.supercharge_enabled),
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
