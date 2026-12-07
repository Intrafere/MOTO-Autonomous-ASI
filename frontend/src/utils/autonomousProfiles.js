import { loadModelCache, getModelApiId } from './modelCache';
import { CLOUD_ACCESS_PROVIDERS } from './oauthProviders';
import { normalizeRoleTemperature } from './roleTemperature';
import {
  computeCodexAutoSettings,
  computeCloudAccessAutoSettings,
  computeCloudProviderAutoSettings,
  computeXAIGrokAutoSettings,
  DEFAULT_CONTEXT_WINDOW,
  DEFAULT_MAX_OUTPUT_TOKENS,
  DEFAULT_OPENROUTER_REASONING_EFFORT,
  normalizeOpenRouterReasoningEffort,
} from './openRouterSelection';

export function enabledCompetitionSecondaries(value) {
  return value?.enabled === true && Array.isArray(value.secondaries) ? value.secondaries : [];
}

export function normalizeProofCompetition(value = {}) {
  return {
    enabled: value?.enabled === true,
    secondaries: (Array.isArray(value?.secondaries) ? value.secondaries : [])
      .filter(role => role && typeof role === 'object' && !Array.isArray(role))
      .map(role => ({
        provider: role.provider || 'lm_studio',
        model_id: role.model_id || '',
        context_window: role.context_window ?? DEFAULT_CONTEXT_WINDOW,
        max_tokens: role.max_tokens ?? DEFAULT_MAX_OUTPUT_TOKENS,
        openrouter_provider: role.openrouter_provider || null,
        openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(role.openrouter_reasoning_effort, role.provider),
        lm_studio_fallback_id: role.lm_studio_fallback_id || null,
        supercharge_enabled: role.supercharge_enabled === true,
        temperature: normalizeRoleTemperature(role.temperature),
      })),
  };
}

export const AUTONOMOUS_SETTINGS_STORAGE_KEY = 'autonomous_research_settings';
export const AUTONOMOUS_PROFILES_STORAGE_KEY = 'autonomous_research_profiles';
export const STARTUP_PROVIDER_CHOICE_STORAGE_KEY = 'startup_provider_choice';
export const LM_STUDIO_STARTUP_CHOICE = 'lm_studio';
export const OPENAI_CODEX_STARTUP_CHOICE = 'openai_codex_oauth';
export const VLLM_STARTUP_CHOICE = 'vllm';
export const XAI_GROK_STARTUP_CHOICE = 'xai_grok_oauth';
export const RECOMMENDED_PROFILE_KEY = 'recommended_slower_affordable_higher_knowledge';
export const RECOMMENDED_LAB_FAST_PROFILE_KEY = 'recommended_lab_fast_costly_extra_high';
export const RECOMMENDED_LAB_MAX_PROFILE_KEY = 'recommended_lab_slow_costly_max';
export const RECOMMENDED_PROFILE_KEYS = [
  RECOMMENDED_PROFILE_KEY,
  RECOMMENDED_LAB_FAST_PROFILE_KEY,
  RECOMMENDED_LAB_MAX_PROFILE_KEY,
];
const CLAUDE_OPUS_LATEST_MODEL = '~anthropic/claude-opus-latest';
const LEGACY_WRITER_SNAKE_PREFIX = ['high', 'context'].join('_');
const LEGACY_WRITER_PROFILE_KEY = ['high', 'Context'].join('');

const isMeaningfulWriterLocal = (value, suffix) => {
  if (value === undefined || value === null) return false;
  if (typeof value === 'string' && value.trim() === '') return false;
  if ((suffix === 'context_window' || suffix === 'max_tokens') && Number(value) <= 0) return false;
  return true;
};

const readWriterLocal = (localConfig = {}, suffix) => {
  const current = localConfig[`writer_${suffix}`];
  if (isMeaningfulWriterLocal(current, suffix)) {
    return current;
  }
  return localConfig[`${LEGACY_WRITER_SNAKE_PREFIX}_${suffix}`];
};

const isMeaningfulProfileValue = (value) => (
  value !== undefined
  && value !== null
  && !(typeof value === 'string' && value.trim() === '')
);

const normalizeProfileWriter = (profile = {}) => {
  const current = profile.writer || {};
  const legacy = profile[LEGACY_WRITER_PROFILE_KEY] || {};
  if (!isMeaningfulProfileValue(current.modelId) && isMeaningfulProfileValue(legacy.modelId)) {
    return {
      ...current,
      ...Object.fromEntries(
        Object.entries(legacy).filter(([, value]) => isMeaningfulProfileValue(value))
      ),
    };
  }
  return current;
};

const normalizeProfileRigor = (profile = {}) => {
  const current = profile.highParam || {};
  const legacyCritique = profile.critique || {};
  if (!isMeaningfulProfileValue(current.modelId) && isMeaningfulProfileValue(legacyCritique.modelId)) {
    return {
      ...current,
      ...Object.fromEntries(
        Object.entries(legacyCritique).filter(([, value]) => isMeaningfulProfileValue(value))
      ),
    };
  }
  return current;
};

const DEFAULT_SUBMITTER_CONFIG = {
  submitterId: 1,
  provider: 'lm_studio',
  modelId: '',
  openrouterProvider: null,
  openrouterReasoningEffort: DEFAULT_OPENROUTER_REASONING_EFFORT,
  lmStudioFallbackId: null,
  contextWindow: DEFAULT_CONTEXT_WINDOW,
  maxOutputTokens: DEFAULT_MAX_OUTPUT_TOKENS,
  superchargeEnabled: false,
  temperature: null,
};

// NOTE: DEFAULT_OPENROUTER_SUBMITTER_CONFIGS and DEFAULT_LOCAL_CONFIG are derived
// from RECOMMENDED_PROFILES[RECOMMENDED_PROFILE_KEY] further below so the "default"
// startup configuration and the selectable recommended profile stay in sync.
// Update the recommended profile below to change what a fresh install runs with.

const GEMINI_FLASH_LATEST_PROFILE_CONFIG = {
  modelId: '~google/gemini-flash-latest',
  provider: 'openrouter',
  openrouterProvider: null,
  lmStudioFallbackId: null,
  contextWindow: 1048576,
  maxOutputTokens: 65536,
};

const MINIMAX_M3_PROFILE_CONFIG = {
  modelId: 'minimax/minimax-m3',
  provider: 'openrouter',
  openrouterProvider: null,
  lmStudioFallbackId: null,
  contextWindow: 1048576,
  maxOutputTokens: 131072,
};

const DEFAULT_LM_LOCAL_CONFIG = {
  validator_provider: 'lm_studio',
  validator_model: '',
  validator_openrouter_provider: null,
  validator_openrouter_reasoning_effort: DEFAULT_OPENROUTER_REASONING_EFFORT,
  validator_lm_studio_fallback: null,
  validator_context_window: DEFAULT_CONTEXT_WINDOW,
  validator_max_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
  validator_supercharge_enabled: false,
  validator_temperature: null,
  assistant_provider: 'lm_studio',
  assistant_model: '',
  assistant_openrouter_provider: null,
  assistant_openrouter_reasoning_effort: DEFAULT_OPENROUTER_REASONING_EFFORT,
  assistant_lm_studio_fallback: null,
  assistant_context_window: DEFAULT_CONTEXT_WINDOW,
  assistant_max_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
  assistant_supercharge_enabled: false,
  assistant_temperature: null,
  writer_provider: 'lm_studio',
  writer_model: '',
  writer_openrouter_provider: null,
  writer_openrouter_reasoning_effort: DEFAULT_OPENROUTER_REASONING_EFFORT,
  writer_lm_studio_fallback: null,
  writer_context_window: DEFAULT_CONTEXT_WINDOW,
  writer_max_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
  writer_supercharge_enabled: false,
  writer_temperature: null,
  high_param_provider: 'lm_studio',
  high_param_model: '',
  high_param_openrouter_provider: null,
  high_param_openrouter_reasoning_effort: DEFAULT_OPENROUTER_REASONING_EFFORT,
  high_param_lm_studio_fallback: null,
  high_param_context_window: DEFAULT_CONTEXT_WINDOW,
  high_param_max_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
  high_param_supercharge_enabled: false,
  high_param_temperature: null,
};

const DEFAULT_CODEX_STARTUP_MODEL = Object.freeze({
  id: 'gpt-5.3-codex-spark-high',
  name: 'GPT-5.3 Codex Spark (high)',
  canonical_model: 'gpt-5.3-codex-spark',
  reasoning_effort: 'high',
  context_length: 128000,
  max_output_tokens: 32768,
});
const PUBLIC_CODEX_STARTUP_MODELS = Object.freeze([
  DEFAULT_CODEX_STARTUP_MODEL,
  Object.freeze({
    id: 'gpt-5.5',
    name: 'gpt-5.5',
    context_length: 400000,
    max_output_tokens: 128000,
  }),
  Object.freeze({
    id: 'gpt-5.5-mini',
    name: 'gpt-5.5-mini',
    context_length: 400000,
    max_output_tokens: 128000,
  }),
  Object.freeze({
    id: 'gpt-5.4',
    name: 'gpt-5.4',
    context_length: 400000,
    max_output_tokens: 128000,
  }),
  Object.freeze({
    id: 'gpt-5.4-mini',
    name: 'gpt-5.4-mini',
    context_length: 400000,
    max_output_tokens: 128000,
  }),
]);
const DEFAULT_XAI_GROK_STARTUP_MODEL = Object.freeze({
  id: 'grok-4.3',
  name: 'grok-4.3',
  context_length: 1000000,
  max_output_tokens: 131072,
});
const PUBLIC_XAI_GROK_STARTUP_MODELS = Object.freeze([
  DEFAULT_XAI_GROK_STARTUP_MODEL,
  Object.freeze({
    id: 'grok-4.2',
    name: 'grok-4.2',
    context_length: 1000000,
    max_output_tokens: 131072,
  }),
  Object.freeze({
    id: 'grok-4',
    name: 'grok-4',
    context_length: 1000000,
    max_output_tokens: 131072,
  }),
]);

const createDefaultSubmitterConfigs = (modelId = '') => (
  [1, 2, 3].map((submitterId) => ({
    ...DEFAULT_SUBMITTER_CONFIG,
    submitterId,
    modelId,
  }))
);

export const RECOMMENDED_PROFILES = {
  [RECOMMENDED_PROFILE_KEY]: {
    name: 'Slow, affordable, high knowledge',
    numSubmitters: 3,
    submitters: [
      {
        modelId: 'google/gemini-3.1-pro-preview',
        provider: 'openrouter',
        openrouterProvider: null,
        lmStudioFallbackId: null,
        contextWindow: 1048576,
        maxOutputTokens: 65500,
      },
      {
        ...MINIMAX_M3_PROFILE_CONFIG,
      },
      {
        modelId: 'deepseek/deepseek-v4-pro',
        provider: 'openrouter',
        openrouterProvider: null,
        lmStudioFallbackId: null,
        contextWindow: 1048576,
        maxOutputTokens: 65500,
      },
    ],
    validator: {
      ...MINIMAX_M3_PROFILE_CONFIG,
    },
    writer: {
      modelId: 'google/gemini-3.1-pro-preview',
      provider: 'openrouter',
      openrouterProvider: null,
      lmStudioFallbackId: null,
      contextWindow: 1048576,
      maxOutputTokens: 65500,
    },
    highParam: {
      modelId: 'google/gemini-3.1-pro-preview',
      provider: 'openrouter',
      openrouterProvider: null,
      lmStudioFallbackId: null,
      contextWindow: 1048576,
      maxOutputTokens: 65500,
    },
  },
  [RECOMMENDED_LAB_FAST_PROFILE_KEY]: {
    name: 'Lab grade, fast, costly (starts at ~$10 per hour), extra-high knowledge',
    numSubmitters: 3,
    submitters: [
      {
        modelId: 'openai/gpt-5.5',
        provider: 'openrouter',
        openrouterProvider: null,
        lmStudioFallbackId: null,
        contextWindow: 1050000,
        maxOutputTokens: 128000,
      },
      {
        ...MINIMAX_M3_PROFILE_CONFIG,
      },
      {
        modelId: 'deepseek/deepseek-v4-pro',
        provider: 'openrouter',
        openrouterProvider: null,
        lmStudioFallbackId: null,
        contextWindow: 1048576,
        maxOutputTokens: 65500,
      },
    ],
    validator: {
      ...GEMINI_FLASH_LATEST_PROFILE_CONFIG,
    },
    writer: {
      modelId: 'openai/gpt-5.5',
      provider: 'openrouter',
      openrouterProvider: null,
      lmStudioFallbackId: null,
      contextWindow: 1050000,
      maxOutputTokens: 128000,
    },
    highParam: {
      modelId: CLAUDE_OPUS_LATEST_MODEL,
      provider: 'openrouter',
      openrouterProvider: null,
      lmStudioFallbackId: null,
      contextWindow: 1000000,
      maxOutputTokens: 128000,
    },
  },
  [RECOMMENDED_LAB_MAX_PROFILE_KEY]: {
    name: 'Lab grade, SOTA models, slower, very costly (starts at ~$40 per hour), max knowledge, too expensive and overkill for most home users',
    numSubmitters: 4,
    submitters: [
      {
        modelId: CLAUDE_OPUS_LATEST_MODEL,
        provider: 'openrouter',
        openrouterProvider: null,
        lmStudioFallbackId: null,
        contextWindow: 1000000,
        maxOutputTokens: 128000,
      },
      {
        modelId: 'openai/gpt-5.5-pro',
        provider: 'openrouter',
        openrouterProvider: null,
        lmStudioFallbackId: null,
        contextWindow: 1050000,
        maxOutputTokens: 128000,
      },
      {
        modelId: 'x-ai/grok-4.20-multi-agent',
        provider: 'openrouter',
        openrouterProvider: null,
        lmStudioFallbackId: null,
        contextWindow: 2000000,
        maxOutputTokens: 65500,
      },
      {
        ...MINIMAX_M3_PROFILE_CONFIG,
      },
    ],
    validator: {
      modelId: 'openai/gpt-5.5-pro',
      provider: 'openrouter',
      openrouterProvider: null,
      lmStudioFallbackId: null,
      contextWindow: 1050000,
      maxOutputTokens: 128000,
    },
    writer: {
      modelId: CLAUDE_OPUS_LATEST_MODEL,
      provider: 'openrouter',
      openrouterProvider: null,
      lmStudioFallbackId: null,
      contextWindow: 1000000,
      maxOutputTokens: 128000,
    },
    highParam: {
      modelId: CLAUDE_OPUS_LATEST_MODEL,
      provider: 'openrouter',
      openrouterProvider: null,
      lmStudioFallbackId: null,
      contextWindow: 1000000,
      maxOutputTokens: 128000,
    },
  },
};

// Derive the startup/fallback OpenRouter defaults directly from the default
// recommended profile so there is a single source of truth. Changing the
// RECOMMENDED_PROFILE_KEY profile above automatically updates what a fresh
// install (or any settings reset) runs with.
const DEFAULT_RECOMMENDED_PROFILE = RECOMMENDED_PROFILES[RECOMMENDED_PROFILE_KEY];

const submitterFromRecommended = (submitter, submitterId) => ({
  submitterId,
  provider: submitter.provider || 'openrouter',
  modelId: submitter.modelId || '',
  openrouterProvider: submitter.openrouterProvider || null,
  lmStudioFallbackId: submitter.lmStudioFallbackId || null,
  contextWindow: submitter.contextWindow,
  maxOutputTokens: submitter.maxOutputTokens,
});

const DEFAULT_OPENROUTER_SUBMITTER_CONFIGS = DEFAULT_RECOMMENDED_PROFILE.submitters.map(
  (submitter, index) => submitterFromRecommended(submitter, index + 1)
);

const DEFAULT_LOCAL_CONFIG = {
  validator_provider: DEFAULT_RECOMMENDED_PROFILE.validator.provider || 'openrouter',
  validator_model: DEFAULT_RECOMMENDED_PROFILE.validator.modelId || '',
  validator_openrouter_provider: DEFAULT_RECOMMENDED_PROFILE.validator.openrouterProvider || null,
  validator_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(DEFAULT_RECOMMENDED_PROFILE.validator.openrouterReasoningEffort),
  validator_lm_studio_fallback: DEFAULT_RECOMMENDED_PROFILE.validator.lmStudioFallbackId || null,
  validator_context_window: DEFAULT_RECOMMENDED_PROFILE.validator.contextWindow,
  validator_max_tokens: DEFAULT_RECOMMENDED_PROFILE.validator.maxOutputTokens,
  validator_supercharge_enabled: Boolean(DEFAULT_RECOMMENDED_PROFILE.validator.superchargeEnabled),
  validator_temperature: normalizeRoleTemperature(DEFAULT_RECOMMENDED_PROFILE.validator.temperature),
  assistant_provider: DEFAULT_RECOMMENDED_PROFILE.validator.provider || 'openrouter',
  assistant_model: DEFAULT_RECOMMENDED_PROFILE.validator.modelId || '',
  assistant_openrouter_provider: DEFAULT_RECOMMENDED_PROFILE.validator.openrouterProvider || null,
  assistant_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(DEFAULT_RECOMMENDED_PROFILE.validator.openrouterReasoningEffort),
  assistant_lm_studio_fallback: DEFAULT_RECOMMENDED_PROFILE.validator.lmStudioFallbackId || null,
  assistant_context_window: DEFAULT_RECOMMENDED_PROFILE.validator.contextWindow,
  assistant_max_tokens: DEFAULT_RECOMMENDED_PROFILE.validator.maxOutputTokens,
  assistant_supercharge_enabled: Boolean(DEFAULT_RECOMMENDED_PROFILE.validator.superchargeEnabled),
  assistant_temperature: normalizeRoleTemperature(DEFAULT_RECOMMENDED_PROFILE.validator.temperature),
  writer_provider: DEFAULT_RECOMMENDED_PROFILE.writer.provider || 'openrouter',
  writer_model: DEFAULT_RECOMMENDED_PROFILE.writer.modelId || '',
  writer_openrouter_provider: DEFAULT_RECOMMENDED_PROFILE.writer.openrouterProvider || null,
  writer_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(DEFAULT_RECOMMENDED_PROFILE.writer.openrouterReasoningEffort),
  writer_lm_studio_fallback: DEFAULT_RECOMMENDED_PROFILE.writer.lmStudioFallbackId || null,
  writer_context_window: DEFAULT_RECOMMENDED_PROFILE.writer.contextWindow,
  writer_max_tokens: DEFAULT_RECOMMENDED_PROFILE.writer.maxOutputTokens,
  writer_supercharge_enabled: Boolean(DEFAULT_RECOMMENDED_PROFILE.writer.superchargeEnabled),
  writer_temperature: normalizeRoleTemperature(DEFAULT_RECOMMENDED_PROFILE.writer.temperature),
  high_param_provider: DEFAULT_RECOMMENDED_PROFILE.highParam.provider || 'openrouter',
  high_param_model: DEFAULT_RECOMMENDED_PROFILE.highParam.modelId || '',
  high_param_openrouter_provider: DEFAULT_RECOMMENDED_PROFILE.highParam.openrouterProvider || null,
  high_param_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(DEFAULT_RECOMMENDED_PROFILE.highParam.openrouterReasoningEffort),
  high_param_lm_studio_fallback: DEFAULT_RECOMMENDED_PROFILE.highParam.lmStudioFallbackId || null,
  high_param_context_window: DEFAULT_RECOMMENDED_PROFILE.highParam.contextWindow,
  high_param_max_tokens: DEFAULT_RECOMMENDED_PROFILE.highParam.maxOutputTokens,
  high_param_supercharge_enabled: Boolean(DEFAULT_RECOMMENDED_PROFILE.highParam.superchargeEnabled),
  high_param_temperature: normalizeRoleTemperature(DEFAULT_RECOMMENDED_PROFILE.highParam.temperature),
  critique_submitter_provider: DEFAULT_RECOMMENDED_PROFILE.highParam.provider || 'openrouter',
  critique_submitter_model: DEFAULT_RECOMMENDED_PROFILE.highParam.modelId || '',
  critique_submitter_openrouter_provider: DEFAULT_RECOMMENDED_PROFILE.highParam.openrouterProvider || null,
  critique_submitter_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(DEFAULT_RECOMMENDED_PROFILE.highParam.openrouterReasoningEffort),
  critique_submitter_lm_studio_fallback: DEFAULT_RECOMMENDED_PROFILE.highParam.lmStudioFallbackId || null,
  critique_submitter_context_window: DEFAULT_RECOMMENDED_PROFILE.highParam.contextWindow,
  critique_submitter_max_tokens: DEFAULT_RECOMMENDED_PROFILE.highParam.maxOutputTokens,
  critique_submitter_supercharge_enabled: Boolean(DEFAULT_RECOMMENDED_PROFILE.highParam.superchargeEnabled),
  critique_submitter_temperature: normalizeRoleTemperature(DEFAULT_RECOMMENDED_PROFILE.highParam.temperature),
};

const DEFAULT_AUTONOMOUS_SETTINGS = {
  numSubmitters: DEFAULT_RECOMMENDED_PROFILE.numSubmitters || DEFAULT_OPENROUTER_SUBMITTER_CONFIGS.length,
  submitterConfigs: DEFAULT_OPENROUTER_SUBMITTER_CONFIGS,
  localConfig: DEFAULT_LOCAL_CONFIG,
  freeOnly: false,
  freeModelLooping: false,
  freeModelAutoSelector: false,
  // New installs start with Mathematical Proofs off; saved settings keep their choice.
  allowMathematicalProofs: false,
  allowResearchPapers: true,
  tier3Enabled: false,
  creativityEmphasisBoostEnabled: false,
  modelProviders: {},
  selectedProfile: RECOMMENDED_PROFILE_KEY,
};

const LEGACY_ALLOW_MATHEMATICAL_PROOFS = true;

const PUBLIC_ROLE_STORAGE_KEYS = [
  'provider',
  'modelId',
  'openrouterProvider',
  'openrouterReasoningEffort',
  'lmStudioFallbackId',
  'contextWindow',
  'maxOutputTokens',
  'superchargeEnabled',
  'temperature',
];

const PUBLIC_LOCAL_CONFIG_STORAGE_KEYS = [
  'validator_provider',
  'validator_model',
  'validator_openrouter_provider',
  'validator_openrouter_reasoning_effort',
  'validator_lm_studio_fallback',
  'validator_context_window',
  'validator_max_tokens',
  'validator_supercharge_enabled',
  'validator_temperature',
  'assistant_provider',
  'assistant_model',
  'assistant_openrouter_provider',
  'assistant_openrouter_reasoning_effort',
  'assistant_lm_studio_fallback',
  'assistant_context_window',
  'assistant_max_tokens',
  'assistant_supercharge_enabled',
  'assistant_temperature',
  'writer_provider',
  'writer_model',
  'writer_openrouter_provider',
  'writer_openrouter_reasoning_effort',
  'writer_lm_studio_fallback',
  'writer_context_window',
  'writer_max_tokens',
  'writer_supercharge_enabled',
  'writer_temperature',
  'high_param_provider',
  'high_param_model',
  'high_param_openrouter_provider',
  'high_param_openrouter_reasoning_effort',
  'high_param_lm_studio_fallback',
  'high_param_context_window',
  'high_param_max_tokens',
  'high_param_supercharge_enabled',
  'high_param_temperature',
  'critique_submitter_provider',
  'critique_submitter_model',
  'critique_submitter_openrouter_provider',
  'critique_submitter_openrouter_reasoning_effort',
  'critique_submitter_lm_studio_fallback',
  'critique_submitter_context_window',
  'critique_submitter_max_tokens',
  'critique_submitter_supercharge_enabled',
  'critique_submitter_temperature',
];

const SECRET_STORAGE_KEY_PATTERN = /(?:api[_-]?key|access[_-]?token|refresh[_-]?token|id[_-]?token|authorization|bearer|password|secret|credential|session|cookie)/i;
const REFETCHABLE_BULK_STORAGE_KEYS = [
  'autonomous_live_activity_events',
  'leanoj_live_activity_events',
  'compiler_events_log',
  'aggregator_live_activity_manual_events',
];

function isStorageQuotaError(error) {
  return error?.name === 'QuotaExceededError'
    || error?.name === 'NS_ERROR_DOM_QUOTA_REACHED'
    || error?.code === 22
    || error?.code === 1014;
}

function removeStorageKey(key) {
  try {
    localStorage.removeItem(key);
  } catch {
    // Ignore cleanup failures; the caller still reports the original write error.
  }
}

function removeRefetchableBulkStorage() {
  REFETCHABLE_BULK_STORAGE_KEYS.forEach(removeStorageKey);
}

function stripSecretLikeStorageFields(value) {
  if (Array.isArray(value)) {
    return value.map(stripSecretLikeStorageFields);
  }
  if (!value || typeof value !== 'object') {
    return value;
  }
  return Object.fromEntries(
    Object.entries(value)
      .filter(([key]) => !SECRET_STORAGE_KEY_PATTERN.test(key))
      .map(([key, nestedValue]) => [key, stripSecretLikeStorageFields(nestedValue)])
  );
}

function pickPublicFields(source = {}, keys = []) {
  return Object.fromEntries(
    keys
      .filter((key) => Object.prototype.hasOwnProperty.call(source, key))
      .map((key) => [key, source[key]])
  );
}

function publicSubmitterConfigForStorage(config = {}, index = 0) {
  return {
    ...pickPublicFields(config, PUBLIC_ROLE_STORAGE_KEYS),
    submitterId: config.submitterId || index + 1,
    openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(config.openrouterReasoningEffort, config.provider),
    superchargeEnabled: Boolean(config.superchargeEnabled),
    temperature: normalizeRoleTemperature(config.temperature),
  };
}

function publicRoleProfileForStorage(profile = {}) {
  return {
    ...pickPublicFields(profile, PUBLIC_ROLE_STORAGE_KEYS),
    openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(profile.openrouterReasoningEffort, profile.provider),
    superchargeEnabled: Boolean(profile.superchargeEnabled),
    temperature: normalizeRoleTemperature(profile.temperature),
  };
}

function publicLocalConfigForStorage(localConfig = {}) {
  return {
    ...pickPublicFields(localConfig, PUBLIC_LOCAL_CONFIG_STORAGE_KEYS),
    proof_competition: normalizeProofCompetition(localConfig.proof_competition),
    validator_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(localConfig.validator_openrouter_reasoning_effort, localConfig.validator_provider),
    assistant_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(localConfig.assistant_openrouter_reasoning_effort, localConfig.assistant_provider),
    writer_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(localConfig.writer_openrouter_reasoning_effort, localConfig.writer_provider),
    high_param_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(localConfig.high_param_openrouter_reasoning_effort, localConfig.high_param_provider),
    critique_submitter_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(localConfig.critique_submitter_openrouter_reasoning_effort, localConfig.critique_submitter_provider),
    validator_supercharge_enabled: Boolean(localConfig.validator_supercharge_enabled),
    validator_temperature: normalizeRoleTemperature(localConfig.validator_temperature),
    assistant_supercharge_enabled: Boolean(localConfig.assistant_supercharge_enabled),
    assistant_temperature: normalizeRoleTemperature(localConfig.assistant_temperature),
    writer_supercharge_enabled: Boolean(localConfig.writer_supercharge_enabled),
    writer_temperature: normalizeRoleTemperature(localConfig.writer_temperature),
    high_param_supercharge_enabled: Boolean(localConfig.high_param_supercharge_enabled),
    high_param_temperature: normalizeRoleTemperature(localConfig.high_param_temperature),
    critique_submitter_supercharge_enabled: Boolean(localConfig.critique_submitter_supercharge_enabled),
    critique_submitter_temperature: normalizeRoleTemperature(localConfig.critique_submitter_temperature),
  };
}

export function publicAutonomousSettingsForStorage(settings = {}) {
  const normalized = normalizeStoredSettings(settings);
  return {
    numSubmitters: normalized.numSubmitters,
    submitterConfigs: normalized.submitterConfigs.map(publicSubmitterConfigForStorage),
    localConfig: publicLocalConfigForStorage(normalized.localConfig),
    freeOnly: Boolean(normalized.freeOnly),
    freeModelLooping: Boolean(normalized.freeModelLooping),
    freeModelAutoSelector: Boolean(normalized.freeModelAutoSelector),
    allowMathematicalProofs: Boolean(normalized.allowMathematicalProofs),
    allowResearchPapers: Boolean(normalized.allowResearchPapers),
    tier3Enabled: Boolean(normalized.tier3Enabled),
    creativityEmphasisBoostEnabled: Boolean(normalized.creativityEmphasisBoostEnabled),
    selectedProfile: normalizeSelectedProfile(normalized.selectedProfile),
  };
}

export function publicAutonomousProfilesForStorage(profiles = {}) {
  return Object.fromEntries(
    Object.entries(profiles).map(([profileKey, profile = {}]) => {
      const writerProfile = normalizeProfileWriter(profile);
      const rigorProfile = normalizeProfileRigor(profile);
      const publicProfile = {
        name: typeof profile.name === 'string' ? profile.name : '',
        numSubmitters: profile.numSubmitters,
        submitters: Array.isArray(profile.submitters)
          ? profile.submitters.map(publicRoleProfileForStorage)
          : [],
        validator: publicRoleProfileForStorage(profile.validator),
        assistant: profile.assistant ? publicRoleProfileForStorage(profile.assistant) : undefined,
        writer: publicRoleProfileForStorage(writerProfile),
        highParam: publicRoleProfileForStorage(rigorProfile),
        proof_competition: normalizeProofCompetition(profile.proof_competition),
      };
      return [profileKey, stripSecretLikeStorageFields(publicProfile)];
    })
  );
}

function hasOwnSetting(settings = {}, key) {
  return Object.prototype.hasOwnProperty.call(settings, key);
}

function normalizeSelectedProfile(selectedProfile) {
  if (selectedProfile === undefined || selectedProfile === null || selectedProfile === '') {
    return '';
  }
  if (typeof selectedProfile !== 'string') {
    return DEFAULT_AUTONOMOUS_SETTINGS.selectedProfile;
  }
  if (selectedProfile.startsWith('recommended_') && !RECOMMENDED_PROFILE_KEYS.includes(selectedProfile)) {
    return '';
  }
  return selectedProfile;
}

function mirrorCritiqueFromRigor(localConfig = {}) {
  return {
    critique_submitter_provider: localConfig.high_param_provider,
    critique_submitter_model: localConfig.high_param_model,
    critique_submitter_openrouter_provider: localConfig.high_param_openrouter_provider,
    critique_submitter_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(localConfig.high_param_openrouter_reasoning_effort, localConfig.high_param_provider),
    critique_submitter_lm_studio_fallback: localConfig.high_param_lm_studio_fallback,
    critique_submitter_context_window: localConfig.high_param_context_window,
    critique_submitter_max_tokens: localConfig.high_param_max_tokens,
    critique_submitter_supercharge_enabled: Boolean(localConfig.high_param_supercharge_enabled),
    critique_submitter_temperature: normalizeRoleTemperature(localConfig.high_param_temperature),
  };
}

function normalizeStoredSettings(settings = {}) {
  // Missing persisted role fields stay invalid; recommended routes are fresh-install only.
  const emptyLocalConfig = Object.fromEntries(Object.keys(DEFAULT_LOCAL_CONFIG).map(key => [key,
    key.endsWith('_model') || key.endsWith('_provider') ? '' : undefined,
  ]));
  const submitterConfigs = Array.isArray(settings.submitterConfigs) && settings.submitterConfigs.length > 0
    ? settings.submitterConfigs.map((value, index) => {
      const cfg = value && typeof value === 'object' ? value : {};
      return ({
        ...cfg,
        submitterId: index + 1,
        openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(cfg.openrouterReasoningEffort, cfg.provider),
        temperature: normalizeRoleTemperature(cfg.temperature),
      });
    })
    : [];

  const storedLocalConfig = settings.localConfig || {};
  // Legacy settings predate the Assistant role; migrate only an entirely absent role.
  const inputLocalConfig = { ...storedLocalConfig };
  if (!Object.keys(storedLocalConfig).some(key => key.startsWith('assistant_'))) {
    Object.entries(storedLocalConfig).forEach(([key, value]) => {
      if (key.startsWith('validator_')) inputLocalConfig[key.replace('validator_', 'assistant_')] = value;
    });
  }
  const migratedWriterLocalConfig = {
    writer_provider: readWriterLocal(inputLocalConfig, 'provider'),
    writer_model: readWriterLocal(inputLocalConfig, 'model'),
    writer_openrouter_provider: readWriterLocal(inputLocalConfig, 'openrouter_provider'),
    writer_openrouter_reasoning_effort: readWriterLocal(inputLocalConfig, 'openrouter_reasoning_effort'),
    writer_lm_studio_fallback: readWriterLocal(inputLocalConfig, 'lm_studio_fallback'),
    writer_context_window: readWriterLocal(inputLocalConfig, 'context_window'),
    writer_max_tokens: readWriterLocal(inputLocalConfig, 'max_tokens'),
    writer_supercharge_enabled: readWriterLocal(inputLocalConfig, 'supercharge_enabled'),
    writer_temperature: readWriterLocal(inputLocalConfig, 'temperature'),
  };
  const baseLocalConfig = {
    ...emptyLocalConfig,
    ...inputLocalConfig,
    ...Object.fromEntries(
      Object.entries(migratedWriterLocalConfig).filter(([, value]) => value !== undefined)
    ),
    validator_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(inputLocalConfig.validator_openrouter_reasoning_effort, inputLocalConfig.validator_provider),
    assistant_provider: inputLocalConfig.assistant_provider ?? '',
    assistant_model: inputLocalConfig.assistant_model ?? '',
    assistant_openrouter_provider: inputLocalConfig.assistant_openrouter_provider ?? null,
    assistant_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(
      inputLocalConfig.assistant_openrouter_reasoning_effort, inputLocalConfig.assistant_provider
    ),
    assistant_lm_studio_fallback: inputLocalConfig.assistant_lm_studio_fallback ?? null,
    assistant_context_window: inputLocalConfig.assistant_context_window,
    assistant_max_tokens: inputLocalConfig.assistant_max_tokens,
    assistant_supercharge_enabled: Boolean(inputLocalConfig.assistant_supercharge_enabled),
    assistant_temperature: normalizeRoleTemperature(inputLocalConfig.assistant_temperature),
    writer_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(
      migratedWriterLocalConfig.writer_openrouter_reasoning_effort, migratedWriterLocalConfig.writer_provider
    ),
    high_param_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(inputLocalConfig.high_param_openrouter_reasoning_effort, inputLocalConfig.high_param_provider),
  };

  return {
    ...DEFAULT_AUTONOMOUS_SETTINGS,
    ...settings,
    numSubmitters: Number.isInteger(Number(settings.numSubmitters))
      ? Number(settings.numSubmitters)
      : submitterConfigs.length,
    submitterConfigs,
    localConfig: {
      ...baseLocalConfig,
      proof_competition: normalizeProofCompetition(inputLocalConfig.proof_competition),
      ...mirrorCritiqueFromRigor(baseLocalConfig),
    },
    freeOnly: settings.freeOnly ?? DEFAULT_AUTONOMOUS_SETTINGS.freeOnly,
    freeModelLooping: settings.freeModelLooping ?? DEFAULT_AUTONOMOUS_SETTINGS.freeModelLooping,
    freeModelAutoSelector: settings.freeModelAutoSelector ?? DEFAULT_AUTONOMOUS_SETTINGS.freeModelAutoSelector,
    allowMathematicalProofs: settings.allowMathematicalProofs ?? DEFAULT_AUTONOMOUS_SETTINGS.allowMathematicalProofs,
    allowResearchPapers: settings.allowResearchPapers ?? DEFAULT_AUTONOMOUS_SETTINGS.allowResearchPapers,
    tier3Enabled: settings.tier3Enabled ?? DEFAULT_AUTONOMOUS_SETTINGS.tier3Enabled,
    creativityEmphasisBoostEnabled: settings.creativityEmphasisBoostEnabled ?? DEFAULT_AUTONOMOUS_SETTINGS.creativityEmphasisBoostEnabled,
    // Provider endpoint metadata can be very large and is refetchable.
    // Never hydrate it from persisted settings into the active settings object.
    modelProviders: DEFAULT_AUTONOMOUS_SETTINGS.modelProviders,
    selectedProfile: normalizeSelectedProfile(settings.selectedProfile),
  };
}

export function getStoredAutonomousSettings() {
  try {
    const raw = localStorage.getItem(AUTONOMOUS_SETTINGS_STORAGE_KEY);
    if (!raw) {
      return normalizeStoredSettings(DEFAULT_AUTONOMOUS_SETTINGS);
    }

    const parsed = JSON.parse(raw);
    const saved = parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
    // Saved settings without the field predate the off default, when proofs were on.
    return normalizeStoredSettings(hasOwnSetting(saved, 'allowMathematicalProofs')
      ? saved
      : { ...saved, allowMathematicalProofs: LEGACY_ALLOW_MATHEMATICAL_PROOFS });
  } catch (error) {
    console.error('Failed to load autonomous research settings:', error);
    return normalizeStoredSettings();
  }
}

export function persistAutonomousSettings(settings) {
  const inputSettings = settings || {};
  const existingSettings = getStoredAutonomousSettings();
  const normalized = normalizeStoredSettings({
    ...inputSettings,
    allowMathematicalProofs: hasOwnSetting(inputSettings, 'allowMathematicalProofs')
      ? inputSettings.allowMathematicalProofs
      : existingSettings.allowMathematicalProofs,
    allowResearchPapers: hasOwnSetting(inputSettings, 'allowResearchPapers')
      ? inputSettings.allowResearchPapers
      : existingSettings.allowResearchPapers,
    creativityEmphasisBoostEnabled: hasOwnSetting(inputSettings, 'creativityEmphasisBoostEnabled')
      ? inputSettings.creativityEmphasisBoostEnabled
      : existingSettings.creativityEmphasisBoostEnabled,
  });
  const serialized = JSON.stringify(publicAutonomousSettingsForStorage(normalized));
  try {
    localStorage.setItem(AUTONOMOUS_SETTINGS_STORAGE_KEY, serialized);
  } catch (error) {
    if (!isStorageQuotaError(error)) {
      throw error;
    }

    // Older builds could persist large provider endpoint caches under this key,
    // and live activity caches are rebuildable from backend/session state.
    removeStorageKey(AUTONOMOUS_SETTINGS_STORAGE_KEY);
    removeRefetchableBulkStorage();
    try {
      localStorage.setItem(AUTONOMOUS_SETTINGS_STORAGE_KEY, serialized);
    } catch (retryError) {
      if (!isStorageQuotaError(retryError)) {
        throw retryError;
      }
      console.error('Failed to save autonomous research settings because browser storage is full:', retryError);
    }
  }
  return normalized;
}

export function persistAutonomousProfiles(profiles) {
  const publicProfiles = publicAutonomousProfilesForStorage(profiles);
  localStorage.setItem(AUTONOMOUS_PROFILES_STORAGE_KEY, JSON.stringify(publicProfiles));
  return publicProfiles;
}

export function mergeAutonomousConfig(current, update) {
  return { ...current, ...update };
}

export function validateAutonomousConfig(config, { assistantEnabled = true } = {}) {
  const providers = new Set(['openrouter', 'lm_studio', ...CLOUD_ACCESS_PROVIDERS.map((provider) => provider.id)]);
  const errors = [];
  const checkRole = (label, provider, model, context, output) => {
    if (!providers.has(provider) || typeof model !== 'string' || !model.trim()) {
      errors.push(`${label}: select a provider and model`);
    }
    if (![context, output].every(value => Number.isInteger(Number(value)) && Number(value) > 0)
        || Number(output) >= Number(context)) {
      errors.push(`${label}: set positive context/output limits with output smaller than context`);
    }
  };
  const submitters = Array.isArray(config.submitter_configs) ? config.submitter_configs : [];
  if (submitters.length < 1 || submitters.length > 10) {
    errors.push('Select 1–10 brainstorm submitters');
  }
  if (config.num_submitters != null && Number(config.num_submitters) !== submitters.length) {
    errors.push('Submitter count does not match configured roles');
  }
  if (submitters.some((role, index) => Number(role?.submitterId) !== index + 1)) {
    errors.push('Submitter IDs must be the ordered sequence 1 through the configured role count');
  }
  submitters.forEach((role, index) => checkRole(
    `Submitter ${index + 1}`, role?.provider, role?.modelId, role?.contextWindow, role?.maxOutputTokens,
  ));
  const roles = ['validator', 'writer', 'high_param', ...(assistantEnabled ? ['assistant'] : [])];
  roles.forEach(role => checkRole(role, config[`${role}_provider`], config[`${role}_model`],
    config[`${role}_context_window`], config[`${role}_max_tokens`]));
  if (errors.length) {
    throw new Error(`Invalid Autonomous settings. Correct your roles or explicitly load a profile in Settings. ${errors.join('; ')}. Built-in defaults were not substituted.`);
  }
}

export function settingsToAutonomousConfig(settings) {
  const normalized = normalizeStoredSettings(settings);
  const localConfig = normalized.localConfig || {};

  return {
    num_submitters: normalized.numSubmitters,
    submitter_configs: normalized.submitterConfigs.map(cfg => ({
      ...cfg,
      openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(cfg.openrouterReasoningEffort, cfg.provider),
      supercharge_enabled: Boolean(cfg.superchargeEnabled),
      temperature: normalizeRoleTemperature(cfg.temperature),
    })),
    proof_competition: normalizeProofCompetition(localConfig.proof_competition),
    creativity_emphasis_boost_enabled: Boolean(normalized.creativityEmphasisBoostEnabled),
    validator_provider: localConfig.validator_provider,
    validator_model: localConfig.validator_model,
    validator_openrouter_provider: localConfig.validator_openrouter_provider,
    validator_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(localConfig.validator_openrouter_reasoning_effort, localConfig.validator_provider),
    validator_lm_studio_fallback: localConfig.validator_lm_studio_fallback,
    validator_context_window: localConfig.validator_context_window,
    validator_max_tokens: localConfig.validator_max_tokens,
    validator_supercharge_enabled: Boolean(localConfig.validator_supercharge_enabled),
    validator_temperature: normalizeRoleTemperature(localConfig.validator_temperature),
    assistant_provider: localConfig.assistant_provider,
    assistant_model: localConfig.assistant_model,
    assistant_openrouter_provider: localConfig.assistant_openrouter_provider ?? null,
    assistant_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(localConfig.assistant_openrouter_reasoning_effort, localConfig.assistant_provider),
    assistant_lm_studio_fallback: localConfig.assistant_lm_studio_fallback ?? null,
    assistant_context_window: localConfig.assistant_context_window,
    assistant_max_tokens: localConfig.assistant_max_tokens,
    assistant_supercharge_enabled: Boolean(localConfig.assistant_supercharge_enabled),
    assistant_temperature: normalizeRoleTemperature(localConfig.assistant_temperature),
    writer_provider: localConfig.writer_provider,
    writer_model: localConfig.writer_model,
    writer_openrouter_provider: localConfig.writer_openrouter_provider,
    writer_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(localConfig.writer_openrouter_reasoning_effort, localConfig.writer_provider),
    writer_lm_studio_fallback: localConfig.writer_lm_studio_fallback,
    writer_context_window: localConfig.writer_context_window,
    writer_max_tokens: localConfig.writer_max_tokens,
    writer_supercharge_enabled: Boolean(localConfig.writer_supercharge_enabled),
    writer_temperature: normalizeRoleTemperature(localConfig.writer_temperature),
    high_param_provider: localConfig.high_param_provider,
    high_param_model: localConfig.high_param_model,
    high_param_openrouter_provider: localConfig.high_param_openrouter_provider,
    high_param_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(localConfig.high_param_openrouter_reasoning_effort, localConfig.high_param_provider),
    high_param_lm_studio_fallback: localConfig.high_param_lm_studio_fallback,
    high_param_context_window: localConfig.high_param_context_window,
    high_param_max_tokens: localConfig.high_param_max_tokens,
    high_param_supercharge_enabled: Boolean(localConfig.high_param_supercharge_enabled),
    high_param_temperature: normalizeRoleTemperature(localConfig.high_param_temperature),
    critique_submitter_provider: localConfig.high_param_provider,
    critique_submitter_model: localConfig.high_param_model,
    critique_submitter_openrouter_provider: localConfig.high_param_openrouter_provider,
    critique_submitter_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(localConfig.high_param_openrouter_reasoning_effort, localConfig.high_param_provider),
    critique_submitter_lm_studio_fallback: localConfig.high_param_lm_studio_fallback,
    critique_submitter_context_window: localConfig.high_param_context_window,
    critique_submitter_max_tokens: localConfig.high_param_max_tokens,
    critique_submitter_supercharge_enabled: Boolean(localConfig.high_param_supercharge_enabled),
    critique_submitter_temperature: normalizeRoleTemperature(localConfig.high_param_temperature),
    allow_mathematical_proofs: Boolean(normalized.allowMathematicalProofs),
    allow_research_papers: Boolean(normalized.allowResearchPapers),
    tier3_enabled: normalized.tier3Enabled ?? false,
  };
}

function buildLocalConfigFromLmStudio(modelId = '') {
  return {
    ...DEFAULT_LM_LOCAL_CONFIG,
    validator_model: modelId,
    assistant_model: modelId,
    writer_model: modelId,
    high_param_model: modelId,
  };
}

function choosePublicStartupModel(availableModels = [], publicModels = []) {
  const modelList = Array.isArray(availableModels) ? availableModels : [];
  for (const publicModel of publicModels) {
    if (modelList.some((model) => model?.id === publicModel.id)) {
      return publicModel;
    }
  }
  return publicModels[0];
}

function chooseCloudAccessStartupModel(providerId = OPENAI_CODEX_STARTUP_CHOICE, models = []) {
  // Use live OAuth model lists only as availability signals. Persisted defaults
  // are reconstructed from public constants so account-scoped response objects
  // never flow into localStorage.
  return providerId === XAI_GROK_STARTUP_CHOICE
    ? choosePublicStartupModel(models, PUBLIC_XAI_GROK_STARTUP_MODELS)
    : choosePublicStartupModel(models, PUBLIC_CODEX_STARTUP_MODELS);
}

function buildStartupRoleDefaults(providerId = OPENAI_CODEX_STARTUP_CHOICE, model = DEFAULT_CODEX_STARTUP_MODEL) {
  const autoSettings = providerId === OPENAI_CODEX_STARTUP_CHOICE
    ? computeCodexAutoSettings(model)
    : providerId === XAI_GROK_STARTUP_CHOICE
      ? computeXAIGrokAutoSettings(model)
      : computeCloudAccessAutoSettings(model, 'OpenRouter/OAuth');
  return {
    provider: providerId,
    modelId: model.id || (providerId === XAI_GROK_STARTUP_CHOICE ? DEFAULT_XAI_GROK_STARTUP_MODEL.id : DEFAULT_CODEX_STARTUP_MODEL.id),
    openrouterProvider: null,
    openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(model.reasoning_effort),
    lmStudioFallbackId: null,
    contextWindow: autoSettings.contextWindowKnown ? autoSettings.contextWindow : DEFAULT_CONTEXT_WINDOW,
    maxOutputTokens: autoSettings.outputCapKnown ? autoSettings.maxOutputTokens : DEFAULT_MAX_OUTPUT_TOKENS,
    superchargeEnabled: false,
    temperature: null,
  };
}

function buildStartupLocalConfig(roleDefaults = buildStartupRoleDefaults()) {
  return {
    validator_provider: roleDefaults.provider,
    validator_model: roleDefaults.modelId,
    validator_openrouter_provider: null,
    validator_openrouter_reasoning_effort: roleDefaults.openrouterReasoningEffort,
    validator_lm_studio_fallback: null,
    validator_context_window: roleDefaults.contextWindow,
    validator_max_tokens: roleDefaults.maxOutputTokens,
    validator_supercharge_enabled: false,
    validator_temperature: null,
    assistant_provider: roleDefaults.provider,
    assistant_model: roleDefaults.modelId,
    assistant_openrouter_provider: null,
    assistant_openrouter_reasoning_effort: roleDefaults.openrouterReasoningEffort,
    assistant_lm_studio_fallback: null,
    assistant_context_window: roleDefaults.contextWindow,
    assistant_max_tokens: roleDefaults.maxOutputTokens,
    assistant_supercharge_enabled: false,
    assistant_temperature: null,
    writer_provider: roleDefaults.provider,
    writer_model: roleDefaults.modelId,
    writer_openrouter_provider: null,
    writer_openrouter_reasoning_effort: roleDefaults.openrouterReasoningEffort,
    writer_lm_studio_fallback: null,
    writer_context_window: roleDefaults.contextWindow,
    writer_max_tokens: roleDefaults.maxOutputTokens,
    writer_supercharge_enabled: false,
    writer_temperature: null,
    high_param_provider: roleDefaults.provider,
    high_param_model: roleDefaults.modelId,
    high_param_openrouter_provider: null,
    high_param_openrouter_reasoning_effort: roleDefaults.openrouterReasoningEffort,
    high_param_lm_studio_fallback: null,
    high_param_context_window: roleDefaults.contextWindow,
    high_param_max_tokens: roleDefaults.maxOutputTokens,
    high_param_supercharge_enabled: false,
    high_param_temperature: null,
  };
}

export function shouldApplyStartupRoleDefaults(settings = getStoredAutonomousSettings()) {
  if (settings.selectedProfile !== RECOMMENDED_PROFILE_KEY) {
    return false;
  }
  const recommended = settingsToAutonomousConfig(DEFAULT_AUTONOMOUS_SETTINGS);
  const current = settingsToAutonomousConfig(settings);
  const roleKeys = [
    'validator_provider', 'validator_model',
    'writer_provider', 'writer_model',
    'high_param_provider', 'high_param_model',
  ];
  if (roleKeys.some((key) => current[key] !== recommended[key])) {
    return false;
  }
  const recommendedSubmitters = (recommended.submitter_configs || []).map((role) => `${role.provider}:${role.modelId}`);
  const currentSubmitters = (current.submitter_configs || []).map((role) => `${role.provider}:${role.modelId}`);
  return recommendedSubmitters.length === currentSubmitters.length
    && recommendedSubmitters.every((value, index) => value === currentSubmitters[index]);
}

export function applyLmStudioStartupDefaults(modelId = '') {
  const currentSettings = getStoredAutonomousSettings();
  if (!shouldApplyStartupRoleDefaults(currentSettings)) {
    return {
      settings: currentSettings,
      config: settingsToAutonomousConfig(currentSettings),
    };
  }
  const nextSettings = persistAutonomousSettings({
    ...currentSettings,
    numSubmitters: 3,
    submitterConfigs: createDefaultSubmitterConfigs(modelId),
    localConfig: {
      ...currentSettings.localConfig,
      ...buildLocalConfigFromLmStudio(modelId),
    },
    selectedProfile: '',
  });

  return {
    settings: nextSettings,
    config: settingsToAutonomousConfig(nextSettings),
  };
}

// First-launch defaults for a vLLM startup: every role uses one detected vLLM chat
// model with its detected context window. `model` is { id, context_length }.
export function applyVllmStartupDefaults(model = {}) {
  const currentSettings = getStoredAutonomousSettings();
  if (!model?.id || !shouldApplyStartupRoleDefaults(currentSettings)) {
    return {
      settings: currentSettings,
      config: settingsToAutonomousConfig(currentSettings),
    };
  }
  const autoSettings = computeCloudProviderAutoSettings(VLLM_STARTUP_CHOICE, model);
  const roleDefaults = {
    provider: VLLM_STARTUP_CHOICE,
    modelId: model.id,
    openrouterProvider: null,
    openrouterReasoningEffort: DEFAULT_OPENROUTER_REASONING_EFFORT,
    lmStudioFallbackId: null,
    contextWindow: autoSettings.contextWindowKnown ? autoSettings.contextWindow : DEFAULT_CONTEXT_WINDOW,
    maxOutputTokens: autoSettings.outputCapKnown ? autoSettings.maxOutputTokens : DEFAULT_MAX_OUTPUT_TOKENS,
    superchargeEnabled: false,
    temperature: null,
  };
  const nextSettings = persistAutonomousSettings({
    ...currentSettings,
    numSubmitters: 3,
    submitterConfigs: [1, 2, 3].map((submitterId) => ({ ...roleDefaults, submitterId })),
    localConfig: {
      ...currentSettings.localConfig,
      ...buildStartupLocalConfig(roleDefaults),
    },
    selectedProfile: '',
  });

  return {
    settings: nextSettings,
    config: settingsToAutonomousConfig(nextSettings),
  };
}

export function applyCodexStartupDefaults(models = []) {
  return applyCloudAccessStartupDefaults(OPENAI_CODEX_STARTUP_CHOICE, models);
}

export function applyCloudAccessStartupDefaults(providerId = OPENAI_CODEX_STARTUP_CHOICE, models = []) {
  const selectedModel = chooseCloudAccessStartupModel(providerId, models);
  const roleDefaults = buildStartupRoleDefaults(providerId, selectedModel);
  const submitterConfigs = [1, 2, 3].map((submitterId) => ({
    ...roleDefaults,
    submitterId,
  }));
  const currentSettings = getStoredAutonomousSettings();
  if (!shouldApplyStartupRoleDefaults(currentSettings)) {
    return {
      settings: currentSettings,
      config: settingsToAutonomousConfig(currentSettings),
      modelId: selectedModel.id || (providerId === XAI_GROK_STARTUP_CHOICE ? DEFAULT_XAI_GROK_STARTUP_MODEL.id : DEFAULT_CODEX_STARTUP_MODEL.id),
    };
  }
  const nextSettings = persistAutonomousSettings({
    ...currentSettings,
    numSubmitters: 3,
    submitterConfigs,
    localConfig: {
      ...currentSettings.localConfig,
      ...buildStartupLocalConfig(roleDefaults),
    },
    selectedProfile: '',
  });

  return {
    settings: nextSettings,
    config: settingsToAutonomousConfig(nextSettings),
    modelId: selectedModel.id || (providerId === XAI_GROK_STARTUP_CHOICE ? DEFAULT_XAI_GROK_STARTUP_MODEL.id : DEFAULT_CODEX_STARTUP_MODEL.id),
  };
}

export async function applyAutonomousProfileSelection(profileKey, userProfiles = {}) {
  const isRecommended = profileKey.startsWith('recommended_');
  const profile = isRecommended
    ? RECOMMENDED_PROFILES[profileKey]
    : userProfiles[profileKey];

  if (!profile) {
    throw new Error(`Profile not found: ${profileKey}`);
  }

  if (!Number.isInteger(profile.numSubmitters) || profile.numSubmitters < 1 || profile.numSubmitters > 10
      || !Array.isArray(profile.submitters) || profile.submitters.length !== profile.numSubmitters) {
    throw new Error('Invalid Autonomous profile: submitter count must match the configured roles (1–10).');
  }

  if (!isRecommended) {
    const roleConfig = {};
    for (const [prefix, role] of Object.entries({ validator: profile.validator, writer: normalizeProfileWriter(profile), high_param: normalizeProfileRigor(profile), assistant: profile.assistant === undefined ? profile.validator : profile.assistant })) {
      roleConfig[`${prefix}_provider`] = role?.provider;
      roleConfig[`${prefix}_model`] = role?.modelId;
      roleConfig[`${prefix}_context_window`] = role?.contextWindow;
      roleConfig[`${prefix}_max_tokens`] = role?.maxOutputTokens;
    }
    validateAutonomousConfig({
      ...roleConfig,
      num_submitters: profile.numSubmitters,
      submitter_configs: profile.submitters.map((role, index) => ({
        ...role,
        submitterId: index + 1,
      })),
    });
  }

  await loadModelCache();

  const convertToApiId = (displayNameOrId) => {
    if (!displayNameOrId) return '';
    return getModelApiId(displayNameOrId);
  };

  const submitterConfigs = profile.submitters.map((submitterProfile, index) => ({
    submitterId: index + 1,
    provider: submitterProfile.provider || 'openrouter',
    modelId: isRecommended
      ? convertToApiId(submitterProfile.modelId || '')
      : (submitterProfile.modelId || ''),
    openrouterProvider: submitterProfile.openrouterProvider || null,
    openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(submitterProfile.openrouterReasoningEffort, submitterProfile.provider),
    lmStudioFallbackId: isRecommended ? null : (submitterProfile.lmStudioFallbackId || null),
    contextWindow: submitterProfile.contextWindow,
    maxOutputTokens: submitterProfile.maxOutputTokens,
    superchargeEnabled: Boolean(submitterProfile.superchargeEnabled),
    temperature: normalizeRoleTemperature(submitterProfile.temperature),
  }));

  const getModelId = (roleProfile = {}) => (
    isRecommended
      ? convertToApiId(roleProfile.modelId || '')
      : (roleProfile.modelId || '')
  );

  const getOpenRouterProvider = (roleProfile = {}) => roleProfile.openrouterProvider || null;
  const getOpenRouterReasoningEffort = (roleProfile = {}) => normalizeOpenRouterReasoningEffort(roleProfile.openrouterReasoningEffort, roleProfile.provider);
  const writerProfile = normalizeProfileWriter(profile);
  const rigorProfile = normalizeProfileRigor(profile);

  const currentSettings = getStoredAutonomousSettings();
  const nextSettings = persistAutonomousSettings({
    ...currentSettings,
    numSubmitters: profile.numSubmitters,
    submitterConfigs,
    localConfig: {
      ...currentSettings.localConfig,
      proof_competition: normalizeProofCompetition(profile.proof_competition),
      validator_provider: isRecommended ? 'openrouter' : (profile.validator.provider || 'openrouter'),
      validator_model: getModelId(profile.validator),
      validator_openrouter_provider: getOpenRouterProvider(profile.validator),
      validator_openrouter_reasoning_effort: getOpenRouterReasoningEffort(profile.validator),
      validator_lm_studio_fallback: isRecommended ? null : (profile.validator.lmStudioFallbackId || null),
      validator_context_window: profile.validator.contextWindow,
      validator_max_tokens: profile.validator.maxOutputTokens,
      validator_supercharge_enabled: Boolean(profile.validator.superchargeEnabled),
      validator_temperature: normalizeRoleTemperature(profile.validator.temperature),
      assistant_provider: isRecommended ? 'openrouter' : (profile.assistant?.provider || profile.validator.provider || 'openrouter'),
      assistant_model: getModelId(profile.assistant || profile.validator),
      assistant_openrouter_provider: getOpenRouterProvider(profile.assistant || profile.validator),
      assistant_openrouter_reasoning_effort: getOpenRouterReasoningEffort(profile.assistant || profile.validator),
      assistant_lm_studio_fallback: isRecommended ? null : ((profile.assistant || profile.validator).lmStudioFallbackId || null),
      assistant_context_window: (profile.assistant || profile.validator).contextWindow,
      assistant_max_tokens: (profile.assistant || profile.validator).maxOutputTokens,
      assistant_supercharge_enabled: Boolean((profile.assistant || profile.validator).superchargeEnabled),
      assistant_temperature: normalizeRoleTemperature((profile.assistant || profile.validator).temperature),
      writer_provider: isRecommended ? 'openrouter' : (writerProfile.provider || 'openrouter'),
      writer_model: getModelId(writerProfile),
      writer_openrouter_provider: getOpenRouterProvider(writerProfile),
      writer_openrouter_reasoning_effort: getOpenRouterReasoningEffort(writerProfile),
      writer_lm_studio_fallback: isRecommended ? null : (writerProfile.lmStudioFallbackId || null),
      writer_context_window: writerProfile.contextWindow,
      writer_max_tokens: writerProfile.maxOutputTokens,
      writer_supercharge_enabled: Boolean(writerProfile.superchargeEnabled),
      writer_temperature: normalizeRoleTemperature(writerProfile.temperature),
      high_param_provider: isRecommended ? 'openrouter' : (rigorProfile.provider || 'openrouter'),
      high_param_model: getModelId(rigorProfile),
      high_param_openrouter_provider: getOpenRouterProvider(rigorProfile),
      high_param_openrouter_reasoning_effort: getOpenRouterReasoningEffort(rigorProfile),
      high_param_lm_studio_fallback: isRecommended ? null : (rigorProfile.lmStudioFallbackId || null),
      high_param_context_window: rigorProfile.contextWindow,
      high_param_max_tokens: rigorProfile.maxOutputTokens,
      high_param_supercharge_enabled: Boolean(rigorProfile.superchargeEnabled),
      high_param_temperature: normalizeRoleTemperature(rigorProfile.temperature),
      critique_submitter_provider: isRecommended ? 'openrouter' : (rigorProfile.provider || 'openrouter'),
      critique_submitter_model: getModelId(rigorProfile),
      critique_submitter_openrouter_provider: getOpenRouterProvider(rigorProfile),
      critique_submitter_openrouter_reasoning_effort: getOpenRouterReasoningEffort(rigorProfile),
      critique_submitter_lm_studio_fallback: isRecommended ? null : (rigorProfile.lmStudioFallbackId || null),
      critique_submitter_context_window: rigorProfile.contextWindow,
      critique_submitter_max_tokens: rigorProfile.maxOutputTokens,
      critique_submitter_supercharge_enabled: Boolean(rigorProfile.superchargeEnabled),
      critique_submitter_temperature: normalizeRoleTemperature(rigorProfile.temperature),
    },
    selectedProfile: profileKey,
  });

  return {
    profile,
    settings: nextSettings,
    config: settingsToAutonomousConfig(nextSettings),
  };
}
