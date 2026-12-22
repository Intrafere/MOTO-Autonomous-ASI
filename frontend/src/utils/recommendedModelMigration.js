// One-time move of saved settings and profiles off OpenRouter model IDs that the
// recommended profiles no longer use. Each retired ID maps to the model the
// recommended profiles now name (an OpenRouter "~...-latest" alias where one
// exists). The migration runs once per browser profile; a model a user picks
// afterwards is never changed.

export const RECOMMENDED_MODELS_MIGRATION_KEY = 'recommended_models_migration_version';
export const RECOMMENDED_MODELS_MIGRATION_VERSION = 1;

// Storage keys of the settings and profiles this migration rewrites. They match
// the constants in autonomousProfiles.js and leanojProfiles.js (a test checks it).
export const MIGRATED_STORAGE_KEYS = Object.freeze({
  autonomousSettings: 'autonomous_research_settings',
  autonomousProfiles: 'autonomous_research_profiles',
  leanojSettings: 'leanoj_solver_settings',
  leanojProfiles: 'leanoj_solver_profiles',
});

// contextWindow: the replacement's real context window, when it is smaller.
export const RETIRED_OPENROUTER_MODELS = Object.freeze({
  'google/gemini-3.1-pro-preview': Object.freeze({ modelId: '~google/gemini-pro-latest' }),
  'deepseek/deepseek-v4-pro': Object.freeze({ modelId: '~deepseek/deepseek-pro-latest' }),
  'openai/gpt-5.5': Object.freeze({ modelId: '~openai/gpt-sol-latest' }),
  'openai/gpt-5.5-pro': Object.freeze({ modelId: 'openai/gpt-6.2-sol-pro' }),
  'minimax/minimax-m3': Object.freeze({ modelId: 'minimax/minimax-m4', contextWindow: 1000000 }),
  'x-ai/grok-4.20-multi-agent': Object.freeze({ modelId: '~x-ai/grok-latest', contextWindow: 500000 }),
});

// Role field names in the camelCase role shape and the snake_case shapes.
const CAMEL_ROLE_FIELDS = {
  provider: 'provider', model: 'modelId', host: 'openrouterProvider',
  context: 'contextWindow', output: 'maxOutputTokens',
};
const SNAKE_ROLE_FIELDS = {
  provider: 'provider', model: 'model_id', host: 'openrouter_provider',
  context: 'context_window', output: 'max_tokens',
};
const flatRoleFields = (prefix) => ({
  provider: `${prefix}_provider`, model: `${prefix}_model`, host: `${prefix}_openrouter_provider`,
  context: `${prefix}_context_window`, output: `${prefix}_max_tokens`,
});
const AUTONOMOUS_FLAT_ROLE_PREFIXES = [
  'validator', 'assistant', 'writer', 'high_param', 'critique_submitter', ['high', 'context'].join('_'),
];
const AUTONOMOUS_PROFILE_ROLE_KEYS = ['validator', 'assistant', 'writer', 'highParam', 'critique', ['high', 'Context'].join('')];

const isObject = (value) => Boolean(value) && typeof value === 'object' && !Array.isArray(value);

export function retiredModelReplacement(provider, modelId) {
  // These IDs exist only on OpenRouter; a profile role without a provider is OpenRouter.
  if (provider !== undefined && provider !== null && provider !== '' && provider !== 'openrouter') return null;
  if (typeof modelId !== 'string') return null;
  return Object.prototype.hasOwnProperty.call(RETIRED_OPENROUTER_MODELS, modelId.trim())
    ? RETIRED_OPENROUTER_MODELS[modelId.trim()]
    : null;
}

function migrateRole(role, fields) {
  if (!isObject(role)) return false;
  const replacement = retiredModelReplacement(role[fields.provider], role[fields.model]);
  if (!replacement) return false;
  role[fields.model] = replacement.modelId;
  // A host pinned for the old model may not serve the new one.
  if (role[fields.host]) role[fields.host] = null;
  const cap = replacement.contextWindow;
  if (cap && Number(role[fields.context]) > cap) {
    role[fields.context] = cap;
    if (Number(role[fields.output]) >= cap) role[fields.output] = Math.floor(cap / 5);
  }
  return true;
}

function migrateRoleList(list, fields) {
  return Array.isArray(list)
    ? list.map((role) => migrateRole(role, fields)).some(Boolean)
    : false;
}

function migrateProofCompetition(value) {
  return isObject(value) ? migrateRoleList(value.secondaries, SNAKE_ROLE_FIELDS) : false;
}

function migrateAutonomousSettings(settings) {
  const changes = [migrateRoleList(settings.submitterConfigs, CAMEL_ROLE_FIELDS)];
  if (isObject(settings.localConfig)) {
    AUTONOMOUS_FLAT_ROLE_PREFIXES.forEach((prefix) => {
      changes.push(migrateRole(settings.localConfig, flatRoleFields(prefix)));
    });
    changes.push(migrateProofCompetition(settings.localConfig.proof_competition));
  }
  return changes.some(Boolean);
}

function migrateAutonomousProfile(profile) {
  const changes = [
    migrateRoleList(profile.submitters, CAMEL_ROLE_FIELDS),
    migrateProofCompetition(profile.proof_competition),
  ];
  AUTONOMOUS_PROFILE_ROLE_KEYS.forEach((key) => changes.push(migrateRole(profile[key], CAMEL_ROLE_FIELDS)));
  return changes.some(Boolean);
}

// LeanOJ settings and saved LeanOJ profiles share one shape.
function migrateLeanOJSettings(settings) {
  const changes = [
    migrateRoleList(settings.submitterConfigs, CAMEL_ROLE_FIELDS),
    migrateRoleList(settings.submitters, CAMEL_ROLE_FIELDS),
  ];
  if (isObject(settings.roles)) {
    Object.values(settings.roles).forEach((role) => changes.push(migrateRole(role, CAMEL_ROLE_FIELDS)));
  }
  return changes.some(Boolean);
}

const migrateEachProfile = (migrateProfile) => (profiles) => (
  Object.values(profiles).map((profile) => (isObject(profile) ? migrateProfile(profile) : false)).some(Boolean)
);

// Returns false when a changed value could not be written back.
function migrateStoredJson(storage, key, migrate) {
  let parsed;
  try {
    const raw = storage.getItem(key);
    if (!raw) return true;
    parsed = JSON.parse(raw);
  } catch {
    return true; // Unreadable values are left for their own loaders to handle.
  }
  if (!isObject(parsed) || !migrate(parsed)) return true;
  try {
    storage.setItem(key, JSON.stringify(parsed));
    return true;
  } catch (error) {
    console.error(`Failed to save migrated model settings for ${key}:`, error);
    return false;
  }
}

export function migrateStoredRecommendedModels(storage = globalThis.localStorage) {
  if (!storage) return;
  try {
    if (Number(storage.getItem(RECOMMENDED_MODELS_MIGRATION_KEY)) >= RECOMMENDED_MODELS_MIGRATION_VERSION) return;
  } catch {
    return;
  }
  const written = [
    migrateStoredJson(storage, MIGRATED_STORAGE_KEYS.autonomousSettings, migrateAutonomousSettings),
    migrateStoredJson(storage, MIGRATED_STORAGE_KEYS.autonomousProfiles, migrateEachProfile(migrateAutonomousProfile)),
    migrateStoredJson(storage, MIGRATED_STORAGE_KEYS.leanojSettings, migrateLeanOJSettings),
    migrateStoredJson(storage, MIGRATED_STORAGE_KEYS.leanojProfiles, migrateEachProfile(migrateLeanOJSettings)),
  ];
  // A failed write leaves the marker unset so the next load tries again.
  if (written.every(Boolean)) {
    try {
      storage.setItem(RECOMMENDED_MODELS_MIGRATION_KEY, String(RECOMMENDED_MODELS_MIGRATION_VERSION));
    } catch {
      // Storage full: the migration is idempotent and runs again next load.
    }
  }
}
