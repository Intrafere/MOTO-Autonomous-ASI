import {
  AUTONOMOUS_PROFILES_STORAGE_KEY,
  AUTONOMOUS_SETTINGS_STORAGE_KEY,
  RECOMMENDED_PROFILE_KEYS,
  RECOMMENDED_PROFILES,
  getStoredAutonomousSettings,
} from './autonomousProfiles';
import {
  LEANOJ_PROFILES_STORAGE_KEY,
  LEANOJ_RECOMMENDED_PROFILES,
  LEANOJ_SETTINGS_STORAGE_KEY,
  getStoredLeanOJSettings,
} from './leanojProfiles';
import {
  MIGRATED_STORAGE_KEYS,
  RECOMMENDED_MODELS_MIGRATION_KEY,
  RETIRED_OPENROUTER_MODELS,
  migrateStoredRecommendedModels,
} from './recommendedModelMigration';

const read = (key) => JSON.parse(localStorage.getItem(key));

beforeEach(() => {
  localStorage.clear();
});

afterEach(() => {
  vi.restoreAllMocks();
});

test('migration storage keys match the profile modules', () => {
  expect(MIGRATED_STORAGE_KEYS).toEqual({
    autonomousSettings: AUTONOMOUS_SETTINGS_STORAGE_KEY,
    autonomousProfiles: AUTONOMOUS_PROFILES_STORAGE_KEY,
    leanojSettings: LEANOJ_SETTINGS_STORAGE_KEY,
    leanojProfiles: LEANOJ_PROFILES_STORAGE_KEY,
  });
});

test('recommended profiles name no retired model', () => {
  const autonomousRoles = RECOMMENDED_PROFILE_KEYS.flatMap((key) => {
    const profile = RECOMMENDED_PROFILES[key];
    return [...profile.submitters, profile.validator, profile.writer, profile.highParam];
  });
  const leanojRoles = Object.values(LEANOJ_RECOMMENDED_PROFILES).flatMap((profile) => [
    ...profile.submitters, ...Object.values(profile.roles),
  ]);
  [...autonomousRoles, ...leanojRoles].forEach((role) => {
    expect(RETIRED_OPENROUTER_MODELS[role.modelId]).toBeUndefined();
    expect(role.maxOutputTokens).toBeLessThan(role.contextWindow);
  });
});

test('saved Autonomous settings and profiles move off retired models once', () => {
  localStorage.setItem(AUTONOMOUS_SETTINGS_STORAGE_KEY, JSON.stringify({
    allowMathematicalProofs: false,
    numSubmitters: 3,
    submitterConfigs: [
      { submitterId: 1, provider: 'openrouter', modelId: 'google/gemini-3.1-pro-preview', openrouterProvider: 'Google', contextWindow: 1048576, maxOutputTokens: 65500 },
      { submitterId: 2, provider: 'openrouter', modelId: 'minimax/minimax-m3', contextWindow: 1048576, maxOutputTokens: 131072 },
      { submitterId: 3, provider: 'lm_studio', modelId: 'openai/gpt-5.5', contextWindow: 32768, maxOutputTokens: 4096 },
    ],
    localConfig: {
      validator_provider: 'openrouter', validator_model: 'x-ai/grok-4.20-multi-agent', validator_context_window: 2000000, validator_max_tokens: 65500,
      writer_provider: 'openrouter', writer_model: 'openai/gpt-5.5', writer_context_window: 1050000, writer_max_tokens: 128000,
      high_param_provider: 'openrouter', high_param_model: 'my/custom-model', high_param_context_window: 8192, high_param_max_tokens: 1024,
      proof_competition: { enabled: true, secondaries: [{ provider: 'openrouter', model_id: 'openai/gpt-5.5-pro', context_window: 1050000, max_tokens: 128000 }] },
    },
  }));
  localStorage.setItem(AUTONOMOUS_PROFILES_STORAGE_KEY, JSON.stringify({
    user_mine: {
      name: 'Mine',
      submitters: [{ modelId: 'deepseek/deepseek-v4-pro', contextWindow: 1048576, maxOutputTokens: 65500 }],
      validator: { provider: 'openrouter', modelId: 'minimax/minimax-m3', contextWindow: 1048576, maxOutputTokens: 131072 },
      writer: { provider: 'openrouter', modelId: 'my/writer', contextWindow: 4096, maxOutputTokens: 512 },
      highParam: { provider: 'openrouter', modelId: 'openai/gpt-5.5-pro', contextWindow: 1050000, maxOutputTokens: 128000 },
    },
  }));

  const settings = getStoredAutonomousSettings();

  expect(settings.submitterConfigs[0]).toMatchObject({ modelId: '~google/gemini-pro-latest', openrouterProvider: null, contextWindow: 1048576 });
  expect(settings.submitterConfigs[1]).toMatchObject({ modelId: 'minimax/minimax-m4', contextWindow: 1000000, maxOutputTokens: 131072 });
  // Only OpenRouter roles name these models.
  expect(settings.submitterConfigs[2].modelId).toBe('openai/gpt-5.5');
  expect(settings.localConfig).toMatchObject({
    validator_model: '~x-ai/grok-latest', validator_context_window: 500000,
    writer_model: '~openai/gpt-sol-latest', writer_context_window: 1050000,
    high_param_model: 'my/custom-model',
  });
  expect(settings.localConfig.proof_competition.secondaries[0].model_id).toBe('openai/gpt-6.2-sol-pro');

  const profile = read(AUTONOMOUS_PROFILES_STORAGE_KEY).user_mine;
  expect(profile.submitters[0].modelId).toBe('~deepseek/deepseek-pro-latest');
  expect(profile.validator).toMatchObject({ modelId: 'minimax/minimax-m4', contextWindow: 1000000 });
  expect(profile.writer.modelId).toBe('my/writer');
  expect(profile.highParam.modelId).toBe('openai/gpt-6.2-sol-pro');
  expect(localStorage.getItem(RECOMMENDED_MODELS_MIGRATION_KEY)).toBe('1');

  // A retired model chosen after the migration stays chosen.
  const saved = read(AUTONOMOUS_SETTINGS_STORAGE_KEY);
  saved.submitterConfigs[0].modelId = 'google/gemini-3.1-pro-preview';
  localStorage.setItem(AUTONOMOUS_SETTINGS_STORAGE_KEY, JSON.stringify(saved));
  expect(getStoredAutonomousSettings().submitterConfigs[0].modelId).toBe('google/gemini-3.1-pro-preview');
});

test('saved LeanOJ settings and profiles move off retired models', () => {
  localStorage.setItem(LEANOJ_SETTINGS_STORAGE_KEY, JSON.stringify({
    submitterConfigs: [{ submitterId: 1, provider: 'openrouter', modelId: 'minimax/minimax-m3', contextWindow: 1048576, maxOutputTokens: 131072 }],
    roles: { final_solver: { provider: 'openrouter', modelId: 'google/gemini-3.1-pro-preview', contextWindow: 1048576, maxOutputTokens: 65500 } },
  }));
  localStorage.setItem(LEANOJ_PROFILES_STORAGE_KEY, JSON.stringify({
    user_lab: {
      name: 'Lab',
      submitters: [{ provider: 'openrouter', modelId: 'openai/gpt-5.5', contextWindow: 400000, maxOutputTokens: 65536 }],
      roles: { topic_generator: { provider: 'openrouter', modelId: 'deepseek/deepseek-v4-pro', contextWindow: 1048576, maxOutputTokens: 65500 } },
    },
  }));

  const settings = getStoredLeanOJSettings();

  expect(settings.submitterConfigs[0]).toMatchObject({ modelId: 'minimax/minimax-m4', contextWindow: 1000000 });
  expect(settings.roles.final_solver.modelId).toBe('~google/gemini-pro-latest');
  const profile = read(LEANOJ_PROFILES_STORAGE_KEY).user_lab;
  expect(profile.submitters[0].modelId).toBe('~openai/gpt-sol-latest');
  expect(profile.roles.topic_generator.modelId).toBe('~deepseek/deepseek-pro-latest');
});

test('a fresh install gets the marker and stored values stay untouched', () => {
  migrateStoredRecommendedModels();
  expect(localStorage.getItem(RECOMMENDED_MODELS_MIGRATION_KEY)).toBe('1');
  expect(localStorage.getItem(AUTONOMOUS_SETTINGS_STORAGE_KEY)).toBeNull();
  expect(getStoredAutonomousSettings().submitterConfigs[0].modelId).toBe('~google/gemini-pro-latest');
});

test('a failed write leaves the marker unset so the migration runs again', () => {
  localStorage.setItem(AUTONOMOUS_SETTINGS_STORAGE_KEY, JSON.stringify({
    submitterConfigs: [{ provider: 'openrouter', modelId: 'openai/gpt-5.5', contextWindow: 1050000, maxOutputTokens: 128000 }],
  }));
  const originalSetItem = Storage.prototype.setItem;
  const spy = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(function failingSetItem(key, value) {
    if (key === AUTONOMOUS_SETTINGS_STORAGE_KEY) throw new DOMException('full', 'QuotaExceededError');
    return originalSetItem.call(this, key, value);
  });
  vi.spyOn(console, 'error').mockImplementation(() => {});
  migrateStoredRecommendedModels();
  expect(localStorage.getItem(RECOMMENDED_MODELS_MIGRATION_KEY)).toBeNull();
  spy.mockRestore();
  migrateStoredRecommendedModels();
  expect(read(AUTONOMOUS_SETTINGS_STORAGE_KEY).submitterConfigs[0].modelId).toBe('~openai/gpt-sol-latest');
  expect(localStorage.getItem(RECOMMENDED_MODELS_MIGRATION_KEY)).toBe('1');
});
