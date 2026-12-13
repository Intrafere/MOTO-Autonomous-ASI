import {
  defaultTemperatureDescription,
  duplicateTemperatureVariants,
  spreadTemperature,
  normalizeRoleTemperature,
  roleTemperatureSupport,
} from './roleTemperature';
import { CLOUD_ACCESS_PROVIDERS } from './oauthProviders';

test('blank values mean Default and numbers are clamped and rounded', () => {
  [null, undefined, '', '  ', 'abc', Number.NaN, true].forEach((value) => {
    expect(normalizeRoleTemperature(value)).toBeNull();
  });
  expect(normalizeRoleTemperature(0)).toBe(0);
  expect(normalizeRoleTemperature('0.7')).toBe(0.7);
  expect(normalizeRoleTemperature(0.333)).toBe(0.33);
  expect(normalizeRoleTemperature(-1)).toBe(0);
  expect(normalizeRoleTemperature(5)).toBe(2);
});

test('every cloud provider declares whether it takes a temperature', () => {
  CLOUD_ACCESS_PROVIDERS.forEach((provider) => {
    expect(typeof provider.temperature?.supported).toBe('boolean');
    if (!provider.temperature.supported) {
      expect(provider.temperature.reason).toBeTruthy();
    }
  });
});

test.each([
  ['openai_codex_oauth', 'gpt-codex', 'The Codex backend rejects a temperature setting'],
  ['kimi_code', 'k3', 'Kimi fixes the temperature'],
  ['claude_api', 'claude-opus', 'MOTO runs Claude with thinking on'],
  ['amazon_bedrock', 'anthropic.claude-opus-4-7', 'MOTO runs Claude with thinking on'],
])('%s routes never take a temperature', (provider, modelId, reason) => {
  const support = roleTemperatureSupport(provider, modelId);
  expect(support.supported).toBe(false);
  expect(support.reason).toContain(reason);
});

test.each([
  ['lm_studio', 'local'],
  ['vllm', 'Qwen/Qwen3'],
  ['xai_grok_oauth', 'grok-4.3'],
  ['sakana_fugu', 'fugu'],
  ['amazon_bedrock', 'meta.llama4'],
  ['openrouter', 'any/model'],
])('%s routes take the stored temperature', (provider, modelId) => {
  expect(roleTemperatureSupport(provider, modelId).supported).toBe(true);
});

test('OpenRouter metadata decides support and reports the published default', () => {
  const noTemperature = { id: 'openai/gpt-6', name: 'GPT-6', supported_parameters: ['max_tokens', 'reasoning'] };
  expect(roleTemperatureSupport('openrouter', noTemperature.id, noTemperature)).toEqual({
    supported: false,
    reason: 'GPT-6 on OpenRouter does not accept a temperature setting.',
    publishedDefault: null,
  });
  const published = {
    id: 'qwen/qwen3',
    supported_parameters: ['temperature', 'top_p'],
    default_parameters: { temperature: 0.6, top_p: null },
  };
  expect(roleTemperatureSupport('openrouter', published.id, published)).toEqual({
    supported: true,
    reason: '',
    publishedDefault: 0.6,
  });
  expect(roleTemperatureSupport('openrouter', 'unknown/model', { id: 'unknown/model' }).supported).toBe(true);
});

test('the Default choice names the published default, or none and the 1.0 standard', () => {
  expect(defaultTemperatureDescription(0.6)).toBe('model default 0.6');
  expect(defaultTemperatureDescription(1)).toBe('model default 1.0');
  expect(defaultTemperatureDescription(0)).toBe('model default 0.0');
  expect(defaultTemperatureDescription(null)).toBe('none published, standard 1.0');
  expect(defaultTemperatureDescription(undefined)).toBe('none published, standard 1.0');
});

test('spread copies alternate around the anchor and stay within 0 to 2', () => {
  expect([0, 1, 2, 3, 4].map((variant) => spreadTemperature(1, variant))).toEqual([1, 1.1, 0.9, 1.2, 0.8]);
  expect([1, 2, 3].map((variant) => spreadTemperature(0, variant))).toEqual([0.1, 0.2, 0.3]);
  expect([1, 2].map((variant) => spreadTemperature(2, variant))).toEqual([1.9, 1.8]);
});

test('only later copies of the same model and settings get a copy number', () => {
  const goedel = { provider: 'vllm', modelId: 'goedel-prover-v3', temperature: null };
  expect(duplicateTemperatureVariants([
    goedel,
    { ...goedel },
    { provider: 'openrouter', modelId: 'qwen/qwen3', openrouterProvider: '' },
    { ...goedel, temperature: 0.7 },
    { ...goedel },
    { provider: 'lm_studio', modelId: 'local' },
    { provider: 'lm_studio', modelId: 'local:2' },
  ])).toEqual([0, 1, 0, 0, 2, 0, 1]);
});
