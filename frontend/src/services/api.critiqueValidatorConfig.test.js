import { afterEach, describe, expect, test, vi } from 'vitest';
import { autonomousAPI, compilerAPI } from './api';

const validatorConfig = {
  validator_model: 'validator-model',
  validator_context_window: 131072,
  validator_max_tokens: 25000,
  validator_provider: 'openrouter',
  validator_openrouter_provider: null,
  validator_openrouter_reasoning_effort: 'high',
  validator_supercharge_enabled: true,
  validator_supercharge_acceptance_depth: 5,
  validator_temperature: 0.3,
  validator_max_call_seconds: 900,
};

const critiqueCalls = [
  ['compiler paper', () => compilerAPI.generateCritique(null, validatorConfig)],
  ['autonomous paper', () => autonomousAPI.generatePaperCritique('paper-1', null, validatorConfig)],
  ['history paper', () => autonomousAPI.generateHistoryPaperCritique('session-1', 'paper-1', null, validatorConfig)],
  ['final answer', () => autonomousAPI.generateFinalAnswerCritique('answer-1', null, validatorConfig)],
];

function stubFetch() {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(
    JSON.stringify({ success: true }),
    { status: 200, headers: { 'Content-Type': 'application/json' } },
  )));
}

function sentBody() {
  return JSON.parse(fetch.mock.calls[0][1].body);
}

describe('critique requests carry the validator settings', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  test.each(critiqueCalls)('%s critique sends the validator temperature and Supercharge', async (_name, call) => {
    stubFetch();
    await call();
    expect(sentBody()).toMatchObject({
      validator_model: 'validator-model',
      validator_temperature: 0.3,
      validator_max_call_seconds: 900,
      validator_supercharge_enabled: true,
      validator_supercharge_acceptance_depth: 5,
    });
  });

  test.each(critiqueCalls)('%s critique sends Default as null when no temperature is set', async (_name, call) => {
    stubFetch();
    delete validatorConfig.validator_temperature;
    delete validatorConfig.validator_max_call_seconds;
    delete validatorConfig.validator_supercharge_enabled;
    delete validatorConfig.validator_supercharge_acceptance_depth;
    try {
      await call();
    } finally {
      validatorConfig.validator_temperature = 0.3;
      validatorConfig.validator_max_call_seconds = 900;
      validatorConfig.validator_supercharge_enabled = true;
      validatorConfig.validator_supercharge_acceptance_depth = 5;
    }
    const body = sentBody();
    expect(body.validator_temperature).toBeNull();
    expect(body.validator_max_call_seconds).toBeNull();
    expect(body.validator_supercharge_enabled).toBe(false);
    expect(body.validator_supercharge_acceptance_depth).toBe(3);
  });
});
