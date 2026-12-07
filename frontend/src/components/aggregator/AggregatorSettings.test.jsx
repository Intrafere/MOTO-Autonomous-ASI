import React, { useState } from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import AggregatorSettings from './AggregatorSettings';
import { buildAggregatorConfigFromStorage } from '../../App';
import { api, cloudAccessAPI, openRouterAPI } from '../../services/api';
import { expandRoleAdvancedSettings } from '../../test/roleAdvanced';

vi.mock('../../services/api', () => ({
  api: {
    getModels: vi.fn(),
  },
  cloudAccessAPI: {
    getProviderStatus: vi.fn(),
    getProviderModels: vi.fn(),
  },
  openRouterAPI: {
    getApiKeyStatus: vi.fn(),
    getFreeModelSettings: vi.fn(),
    getModels: vi.fn(),
    getProviders: vi.fn(),
    setFreeModelSettings: vi.fn(),
  },
}));

const cloudProviderMocks = {};
function mockCloudProvider(providerId, { configured, modelsResponse } = {}) {
  const current = cloudProviderMocks[providerId] || { configured: false, models: [] };
  cloudProviderMocks[providerId] = {
    configured: configured ?? current.configured,
    models: modelsResponse ? (modelsResponse.models || []) : current.models,
  };
  cloudAccessAPI.getProviderStatus.mockImplementation(async (id) => ({
    status: { configured: Boolean(cloudProviderMocks[id]?.configured) },
  }));
  cloudAccessAPI.getProviderModels.mockImplementation(async (id) => ({ models: cloudProviderMocks[id]?.models || [] }));
}

const baseConfig = {
  userPrompt: 'Aggregate.',
  validatorProvider: 'openrouter',
  validatorModel: 'openrouter/validator',
  validatorOpenrouterProvider: 'ValidatorHost',
  validatorOpenrouterReasoningEffort: 'xhigh',
  validatorLmStudioFallback: 'validator-fallback',
  validatorContextSize: 7777,
  validatorMaxOutput: 777,
  submitterConfigs: [
    {
      submitterId: 1,
      provider: 'openrouter',
      modelId: 'openrouter/submitter',
      contextWindow: 4096,
      maxOutputTokens: 512,
    },
  ],
};

function renderSettings({
  initialConfig = baseConfig,
  lmStudioEnabled = true,
  memoryEnabled = true,
  isRunning = false,
  capabilities: capabilityOverrides = {},
  developerModeEnabled = false,
} = {}) {
  let observedConfig = initialConfig;

  function Harness() {
    const [config, setConfigState] = useState(initialConfig);
    observedConfig = config;
    const setConfig = (updater) => {
      setConfigState((previous) => {
        const next = typeof updater === 'function' ? updater(previous) : updater;
        observedConfig = next;
        return next;
      });
    };

    return (
      <AggregatorSettings
        isRunning={isRunning}
        config={config}
        setConfig={setConfig}
        capabilities={{
          lmStudioEnabled,
          genericMode: !lmStudioEnabled,
          ...capabilityOverrides,
        }}
        connectivityStatus={{
          skills: {
            agent_conversation_memory: {
              enabled: memoryEnabled,
            },
          },
        }}
        developerModeEnabled={developerModeEnabled}
      />
    );
  }

  return {
    ...render(<Harness />),
    getObservedConfig: () => observedConfig,
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  localStorage.clear();
  openRouterAPI.getApiKeyStatus.mockResolvedValue({ has_key: true });
  openRouterAPI.getFreeModelSettings.mockResolvedValue({
    looping_enabled: false,
    auto_selector_enabled: false,
  });
  openRouterAPI.getModels.mockResolvedValue({
    models: [
      { id: 'openrouter/validator', name: 'OpenRouter Validator', context_length: 65536 },
      { id: 'openrouter/assistant', name: 'OpenRouter Assistant', context_length: 65536 },
      { id: 'openrouter/submitter', name: 'OpenRouter Submitter', context_length: 65536 },
    ],
  });
  openRouterAPI.getProviders.mockResolvedValue({ providers: [], endpoints: [] });
  api.getModels.mockResolvedValue({ models: [{ id: 'lm-validator' }, { id: 'lm-assistant' }] });
  mockCloudProvider('openai_codex_oauth', { configured: false });
  mockCloudProvider('xai_grok_oauth', { configured: false });
  mockCloudProvider('sakana_fugu', { configured: false });
  mockCloudProvider('openai_codex_oauth', { modelsResponse: { models: [] } });
  mockCloudProvider('xai_grok_oauth', { modelsResponse: { models: [] } });
  mockCloudProvider('sakana_fugu', { modelsResponse: { models: [] } });
});

test.each([false, true])('Codex effort covers all Aggregator roles with running=%s', async isRunning => {
  mockCloudProvider('openai_codex_oauth', { configured: true });
  mockCloudProvider('openai_codex_oauth', { modelsResponse: { models: [{ id: 'codex', supported_reasoning_levels: ['high', 'max'] }] } });
  const result = renderSettings({ isRunning, initialConfig: { ...baseConfig, validatorProvider: 'openai_codex_oauth', validatorModel: 'codex', validatorOpenrouterReasoningEffort: 'max', assistantProvider: 'openai_codex_oauth', assistantModel: 'codex', assistantOpenrouterReasoningEffort: 'max', submitterConfigs: [{ ...baseConfig.submitterConfigs[0], provider: 'openai_codex_oauth', modelId: 'codex', openrouterReasoningEffort: 'max' }] } });
  await waitFor(() => { expandRoleAdvancedSettings(); expect(screen.getAllByRole('combobox', { name: 'Codex Reasoning Effort' })).toHaveLength(3); });
  await waitFor(() => { expandRoleAdvancedSettings(); expect(screen.getAllByRole('combobox', { name: 'Codex Reasoning Effort' }).every(node => node.value === 'max')).toBe(true); });
  expect(result.getObservedConfig().assistantOpenrouterReasoningEffort).toBe('max');
  await waitFor(() => { expandRoleAdvancedSettings(); expect(screen.getAllByRole('combobox', { name: 'Codex Reasoning Effort' }).every(node => node.disabled === isRunning)).toBe(true); });
});

test.each([false, true])('xAI effort covers all Aggregator roles with running=%s', async isRunning => {
  mockCloudProvider('xai_grok_oauth', { configured: true });
  mockCloudProvider('xai_grok_oauth', { modelsResponse: { models: [{ id: 'grok-4.3' }] } });
  const result = renderSettings({ isRunning, initialConfig: { ...baseConfig, validatorProvider: 'xai_grok_oauth', validatorModel: 'grok-4.3', validatorOpenrouterReasoningEffort: 'medium', assistantProvider: 'xai_grok_oauth', assistantModel: 'grok-4.3', assistantOpenrouterReasoningEffort: 'medium', submitterConfigs: [{ ...baseConfig.submitterConfigs[0], provider: 'xai_grok_oauth', modelId: 'grok-4.3', openrouterReasoningEffort: 'medium' }] } });
  await waitFor(() => { expandRoleAdvancedSettings(); expect(screen.getAllByRole('combobox', { name: 'xAI Reasoning Effort' }).length).toBeGreaterThan(0); });
  const controls = screen.getAllByRole('combobox', { name: 'xAI Reasoning Effort' });
  expect(controls).toHaveLength(3);
  expect(controls.every(node => node.value === 'medium' && node.disabled === isRunning)).toBe(true);
  if (!isRunning) {
    fireEvent.change(controls[0], { target: { value: 'low' } });
    await waitFor(() => expect(result.getObservedConfig().submitterConfigs[0].openrouterReasoningEffort).toBe('low'));
  }
});

test('Kimi Code roles use the registry reasoning choices and model limits', async () => {
  mockCloudProvider('kimi_code', { configured: true });
  mockCloudProvider('kimi_code', {
    modelsResponse: { models: [{ id: 'k3', name: 'Kimi K3', context_length: 1048576 }, { id: 'kimi-for-coding-highspeed' }] },
  });
  const result = renderSettings({
    initialConfig: {
      ...baseConfig,
      validatorProvider: 'kimi_code',
      validatorModel: 'k3',
      validatorOpenrouterReasoningEffort: 'xhigh',
      submitterConfigs: [{ ...baseConfig.submitterConfigs[0], provider: 'kimi_code', modelId: 'kimi-for-coding-highspeed' }],
    },
  });
  // Validator and the Assistant (which mirrors the Validator) both use Kimi Code.
  await waitFor(() => { expandRoleAdvancedSettings(); expect(screen.getAllByRole('combobox', { name: 'Kimi Code Reasoning Effort' }).length).toBeGreaterThan(0); });
  const controls = screen.getAllByRole('combobox', { name: 'Kimi Code Reasoning Effort' });
  expect(controls.length).toBeGreaterThanOrEqual(1);
  const control = controls[0];
  expect(control).toHaveValue('max');
  expect([...control.options].map((option) => option.value)).toEqual(['auto', 'max', 'high', 'low', 'none']);
  expect(screen.getByText('This model always reasons; it has no effort setting.')).toBeInTheDocument();
  expect(cloudAccessAPI.getProviderStatus).toHaveBeenCalledWith('kimi_code');
  expect(result.getObservedConfig().validatorProvider).toBe('kimi_code');
});

test('shows a model error banner for any cloud provider', async () => {
  mockCloudProvider('kimi_code', { configured: true });
  mockCloudProvider('kimi_code', { modelsResponse: { models: [] } });
  renderSettings();
  expect(await screen.findByText(/no Kimi Code models were returned/)).toBeInTheDocument();
});

test('renders Assistant role and greys it out when Session History Memory is disabled', async () => {
  renderSettings({ memoryEnabled: false });

  expect(
    await screen.findByText(/Assistant requires Session History Memory/i)
  ).toBeInTheDocument();
  const assistantSection = screen
    .getByText(/Assistant requires Session History Memory/i)
    .closest('.submitter-config-section');
  expect(assistantSection).toHaveAttribute('aria-disabled', 'true');
  expect(assistantSection.querySelector('select')).toBeDisabled();
  expect(assistantSection.querySelector('input')).toBeDisabled();
});

test('keeps a configured model visible when discovery returns no models', async () => {
  openRouterAPI.getModels.mockResolvedValueOnce({ models: [] });
  renderSettings();

  const configuredOptions = await screen.findAllByRole('option', {
    name: 'openrouter/validator (configured)',
  });

  expect(configuredOptions.length).toBeGreaterThan(0);
  expect(configuredOptions[0].parentElement).toHaveValue('openrouter/validator');
});

test('persists omitted Assistant settings from Validator and preserves explicit Assistant settings', async () => {
  const { unmount } = renderSettings();

  await waitFor(() => {
    const saved = JSON.parse(localStorage.getItem('aggregator_settings'));
    expect(saved.assistantProvider).toBe('openrouter');
    expect(saved.assistantModel).toBe('openrouter/validator');
    expect(saved.assistantOpenrouterReasoningEffort).toBe('xhigh');
    expect(saved.assistantContextSize).toBe(7777);
    expect(saved.assistantMaxOutput).toBe(777);
  });

  unmount();
  localStorage.clear();

  renderSettings({
    initialConfig: {
      ...baseConfig,
      assistantProvider: 'openrouter',
      assistantModel: 'openrouter/assistant',
      assistantOpenrouterProvider: 'AssistantHost',
      assistantOpenrouterReasoningEffort: 'medium',
      assistantContextSize: 9999,
      assistantMaxOutput: 999,
    },
  });

  await waitFor(() => {
    const saved = JSON.parse(localStorage.getItem('aggregator_settings'));
    expect(saved.assistantModel).toBe('openrouter/assistant');
    expect(saved.assistantOpenrouterProvider).toBe('AssistantHost');
    expect(saved.assistantOpenrouterReasoningEffort).toBe('medium');
    expect(saved.assistantContextSize).toBe(9999);
    expect(saved.assistantMaxOutput).toBe(999);
  });
});

test('normalizes Assistant to OpenRouter when LM Studio is unavailable', async () => {
  const { getObservedConfig } = renderSettings({
    lmStudioEnabled: false,
    initialConfig: {
      ...baseConfig,
      assistantProvider: 'lm_studio',
      assistantModel: 'lm-assistant',
      assistantLmStudioFallback: 'lm-fallback',
    },
  });

  await waitFor(() => {
    const config = getObservedConfig();
    expect(config.assistantProvider).toBe('openrouter');
    expect(config.assistantModel).toBe('');
    expect(config.assistantLmStudioFallback).toBeNull();
  });
});

test('does not call desktop OAuth endpoints in hosted OpenRouter-only mode', async () => {
  renderSettings({ lmStudioEnabled: false });

  await waitFor(() => {
    expect(openRouterAPI.getApiKeyStatus).toHaveBeenCalled();
  });
  expect(cloudAccessAPI.getProviderStatus).not.toHaveBeenCalled();
  expect(cloudAccessAPI.getProviderModels).not.toHaveBeenCalled();
});

test('rejects raw settings when submitter count does not match configured roles', async () => {
  renderSettings({
    developerModeEnabled: true,
  });

  const rawToggle = await screen.findByRole('checkbox', { name: 'Edit Raw' });
  fireEvent.click(rawToggle);
  const editor = screen.getByRole('textbox');
  const raw = JSON.parse(editor.value);
  raw.numSubmitters = 1;
  raw.submitterConfigs = [
    raw.submitterConfigs[0],
    { ...raw.submitterConfigs[0], submitterId: 2 },
  ];
  fireEvent.change(editor, { target: { value: JSON.stringify(raw) } });
  fireEvent.click(screen.getByRole('button', { name: 'Save Raw Settings' }));

  expect(await screen.findByText(/numSubmitters must match the number of submitterConfigs/i))
    .toBeInTheDocument();
});

test('canonicalizes legacy persisted submitter IDs from array order', () => {
  localStorage.setItem('aggregator_settings', JSON.stringify({
    ...baseConfig,
    submitterConfigs: [
      { ...baseConfig.submitterConfigs[0], submitterId: 7 },
      { ...baseConfig.submitterConfigs[0], submitterId: 7 },
    ],
  }));

  expect(buildAggregatorConfigFromStorage().submitterConfigs.map(role => role.submitterId))
    .toEqual([1, 2]);
});


test('loads Sakana Fugu models when desktop capability is enabled and key is configured', async () => {
  mockCloudProvider('sakana_fugu', { configured: true });
  mockCloudProvider('sakana_fugu', { modelsResponse: {
    models: [{ id: 'fugu', name: 'Fugu', context_length: 1000000, max_output_tokens: 100000 }],
  } });

  renderSettings({
    capabilities: { lmStudioEnabled: true, genericMode: false, sakanaFuguAvailable: true },
  });

  await waitFor(() => {
    expect(cloudAccessAPI.getProviderStatus).toHaveBeenCalledWith('sakana_fugu');
    expect(cloudAccessAPI.getProviderModels).toHaveBeenCalledWith('sakana_fugu');
  });
});
