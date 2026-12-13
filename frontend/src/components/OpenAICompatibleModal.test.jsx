import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import OpenAICompatibleModal, { buildOpenAICompatibleConfig, slugifyEndpointId } from './OpenAICompatibleModal';
import CloudReasoningControl from './CloudReasoningControl';
import { openAICompatibleAPI } from '../services/api';
import { roleTemperatureSupport } from '../utils/roleTemperature';

vi.mock('../services/api', () => ({
  openAICompatibleAPI: {
    getStatus: vi.fn(),
    getCatalog: vi.fn(),
    saveConfig: vi.fn(),
    clear: vi.fn(),
  },
}));

const SAVED = {
  configured: true,
  endpoints: [{
    endpoint_id: 'beta',
    label: 'Beta',
    base_url: 'https://beta.example.com/v1',
    output_limit_field: 'max_tokens',
    stream_usage: true,
    has_api_key: true,
    key_source: 'keyring',
    models: [{
      model_id: 'beta-r',
      context_length: 32000,
      max_output_tokens: 4000,
      reasoning_style: 'reasoning_effort',
      reasoning_efforts: ['low', 'high'],
      supports_temperature: true,
      supports_tools: true,
      input_price_per_million: null,
      output_price_per_million: null,
    }],
  }],
};

function renderModal(props = {}) {
  const handlers = { onClose: vi.fn(), onChanged: vi.fn() };
  render(<OpenAICompatibleModal isOpen capabilities={{ genericMode: false }} {...handlers} {...props} />);
  return handlers;
}

beforeEach(() => {
  vi.clearAllMocks();
  openAICompatibleAPI.getStatus.mockResolvedValue({ status: SAVED });
});

test('endpoint ids follow the backend slug rule and new endpoints never collide', () => {
  expect(slugifyEndpointId('  My Cloud API! ')).toBe('my-cloud-api');
  expect(slugifyEndpointId('')).toBe('endpoint');
  const body = buildOpenAICompatibleConfig([
    { endpoint_id: 'beta', label: 'Beta', base_url: 'u', output_limit_field: 'max_tokens', stream_usage: true, apiKey: '', clearKey: true, models: [] },
    { endpoint_id: '', label: 'Beta', base_url: 'u2', output_limit_field: 'max_tokens', stream_usage: true, apiKey: ' k ', clearKey: false, models: [] },
  ]);
  expect(body.endpoints.map((item) => item.endpoint_id)).toEqual(['beta', 'beta-2']);
  expect(body.keys).toEqual({ 'beta-2': 'k' });
  expect(body.clearKeys).toEqual(['beta']);
});

test('loads the saved endpoints, never shows a key, and saves edits', async () => {
  openAICompatibleAPI.saveConfig.mockResolvedValue({ status: SAVED, models: [{ id: 'beta::beta-r' }] });
  const { onChanged } = renderModal();
  const name = await screen.findByLabelText('Name');
  expect(name).toHaveValue('Beta');
  expect(screen.getByLabelText(/API key/)).toHaveValue('');
  fireEvent.change(screen.getByLabelText('Max output tokens'), { target: { value: '6000' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save endpoints' }));
  await waitFor(() => expect(openAICompatibleAPI.saveConfig).toHaveBeenCalled());
  const body = openAICompatibleAPI.saveConfig.mock.calls[0][0];
  expect(body.endpoints[0]).toMatchObject({ endpoint_id: 'beta', base_url: 'https://beta.example.com/v1' });
  expect(body.endpoints[0].models[0]).toMatchObject({ model_id: 'beta-r', max_output_tokens: 6000, reasoning_efforts: ['low', 'high'] });
  expect(body.keys).toEqual({});
  await waitFor(() => expect(onChanged).toHaveBeenCalledWith(true, expect.anything()));
});

test('a listed model is added with only the limits the endpoint published', async () => {
  openAICompatibleAPI.getCatalog.mockResolvedValue({
    models: [{ model_id: 'big', context_length: 131072, kind: 'chat' }],
  });
  renderModal();
  await screen.findByLabelText('Name');
  fireEvent.click(screen.getByRole('button', { name: 'Load model list' }));
  await waitFor(() => expect(openAICompatibleAPI.getCatalog).toHaveBeenCalledWith({
    baseUrl: 'https://beta.example.com/v1', apiKey: '', endpointId: 'beta',
  }));
  fireEvent.click(await screen.findByRole('button', { name: 'Add selected model' }));
  const contexts = screen.getAllByLabelText('Context window (tokens)');
  const outputs = screen.getAllByLabelText('Max output tokens');
  expect(contexts[1]).toHaveValue(131072);
  expect(outputs[1]).toHaveValue(null);
});

test('a backend error is shown and hosted mode shows the provider as unavailable', async () => {
  openAICompatibleAPI.saveConfig.mockRejectedValue(new Error('Enter the context window for x.'));
  renderModal();
  await screen.findByLabelText('Name');
  fireEvent.click(screen.getByRole('button', { name: 'Save endpoints' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Enter the context window for x.');
});

test('hosted mode never loads endpoints', () => {
  renderModal({ capabilities: { genericMode: true } });
  expect(openAICompatibleAPI.getStatus).not.toHaveBeenCalled();
  expect(screen.getByText(/disabled in hosted\/generic mode/)).toBeInTheDocument();
});

test('the role reasoning control offers the model levels and temperature follows the model setup', () => {
  const models = [{
    id: 'beta::beta-r',
    provider_metadata: { supports_reasoning_effort: true, reasoning_efforts: ['low', 'high'], supports_temperature: false },
  }];
  render(
    <CloudReasoningControl provider="openai_compatible" modelId="beta::beta-r" models={models} value="max" onChange={() => {}} />
  );
  const select = screen.getByLabelText('OpenAI-Compatible Reasoning Effort');
  expect([...select.options].map((option) => option.value)).toEqual(['auto', 'high', 'low', 'none']);
  expect(select).toHaveValue('auto');
  expect(screen.getByRole('option', { name: 'Auto (high)' })).toBeInTheDocument();
  const support = roleTemperatureSupport('openai_compatible', 'beta::beta-r', models[0]);
  expect(support.supported).toBe(false);
  expect(roleTemperatureSupport('openai_compatible', 'beta::beta-r', null).supported).toBe(true);
});
