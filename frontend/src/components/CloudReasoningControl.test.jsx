import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import CloudReasoningControl from './CloudReasoningControl';

const vllmModel = (id, metadata) => ({ id, provider_metadata: metadata });

test('a vLLM level model offers Auto, its levels from highest down, and none', () => {
  const onChange = vi.fn();
  const models = [vllmModel('openai/gpt-oss-20b', {
    supports_reasoning_effort: true,
    reasoning_style: 'reasoning_effort',
    reasoning_efforts: ['high', 'low', 'max'],
  })];
  render(
    <CloudReasoningControl provider="vllm" modelId="openai/gpt-oss-20b" models={models} value="low" onChange={onChange} />
  );
  const select = screen.getByLabelText('vLLM Reasoning Effort');
  expect([...select.options].map((option) => option.value)).toEqual(['auto', 'max', 'high', 'low', 'none']);
  expect(screen.getByRole('option', { name: 'Auto (max)' })).toBeInTheDocument();
  expect(select).toHaveValue('low');
  fireEvent.change(select, { target: { value: 'max' } });
  expect(onChange).toHaveBeenCalledWith('max');
});

test('a vLLM thinking-switch model offers only thinking on or off', () => {
  const models = [vllmModel('Qwen/Qwen3-8B', {
    supports_reasoning_effort: true,
    reasoning_style: 'thinking_switch',
    thinking_key: 'enable_thinking',
  })];
  const { rerender } = render(
    <CloudReasoningControl provider="vllm" modelId="Qwen/Qwen3-8B" models={models} value="high" onChange={() => {}} />
  );
  const select = screen.getByLabelText('vLLM Reasoning Effort');
  expect([...select.options].map((option) => option.textContent)).toEqual(['Auto (thinking on)', 'none (thinking off)']);
  // A saved level from another model shows as thinking on.
  expect(select).toHaveValue('auto');
  expect(screen.getByText(/only turns thinking on or off/)).toBeInTheDocument();
  rerender(
    <CloudReasoningControl provider="vllm" modelId="Qwen/Qwen3-8B" models={models} value="none" onChange={() => {}} />
  );
  expect(screen.getByLabelText('vLLM Reasoning Effort')).toHaveValue('none');
});

test('a model without a reasoning setting points to its own setup window', () => {
  const { rerender } = render(
    <CloudReasoningControl
      provider="vllm"
      modelId="Qwen/Qwen2.5"
      models={[vllmModel('Qwen/Qwen2.5', { supports_reasoning_effort: false })]}
      value="auto"
      onChange={() => {}}
    />
  );
  expect(screen.queryByLabelText('vLLM Reasoning Effort')).not.toBeInTheDocument();
  expect(screen.getByText(/Inference Connectivity \(vLLM\)/)).toBeInTheDocument();

  rerender(
    <CloudReasoningControl provider="openai_compatible" modelId="beta::m" models={[]} value="auto" onChange={() => {}} />
  );
  expect(screen.getByText(/Manual OpenAI-Compatible Endpoint Setup/)).toBeInTheDocument();
});
