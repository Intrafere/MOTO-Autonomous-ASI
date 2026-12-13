import React, { useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import RoleAdvancedSettings from './RoleAdvancedSettings';

function Harness({ initial = null, onValue = () => {}, ...props }) {
  const [temperature, setTemperature] = useState(initial);
  return (
    <RoleAdvancedSettings
      temperature={temperature}
      onTemperatureChange={(value) => {
        setTemperature(value);
        onValue(value);
      }}
      provider="lm_studio"
      modelId="local-model"
      {...props}
    >
      <div className="settings-row"><label>Reasoning Effort</label></div>
    </RoleAdvancedSettings>
  );
}

test('the Advanced section starts collapsed and holds reasoning and temperature', () => {
  render(<Harness />);
  const trigger = screen.getByRole('button', { name: /Advanced/ });
  expect(trigger).toHaveAttribute('aria-expanded', 'false');
  expect(screen.queryByText('Reasoning Effort')).toBeNull();
  fireEvent.click(trigger);
  expect(trigger).toHaveAttribute('aria-expanded', 'true');
  expect(screen.getByText('Reasoning Effort')).toBeInTheDocument();
  expect(screen.getByLabelText('Temperature')).toHaveValue('default');
  expect(screen.getByRole('option', { name: 'Default (none published, standard 1.0)' })).toBeInTheDocument();
  expect(screen.getByText(
    "Default: sends nothing, so the provider uses the model's own default. No default temperature was found for this model; the standard is 1.0.",
  )).toBeInTheDocument();
});

test('Custom starts at the published default and accepts a typed value', () => {
  const onValue = vi.fn();
  render(
    <Harness
      onValue={onValue}
      provider="openrouter"
      modelId="qwen/qwen3"
      openRouterModel={{ id: 'qwen/qwen3', name: 'Qwen3', supported_parameters: ['temperature'], default_parameters: { temperature: 0.6 } }}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
  expect(screen.getByRole('option', { name: 'Default (model default 0.6)' })).toBeInTheDocument();
  expect(screen.getByText('Default: sends nothing, so Qwen3 uses its own default temperature, 0.6.')).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('Temperature'), { target: { value: 'custom' } });
  expect(onValue).toHaveBeenLastCalledWith(0.6);
  fireEvent.change(screen.getByLabelText('Custom temperature'), { target: { value: '0.9' } });
  expect(onValue).toHaveBeenLastCalledWith(0.9);
  fireEvent.change(screen.getByLabelText('Temperature'), { target: { value: 'default' } });
  expect(onValue).toHaveBeenLastCalledWith(null);
});

test('Custom without a published default starts at 1.0 and the duplicate note shows on submitters', () => {
  const onValue = vi.fn();
  render(<Harness onValue={onValue} showDuplicateNote />);
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
  expect(screen.getByText(/Duplicate submitters running this same model step away from this value/)).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('Temperature'), { target: { value: 'custom' } });
  expect(onValue).toHaveBeenLastCalledWith(1);
});

test('routes that never take a temperature are greyed out and explain why', () => {
  render(<Harness initial={0.4} provider="openai_codex_oauth" modelId="gpt-codex" showDuplicateNote />);
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
  const select = screen.getByLabelText('Temperature');
  expect(select).toBeDisabled();
  expect(select).toHaveValue('default');
  expect(select).toHaveAccessibleDescription(/The Codex backend rejects a temperature setting/);
  expect(screen.getByRole('button', { name: 'Why temperature is unavailable' })).toBeInTheDocument();
  expect(screen.queryByText(/Duplicate submitters/)).toBeNull();
});

test('a saved temperature on a route that takes none is shown and can be cleared', () => {
  const onValue = vi.fn();
  render(<Harness initial={0.4} onValue={onValue} provider="openai_codex_oauth" modelId="gpt-codex" />);
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
  expect(screen.getByText(
    'Your saved temperature 0.4 is kept but not sent to this model. It is used if this role falls back to a local model, or if you switch to a model that accepts one.',
  )).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Clear saved temperature' }));
  expect(onValue).toHaveBeenLastCalledWith(null);
  expect(screen.queryByText(/Your saved temperature/)).toBeNull();
});

test('a saved temperature on a card with no local fallback never mentions one', () => {
  render(<Harness initial={0.4} provider="openrouter" modelId="o/no-temp" openRouterModel={{ id: 'o/no-temp', supported_parameters: ['max_tokens'] }} localFallbackAvailable={false} />);
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
  expect(screen.getByText(
    'Your saved temperature 0.4 is kept but not sent to this model. It is used if you switch to a model that accepts one.',
  )).toBeInTheDocument();
  expect(screen.queryByText(/local model/)).toBeNull();
});

test('the Advanced button names its role and controls the body only while open', () => {
  render(<Harness roleName="Validator" />);
  const trigger = screen.getByRole('button', { name: 'Advanced settings for Validator' });
  expect(trigger).not.toHaveAttribute('aria-controls');
  fireEvent.click(trigger);
  const bodyId = trigger.getAttribute('aria-controls');
  expect(bodyId).toBeTruthy();
  expect(document.getElementById(bodyId)).toBeInTheDocument();
});

test('typing in the Custom field keeps in-progress text and only tidies it on leaving', () => {
  const onValue = vi.fn();
  render(<Harness initial={1.05} onValue={onValue} />);
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
  const field = screen.getByLabelText('Custom temperature');
  expect(field).toHaveDisplayValue('1.05');

  fireEvent.change(field, { target: { value: '1.0' } });
  expect(onValue).toHaveBeenLastCalledWith(1);
  expect(field).toHaveDisplayValue('1.0');

  fireEvent.change(field, { target: { value: '1.08' } });
  expect(onValue).toHaveBeenLastCalledWith(1.08);
  expect(field).toHaveDisplayValue('1.08');

  fireEvent.change(field, { target: { value: '2.5' } });
  expect(onValue).toHaveBeenLastCalledWith(2);
  expect(field).toHaveDisplayValue('2.5');
  fireEvent.blur(field);
  expect(field).toHaveDisplayValue('2');

  fireEvent.change(field, { target: { value: '' } });
  fireEvent.blur(field);
  expect(onValue).toHaveBeenLastCalledWith(null);
  expect(screen.getByLabelText('Temperature')).toHaveValue('default');
  expect(screen.queryByLabelText('Custom temperature')).toBeNull();
});

test('a stored value changed from outside replaces the field text', () => {
  const { rerender } = render(
    <RoleAdvancedSettings temperature={0.5} onTemperatureChange={() => {}} provider="lm_studio" modelId="local-model" />,
  );
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
  expect(screen.getByLabelText('Custom temperature')).toHaveDisplayValue('0.5');
  rerender(
    <RoleAdvancedSettings temperature={1.2} onTemperatureChange={() => {}} provider="lm_studio" modelId="local-model" />,
  );
  expect(screen.getByLabelText('Custom temperature')).toHaveDisplayValue('1.2');
});

test('the temperature hint names only the role temperature', () => {
  render(<Harness initial={0.3} />);
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
  expect(screen.getByText('Sends temperature 0.3 for this role.')).toBeInTheDocument();
  expect(screen.queryByText(/Supercharge/)).toBeNull();
});

test('a duplicate copy shows the temperature it actually runs at', () => {
  const { unmount } = render(<Harness temperatureVariant={1} />);
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
  expect(screen.getByText(
    'This submitter is copy 2 of this same model, so it runs at temperature 1.1 (+0.1 from the standard 1.0).',
  )).toBeInTheDocument();
  unmount();
  render(<Harness initial={0.7} temperatureVariant={2} />);
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
  expect(screen.getByText(
    'This submitter is copy 3 of this same model, so it runs at temperature 0.6 (−0.1 from its setting 0.7).',
  )).toBeInTheDocument();
});

test('the first copy shows no spread line', () => {
  render(<Harness temperatureVariant={0} showDuplicateNote />);
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
  expect(screen.queryByText(/This submitter is copy/)).toBeNull();
});
