import React, { useState } from 'react';
import { render, screen, fireEvent, within } from '@testing-library/react';
import { ProofCompetitionSettings } from './AutonomousResearchSettings';
import { buildCloudProvidersView } from '../../hooks/useCloudAccessProviders';
import { expandRoleAdvancedSettings } from '../../test/roleAdvanced';

const NO_CLOUD_PROVIDERS = buildCloudProvidersView({});

function Harness({ model = 'primary', isRunning = false, lmStudioEnabled = true,
  initialCompetition = { enabled: false, secondaries: [] } }) {
  const [competition, setCompetition] = useState(initialCompetition);
  const [rigor, setRigor] = useState({ high_param_provider: 'lm_studio', high_param_model: model,
    high_param_context_window: 64000, high_param_max_tokens: 8000 });
  const [lastModel, setLastModel] = useState(model);
  if (model !== lastModel) {
    setLastModel(model);
    setRigor(current => ({ ...current, high_param_model: model }));
  }
  const set = (field, value) => setRigor(current => ({ ...current, [field]: value }));
  const primaryRoleHandlers = {
    handleProviderChange: (prefix, provider) => setRigor(current => (current[`${prefix}_provider`] === provider
      ? current : { ...current, [`${prefix}_provider`]: provider, [`${prefix}_model`]: '' })),
    handleModelChange: (prefix, value) => set(`${prefix}_model`, value),
    handleOpenRouterProviderChange: (prefix, value) => set(`${prefix}_openrouter_provider`, value),
    handleChange: set,
    handleNumericBlur: (field, value) => set(field, Number(value)),
  };
  return <><ProofCompetitionSettings
    localConfig={{ ...rigor, proof_competition: competition }}
    onChange={setCompetition} primaryRoleHandlers={primaryRoleHandlers}
    lmStudioModels={[{ id: 'primary' }, { id: 'changed' }, { id: 'other' }]}
    openRouterModels={[]} cloudProviders={NO_CLOUD_PROVIDERS}
    modelProviders={{}} lmStudioEnabled={lmStudioEnabled} isRunning={isRunning} hasOpenRouterKey
  /><output data-testid="state">{JSON.stringify(competition)}</output>
  <output data-testid="rigor">{JSON.stringify(rigor)}</output></>;
}

test('Codex competition primary edits Rigor & Proofs and secondary effort uses its own catalog', () => {
  const onChange = vi.fn();
  const role = { provider: 'openai_codex_oauth', model_id: 'codex', openrouter_reasoning_effort: 'max', context_window: 400000, max_tokens: 32000 };
  const handleChange = vi.fn();
  render(<ProofCompetitionSettings localConfig={{ high_param_provider: role.provider, high_param_model: role.model_id, high_param_openrouter_reasoning_effort: 'max', proof_competition: { enabled: true, secondaries: [role] } }} onChange={onChange} primaryRoleHandlers={{ handleChange }} lmStudioModels={[]} openRouterModels={[]} cloudProviders={buildCloudProvidersView({ openai_codex_oauth: { configured: true, models: [{ id: 'codex', supported_reasoning_levels: [{ effort: 'medium' }, { effort: 'max' }] }] } })} modelProviders={{}} lmStudioEnabled />);
  expandRoleAdvancedSettings();
  const controls = screen.getAllByRole('combobox', { name: 'Codex Reasoning Effort' });
  expect(controls[0]).not.toBeDisabled();
  fireEvent.change(controls[0], { target: { value: 'medium' } });
  expect(handleChange).toHaveBeenCalledWith('high_param_openrouter_reasoning_effort', 'medium');
  expect(onChange).not.toHaveBeenCalled();
  expect(controls[1]).not.toBeDisabled();
  expect(controls[1]).toHaveValue('max');
  fireEvent.change(controls[1], { target: { value: 'medium' } });
  expect(onChange).toHaveBeenCalled();
});

test('opt-in reveals editable primary and ordered add/remove controls', () => {
  const view = render(<Harness />);
  expect(screen.queryByText('Secondary proof model 1')).toBeNull();
  fireEvent.click(screen.getByLabelText('Duplicate role to compete against other AI(s)'));
  const primary = screen.getByText('Primary proof model (same as Rigor & Proofs)').closest('.submitter-config-section');
  expect(within(primary).getAllByRole('spinbutton').every(input => !input.disabled)).toBe(true);
  expect(screen.getByText('Secondary proof model 1')).toBeTruthy();
  const competitionBadge = () => document.querySelector('[aria-label="Proof model competition"] .usage-level-badge');
  expect(competitionBadge()).toHaveAttribute('data-usage-level', 'medium');
  fireEvent.click(screen.getByText('+ Add secondary proof model'));
  expect(screen.getByText('Secondary proof model 2')).toBeTruthy();
  expect(competitionBadge()).toHaveAttribute('data-usage-level', 'high');
  fireEvent.click(screen.getByLabelText('Remove secondary proof model 1'));
  expect(screen.queryByText('Secondary proof model 2')).toBeNull();
  view.rerender(<Harness model="changed" />);
  expect(within(primary).getByRole('combobox').value).toBe('changed');
  expect(screen.getByTestId('state').textContent).not.toContain('"primary"');
});

test('competition help explains fallback and hosted controls omit local providers', () => {
  render(<Harness lmStudioEnabled={false} />);
  fireEvent.click(screen.getByLabelText('Duplicate role to compete against other AI(s)'));
  expect(screen.queryByText('LM Studio')).toBeNull();
  fireEvent.focus(screen.getByLabelText('Learn about proof model competition'));
  expect(screen.getByText(/Each model gets up to five proof attempts/).textContent).toMatch(/private failure feedback/);
});

test('running locks competition and Supercharge shows without developer mode', () => {
  const view = render(<Harness />);
  fireEvent.click(screen.getByLabelText('Duplicate role to compete against other AI(s)'));
  expect(screen.getAllByText('Supercharge')).toHaveLength(2);
  view.rerender(<Harness isRunning />);
  expect(screen.getAllByText('Supercharge')).toHaveLength(2);
  expect(document.querySelectorAll('[data-usage-level="very_high"]')).toHaveLength(2);
  expect(screen.getByLabelText('Duplicate role to compete against other AI(s)').disabled).toBe(true);
  expect(screen.getByText('+ Add secondary proof model').disabled).toBe(true);
});

test('primary can change while secondaries are set, including a provider switch', () => {
  render(<Harness initialCompetition={{ enabled: true, secondaries: [
    { provider: 'lm_studio', model_id: 'other', context_window: 32000, max_tokens: 4000 }] }} />);
  const primary = () => screen.getByText('Primary proof model (same as Rigor & Proofs)').closest('.submitter-config-section');
  fireEvent.change(within(primary()).getByRole('combobox'), { target: { value: 'changed' } });
  expect(JSON.parse(screen.getByTestId('rigor').textContent).high_param_model).toBe('changed');
  fireEvent.change(within(primary()).getAllByRole('spinbutton')[0], { target: { value: '90000' } });
  expect(JSON.parse(screen.getByTestId('rigor').textContent).high_param_context_window).toBe('90000');
  // Switching provider clears the model; the primary card must stay so a new model can be picked.
  fireEvent.click(within(primary()).getByText('OpenRouter'));
  expect(JSON.parse(screen.getByTestId('rigor').textContent)).toMatchObject({ high_param_provider: 'openrouter', high_param_model: '' });
  expect(within(primary()).getAllByRole('combobox')[0]).not.toBeDisabled();
  expect(screen.getByText('Select a primary proof model to run with competitors.')).toBeTruthy();
  expect(screen.getByText('Secondary proof model 1')).toBeTruthy();
  const secondaries = JSON.parse(screen.getByTestId('state').textContent).secondaries;
  expect(secondaries).toEqual([expect.objectContaining({ model_id: 'other', context_window: 32000 })]);
});
