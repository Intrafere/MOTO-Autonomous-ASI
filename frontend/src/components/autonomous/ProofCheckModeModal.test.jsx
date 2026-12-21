import React from 'react';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, test, vi } from 'vitest';
import ProofCheckModeModal from './ProofCheckModeModal';
import { api, autonomousAPI, openRouterAPI } from '../../services/api';
import useCloudAccessProviders from '../../hooks/useCloudAccessProviders';
import { buildProofRuntimeConfigForSource } from '../../hooks/useProofCheckRuntime';

vi.mock('../../services/api', () => ({
  api: { getModels: vi.fn(), getFeatures: vi.fn() },
  autonomousAPI: { getProofStatus: vi.fn() },
  cloudAccessAPI: { getProviderStatus: vi.fn(), getProviderModels: vi.fn() },
  openRouterAPI: {
    getApiKeyStatus: vi.fn(),
    getModels: vi.fn(),
    getProviders: vi.fn(),
  },
}));

vi.mock('../../hooks/useCloudAccessProviders', () => ({
  default: vi.fn(),
}));

vi.mock('../../hooks/useProofCheckRuntime', () => ({
  buildProofRuntimeConfigForSource: vi.fn(),
}));

const SAVED_VALIDATOR_ROLE_ID = 'openrouter/beta';

const SAVED_PROOF_ROLE = {
  provider: 'openrouter',
  model_id: 'openrouter/alpha',
  openrouter_provider: null,
  openrouter_reasoning_effort: 'auto',
  lm_studio_fallback_id: null,
  context_window: 131072,
  max_output_tokens: 25000,
  supercharge_enabled: false,
  supercharge_acceptance_depth: 3,
  temperature: null,
  max_call_seconds: null,
};

beforeEach(() => {
  vi.clearAllMocks();
  api.getFeatures.mockResolvedValue({ generic_mode: false, lm_studio_enabled: true });
  autonomousAPI.getProofStatus.mockResolvedValue({ proof_max_parallel_candidates: 6 });
  api.getModels.mockResolvedValue({ models: [{ id: 'lm-one' }] });
  openRouterAPI.getApiKeyStatus.mockResolvedValue({ has_key: true });
  openRouterAPI.getModels.mockResolvedValue({
    models: [
      { id: 'openrouter/alpha', name: 'Alpha', context_length: 200000 },
      { id: 'openrouter/beta', name: 'Beta', context_length: 100000 },
    ],
  });
  openRouterAPI.getProviders.mockResolvedValue({ providers: [], endpoints: [] });
  useCloudAccessProviders.mockReturnValue({
    statusByProvider: {},
    configuredProviders: [],
    modelErrors: [],
    modelsFor: () => [],
  });
  buildProofRuntimeConfigForSource.mockReturnValue({
    brainstorm: SAVED_PROOF_ROLE,
    paper: SAVED_PROOF_ROLE,
    validator: { ...SAVED_PROOF_ROLE, model_id: SAVED_VALIDATOR_ROLE_ID, context_window: 100000, max_output_tokens: 20000 },
  });
});

function modelCard() {
  return screen.getByRole('heading', { name: 'Proof Model for This Run' }).closest('.submitter-config-section');
}

function fieldIn(container, label) {
  const row = within(container).getByText(label, { selector: 'label' }).closest('.settings-row');
  return row.querySelector('select, input');
}

describe('ProofCheckModeModal', () => {
  test('offers one-confirm mode selection', async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal sourceTitle="Paper one" onClose={() => {}} onConfirm={onConfirm} />);

    expect(screen.getByRole('dialog', { name: 'Choose proof check mode' })).toBeTruthy();
    expect(screen.getByText('Run a Lean proof search for this source:')).toBeTruthy();
    expect(screen.getByText('Paper one')).toBeTruthy();
    expect(screen.getByText('Run One Round')).toBeTruthy();
    expect(screen.getByText('Run Rounds on Loop With Pruning')).toBeTruthy();
    expect(screen.getByText(/10 consecutive rounds find no candidates/i)).toBeTruthy();
    expect(screen.getByText(/Each empty round is reported in Live Activity/i)).toBeTruthy();
    expect(screen.getByText(/until you press Stop/i)).toBeTruthy();
    expect(screen.getAllByText(/^(High|Very high)$/).map((node) => node.textContent)).toEqual(['High', 'Very high']);
    await user.click(screen.getByRole('radio', { name: /Run Rounds on Loop With Pruning/ }));
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    expect(onConfirm).toHaveBeenCalledTimes(1);
    expect(onConfirm).toHaveBeenCalledWith('loop_with_pruning', {
      proofModelOverride: null,
      validatorModelOverride: null,
      selectionModelOverride: null,
      restartMasterProofs: false,
      noDiscoveryRoundLimit: null,
      maxParallelCandidates: null,
    });
    expect(api.getFeatures).not.toHaveBeenCalled();
    expect(openRouterAPI.getModels).not.toHaveBeenCalled();
  });

  test('Advanced sets the empty-round limit for a loop, with 0 meaning unlimited', async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal sourceTitle="Paper one" onClose={() => {}} onConfirm={onConfirm} />);

    const toggle = screen.getByRole('button', { name: 'Advanced' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    await user.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');

    const limit = screen.getByLabelText('Stop after this many empty rounds in a row');
    expect(limit).toHaveValue(10);
    // Editable while One Round is selected; changing it selects the loop mode.
    expect(limit).toBeEnabled();
    expect(screen.getByRole('radio', { name: /Run One Round/ })).toBeChecked();
    expect(screen.getByText(/changing it selects that mode/)).toBeTruthy();
    expect(limit.getAttribute('title')).toMatch(/Enter 0 for no limit/);
    await user.clear(limit);
    await user.type(limit, '0');
    expect(screen.getByRole('radio', { name: /Run Rounds on Loop With Pruning/ })).toBeChecked();
    expect(screen.getByText('0 = unlimited: the loop runs until you press Stop.')).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    expect(onConfirm).toHaveBeenCalledWith('loop_with_pruning', {
      proofModelOverride: null,
      validatorModelOverride: null,
      selectionModelOverride: null,
      restartMasterProofs: false,
      noDiscoveryRoundLimit: 0,
      maxParallelCandidates: null,
    });
  });

  test('Restart proof loop starts fresh instead of continuing unfinished master proofs', async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal sourceTitle="Paper one" onClose={() => {}} onConfirm={onConfirm} />);

    // Lives in Advanced, beside the other checkboxes.
    expect(screen.queryByRole('checkbox', { name: 'Restart proof loop' })).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    const restart = screen.getByRole('checkbox', { name: 'Restart proof loop' });
    expect(restart).not.toBeChecked();
    await user.click(restart);
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    expect(onConfirm).toHaveBeenCalledWith('one_round', expect.objectContaining({ restartMasterProofs: true }));
  });

  test('Advanced chooses a different model to select proofs, starting from the saved one', async () => {
    buildProofRuntimeConfigForSource.mockReturnValue({
      brainstorm: SAVED_PROOF_ROLE,
      paper: SAVED_PROOF_ROLE,
      validator: { ...SAVED_PROOF_ROLE, model_id: SAVED_VALIDATOR_ROLE_ID, context_window: 100000, max_output_tokens: 20000 },
      selection: { ...SAVED_PROOF_ROLE, model_id: 'openrouter/beta', context_window: 100000, max_output_tokens: 20000 },
    });
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal sourceType="brainstorm" sourceId="topic_001" sourceTitle="B1" onClose={() => {}} onConfirm={onConfirm} />);

    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    await user.click(screen.getByRole('checkbox', { name: 'Use a different model to select proofs for this run' }));
    expect(await screen.findByRole('heading', { name: 'Proof Selection Model for This Run' })).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    const options = onConfirm.mock.calls[0][1];
    expect(options.selectionModelOverride).toMatchObject({
      model_id: 'openrouter/beta',
      context_window: 100000,
      max_output_tokens: 20000,
      supercharge_enabled: false,
    });
    expect(options.proofModelOverride).toBeNull();
  });

  test('Advanced sets concurrent proof attempts for this run only', async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal sourceTitle="Paper one" onClose={() => {}} onConfirm={onConfirm} />);

    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    const concurrency = screen.getByLabelText('Concurrent proof attempts for this run');
    expect(concurrency).toHaveValue(null);
    await waitFor(() => expect(concurrency).toHaveAttribute('placeholder', '6'));
    expect(screen.getByText('Blank uses your saved setting (6). 0 = no limit.')).toBeTruthy();

    await user.type(concurrency, '2');
    // A concurrency choice works for either mode.
    expect(screen.getByRole('radio', { name: /Run One Round/ })).toBeChecked();
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    expect(onConfirm).toHaveBeenCalledWith('one_round', {
      proofModelOverride: null,
      validatorModelOverride: null,
      selectionModelOverride: null,
      restartMasterProofs: false,
      noDiscoveryRoundLimit: null,
      maxParallelCandidates: 2,
    });
  });

  test('an invalid concurrent proof attempts value keeps the run from starting', async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal onClose={() => {}} onConfirm={onConfirm} />);

    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    await user.type(screen.getByLabelText('Concurrent proof attempts for this run'), '5000');
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    expect(onConfirm).not.toHaveBeenCalled();
    expect(screen.getByRole('alert').textContent).toMatch(/concurrent proof attempts/);
  });

  test('an invalid empty-round limit keeps the run from starting', async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal onClose={() => {}} onConfirm={onConfirm} />);

    await user.click(screen.getByRole('radio', { name: /Run Rounds on Loop With Pruning/ }));
    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    await user.clear(screen.getByLabelText('Stop after this many empty rounds in a row'));
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    expect(onConfirm).not.toHaveBeenCalled();
    expect(screen.getByRole('alert').textContent).toMatch(/0 = unlimited/);
  });

  test('a different proof model uses the settings role card, starts from the saved proof model, and is sent for this run', async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(
      <ProofCheckModeModal
        sourceTitle="Brainstorm one"
        sourceType="brainstorm"
        sourceId="topic-1"
        onClose={() => {}}
        onConfirm={onConfirm}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    expect(screen.queryByRole('heading', { name: 'Proof Model for This Run' })).toBeNull();
    await user.click(screen.getByRole('checkbox', { name: 'Use a different proof model for this run' }));

    expect(buildProofRuntimeConfigForSource).toHaveBeenCalledWith('brainstorm', 'topic-1');
    const card = modelCard();
    expect(card.querySelector('.provider-toggle-btn')).toBeTruthy();
    expect(within(card).getByText('Supercharge')).toBeTruthy();
    await waitFor(() => expect(within(fieldIn(card, 'Model')).getByRole('option', { name: /Beta/ })).toBeTruthy());
    expect(fieldIn(card, 'Model')).toHaveValue('openrouter/alpha');
    expect(fieldIn(card, 'Context Window')).toHaveValue(131072);

    let resolveLimits;
    openRouterAPI.getProviders.mockReturnValue(new Promise((resolve) => { resolveLimits = resolve; }));
    await user.selectOptions(fieldIn(card, 'Model'), 'openrouter/beta');
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));
    expect(onConfirm).not.toHaveBeenCalled();
    expect(screen.getByRole('alert').textContent).toMatch(/Still loading the context window/);

    await act(async () => {
      resolveLimits({
        providers: ['Host'],
        endpoints: [{ provider_name: 'Host', context_length: 100000, max_completion_tokens: 8000 }],
      });
    });
    await waitFor(() => expect(fieldIn(modelCard(), 'Context Window')).toHaveValue(100000));
    // 100000 is off the Context Window input's 1024 step; the run must still start.
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    expect(onConfirm).toHaveBeenCalledTimes(1);
    const [mode, options] = onConfirm.mock.calls[0];
    expect(mode).toBe('one_round');
    expect(options.noDiscoveryRoundLimit).toBeNull();
    expect(options.proofModelOverride).toMatchObject({
      provider: 'openrouter',
      model_id: 'openrouter/beta',
      context_window: 100000,
      supercharge_enabled: false,
      supercharge_acceptance_depth: 3,
    });
    expect(options.proofModelOverride.max_output_tokens).toBeLessThan(100000);
  });

  test('per-run model cards start with Supercharge off even when the saved roles use it', async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    const superchargedRole = { ...SAVED_PROOF_ROLE, supercharge_enabled: true, supercharge_acceptance_depth: 5 };
    buildProofRuntimeConfigForSource.mockReturnValue({ brainstorm: superchargedRole, validator: superchargedRole });
    render(<ProofCheckModeModal sourceType="brainstorm" sourceId="topic-1" onClose={() => {}} onConfirm={onConfirm} />);

    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    await user.click(screen.getByRole('checkbox', { name: 'Use a different proof model for this run' }));
    await user.click(screen.getByRole('checkbox', { name: 'Use a different Validator model for this run' }));
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    const [, options] = onConfirm.mock.calls[0];
    const expected = { supercharge_enabled: false, supercharge_acceptance_depth: 5 };
    expect(options.proofModelOverride).toMatchObject(expected);
    expect(options.validatorModelOverride).toMatchObject(expected);
  });

  test('collapsing Advanced while new limits load keeps the lookup, and the collapsed menu shows the choices', async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal sourceType="brainstorm" sourceId="topic-1" onClose={() => {}} onConfirm={onConfirm} />);

    await user.click(screen.getByRole('radio', { name: /Run Rounds on Loop With Pruning/ }));
    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    await user.click(screen.getByRole('checkbox', { name: 'Use a different proof model for this run' }));
    await waitFor(() => expect(within(fieldIn(modelCard(), 'Model')).getByRole('option', { name: /Beta/ })).toBeTruthy());
    const limit = screen.getByLabelText('Stop after this many empty rounds in a row');
    await user.clear(limit);
    await user.type(limit, '0');

    let resolveLimits;
    openRouterAPI.getProviders.mockReturnValue(new Promise((resolve) => { resolveLimits = resolve; }));
    await user.selectOptions(fieldIn(modelCard(), 'Model'), 'openrouter/beta');
    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    expect(screen.getByText('Proof model: openrouter/beta · Empty-round limit: unlimited')).toBeTruthy();

    await user.click(screen.getByRole('button', { name: 'Start proof check' }));
    expect(onConfirm).not.toHaveBeenCalled();
    await act(async () => {
      resolveLimits({
        providers: ['Host'],
        endpoints: [{ provider_name: 'Host', context_length: 100000, max_completion_tokens: 8000 }],
      });
    });
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    expect(onConfirm).toHaveBeenCalledTimes(1);
    expect(onConfirm.mock.calls[0][1]).toMatchObject({
      noDiscoveryRoundLimit: 0,
      proofModelOverride: { model_id: 'openrouter/beta', context_window: 100000 },
    });
  });

  test('Enter in an Advanced number field does not start the run', async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal onClose={() => {}} onConfirm={onConfirm} />);

    await user.click(screen.getByRole('radio', { name: /Run Rounds on Loop With Pruning/ }));
    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    await user.type(screen.getByLabelText('Stop after this many empty rounds in a row'), '{Enter}');

    expect(onConfirm).not.toHaveBeenCalled();
  });

  test('a different Validator model starts from the saved Validator and is sent apart from the proof model', async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal sourceType="paper" sourceId="paper-1" onClose={() => {}} onConfirm={onConfirm} />);

    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    await user.click(screen.getByRole('checkbox', { name: 'Use a different Validator model for this run' }));
    const card = screen.getByRole('heading', { name: 'Validator Model for This Run' }).closest('.submitter-config-section');
    expect(screen.queryByRole('heading', { name: 'Proof Model for This Run' })).toBeNull();
    await waitFor(() => expect(within(fieldIn(card, 'Model')).getByRole('option', { name: /Alpha/ })).toBeTruthy());
    expect(fieldIn(card, 'Model')).toHaveValue(SAVED_VALIDATOR_ROLE_ID);

    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    expect(screen.getByText(`Validator: ${SAVED_VALIDATOR_ROLE_ID}`)).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    const [, options] = onConfirm.mock.calls[0];
    expect(options.proofModelOverride).toBeNull();
    expect(options.validatorModelOverride).toMatchObject({
      provider: 'openrouter',
      model_id: SAVED_VALIDATOR_ROLE_ID,
      context_window: 100000,
      max_output_tokens: 20000,
    });
  });

  test('a different Validator model without a model chosen keeps the run from starting', async () => {
    buildProofRuntimeConfigForSource.mockReturnValue(null);
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal sourceType="paper" sourceId="paper-1" onClose={() => {}} onConfirm={onConfirm} />);

    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    await user.click(screen.getByRole('checkbox', { name: 'Use a different Validator model for this run' }));
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    expect(onConfirm).not.toHaveBeenCalled();
    expect(screen.getByRole('alert').textContent).toMatch(/Choose a Validator model for this proof run/);
  });

  test('a different proof model without a model chosen keeps the run from starting', async () => {
    buildProofRuntimeConfigForSource.mockReturnValue(null);
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<ProofCheckModeModal sourceType="paper" sourceId="paper-1" onClose={() => {}} onConfirm={onConfirm} />);

    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    await user.click(screen.getByRole('checkbox', { name: 'Use a different proof model for this run' }));
    await user.click(screen.getByRole('button', { name: 'Start proof check' }));

    expect(onConfirm).not.toHaveBeenCalled();
    expect(screen.getByRole('alert').textContent).toMatch(/Choose a model for this proof run/);
  });

  test('typing in the Advanced fields keeps focus when the parent re-renders', async () => {
    const user = userEvent.setup();
    const { rerender } = render(<ProofCheckModeModal onClose={() => {}} onConfirm={() => {}} />);
    await user.click(screen.getByRole('radio', { name: /Run Rounds on Loop With Pruning/ }));
    await user.click(screen.getByRole('button', { name: 'Advanced' }));
    const limit = screen.getByLabelText('Stop after this many empty rounds in a row');
    limit.focus();
    rerender(<ProofCheckModeModal onClose={() => {}} onConfirm={() => {}} />);
    expect(document.activeElement).toBe(limit);
  });

  test('shows a bounded source prompt preview with the full prompt available as a title', () => {
    const sourceTitle = `Solve this exact objective ${'with detailed supporting context '.repeat(12)}`.trim();
    render(<ProofCheckModeModal sourceTitle={sourceTitle} onClose={() => {}} onConfirm={() => {}} />);

    const sourcePreview = document.querySelector('.proof-check-mode-modal__source-title');
    expect(sourcePreview.textContent.length).toBeLessThanOrEqual(180);
    expect(sourcePreview.textContent.endsWith('…')).toBe(true);
    expect(sourcePreview).toHaveAttribute('title', sourceTitle);
  });

  test('closes on Escape and restores focus', async () => {
    const onClose = vi.fn();
    const opener = document.createElement('button');
    document.body.appendChild(opener);
    opener.focus();
    const { unmount } = render(
      <ProofCheckModeModal onClose={onClose} onConfirm={() => {}} />,
    );

    fireEvent.keyDown(window, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
    unmount();
    await waitFor(() => expect(document.activeElement).toBe(opener));
  });

  test('does not dismiss while a confirmation is in flight', () => {
    const onClose = vi.fn();
    render(<ProofCheckModeModal busy onClose={onClose} onConfirm={() => {}} />);

    fireEvent.mouseDown(document.querySelector('.proof-check-mode-modal__backdrop'));
    fireEvent.keyDown(window, { key: 'Escape' });

    expect(onClose).not.toHaveBeenCalled();
    expect(screen.getByRole('status').textContent).toContain('Starting proof run');
  });
});
