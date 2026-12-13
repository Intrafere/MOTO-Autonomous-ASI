import React from 'react';
import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import WorkflowPanel from './WorkflowPanel';
import { autonomousAPI, proofSearchAPI, spendAPI, translationAPI, workflowAPI } from '../services/api';
import { AutoTranslateContext } from '../hooks/useAutoTranslate';

const listeners = new Map();

vi.mock('../services/websocket', () => ({
  websocket: {
    on: vi.fn((event, callback) => {
      if (!listeners.has(event)) listeners.set(event, []);
      listeners.get(event).push(callback);
    }),
    off: vi.fn((event, callback) => {
      const callbacks = listeners.get(event) || [];
      const index = callbacks.indexOf(callback);
      if (index >= 0) callbacks.splice(index, 1);
    }),
  },
}));

vi.mock('../services/api', () => ({
  boostAPI: {
    getStatus: vi.fn().mockResolvedValue({
      success: true,
      status: {
        enabled: false,
        boost_next_count: 0,
        boosted_categories: [],
        boost_always_prefer: false,
      },
    }),
    getCategories: vi.fn().mockResolvedValue({ success: true, categories: [] }),
    setNextCount: vi.fn(),
    setAlwaysPrefer: vi.fn(),
    toggleCategory: vi.fn(),
  },
  workflowAPI: {
    getTokenStats: vi.fn().mockResolvedValue({
      success: true,
      total_input: 10,
      total_output: 20,
      by_model: {},
      elapsed_seconds: 30,
    }),
    getPredictions: vi.fn().mockResolvedValue({ success: true, mode: 'idle', tasks: [] }),
    getSolutionPath: vi.fn().mockResolvedValue({
      success: true,
      enabled: false,
      mode: 'idle',
      run_id: null,
      revision: null,
      steps: [],
      queued_proposals: 0,
      reviewing_proposals: 0,
    }),
  },
  proofSearchAPI: {
    getAssistantLatestPack: vi.fn(),
    getProof: vi.fn(),
  },
  autonomousAPI: {
    controlDirector: vi.fn(),
  },
  spendAPI: {
    getSpend: vi.fn().mockResolvedValue(null),
    setSpendSettings: vi.fn(),
    resetSpend: vi.fn(),
  },
  translationAPI: {
    getStatus: vi.fn(),
    registerDocuments: vi.fn(),
    lookupDocuments: vi.fn(),
  },
}));

const assistantPack = {
  enabled: true,
  has_pack: true,
  target_hash: 'target_hash',
  result_count: 1,
  max_result_count: 7,
  results: [
    {
      search_id: 'manual:proof_1',
      corpus: 'manual',
      corpus_scope: 'history',
      proof_id: 'proof_1',
      session_id: 'manual_run_1',
      theorem_name: 'Memory.Helper',
      theorem_statement: 'theorem helper : True',
      proof_description: 'A hydrated proof support.',
      novelty_tier: 'mathematical_discovery',
      novelty_reasoning: 'Useful discovery.',
      relevance_reason: 'Matches the active target.',
      lean_code: '',
      has_hydrated_code: true,
    },
  ],
};

beforeEach(() => {
  vi.clearAllMocks();
  listeners.clear();
  proofSearchAPI.getAssistantLatestPack.mockResolvedValue(assistantPack);
  proofSearchAPI.getProof.mockResolvedValue({
    ...assistantPack.results[0],
    proof_description: 'Hydrated proof history detail.',
    lean_code: 'theorem helper : True := by trivial',
  });
  window.localStorage.clear();
  window.localStorage.setItem('workflow_panel_collapsed', 'false');
});

test('renders Assistant Memory Bank proof tiles and opens hydrated proof preview', async () => {
  const user = userEvent.setup();
  const onOpenAssistantProof = vi.fn();

  render(
    <WorkflowPanel
      isRunning={false}
      onOpenBoostSettings={vi.fn()}
      onOpenAssistantProof={onOpenAssistantProof}
    />
  );

  expect(await screen.findByText('Assistant Memory Bank')).toBeInTheDocument();
  const tile = await screen.findByRole('button', { name: /Memory.Helper/i });
  expect(tile.className).toContain('assistant-proof-tile--gold');
  expect(screen.getByText('1/7')).toBeInTheDocument();

  await user.click(tile);

  expect(onOpenAssistantProof).toHaveBeenCalledWith(expect.objectContaining({ proof_id: 'proof_1' }));
  await waitFor(() => {
    expect(proofSearchAPI.getProof).toHaveBeenCalledWith('manual', 'proof_1', {
      searchId: 'manual:proof_1',
      runId: null,
      sessionId: 'manual_run_1',
    });
  });
  expect(await screen.findByText(/Hydrated proof history detail/i)).toBeInTheDocument();
  expect(screen.getByText(/theorem helper : True := by trivial/i)).toBeInTheDocument();
});

test('the opened proof history preview has a language menu and shows its translation', async () => {
  const user = userEvent.setup();
  translationAPI.registerDocuments.mockImplementation(async ({ documents }) => ({
    success: true,
    documents: documents.map((document) => ({
      doc_key: document.docKey,
      doc_hash: 'hash-history',
      language: 'es',
      status: 'complete',
      translated_units: 2,
      total_units: 2,
      queue_position: null,
      parts: { theorem_statement: 'teorema auxiliar : Verdadero', formal_sketch: 'Detalle traducido.' },
      requested: false,
      automatic: false,
    })),
  }));
  const translationContext = {
    available: true,
    status: { enabled: true, state: 'translating' },
    enabled: true,
    languages: [{ key: 'es', name: 'Spanish', custom: false }],
    displayLanguage: 'es',
    setDisplayLanguage: vi.fn(),
    refreshStatus: vi.fn(),
    subscribeProgress: () => () => {},
    recentActivity: [],
  };

  render(
    <AutoTranslateContext.Provider value={translationContext}>
      <WorkflowPanel isRunning={false} onOpenBoostSettings={vi.fn()} onOpenAssistantProof={vi.fn()} />
    </AutoTranslateContext.Provider>
  );
  await user.click(await screen.findByRole('button', { name: /Memory.Helper/i }));

  expect(await screen.findByText('teorema auxiliar : Verdadero')).toBeInTheDocument();
  expect(screen.getByText('Detalle traducido.')).toBeInTheDocument();
  expect(screen.getByLabelText('Language')).toHaveValue('es');
  // Lean code stays untranslated.
  expect(screen.getByText(/theorem helper : True := by trivial/i)).toBeInTheDocument();
  const registered = translationAPI.registerDocuments.mock.calls.at(-1)[0];
  expect(registered.documents[0]).toMatchObject({
    docKey: 'proof:history:manual:proof_1',
    kind: 'proof',
    profile: 'fields',
    parts: { theorem_statement: 'theorem helper : True', formal_sketch: 'Hydrated proof history detail.' },
  });
});

test('shows Assistant memory disabled reason from latest-pack status', async () => {
  proofSearchAPI.getAssistantLatestPack.mockResolvedValue({
    enabled: false,
    has_pack: false,
    results: [],
    disabled_reason: 'Session History Memory is disabled.',
  });

  render(
    <WorkflowPanel
      isRunning={false}
      onOpenBoostSettings={vi.fn()}
      onOpenAssistantProof={vi.fn()}
    />
  );

  expect(await screen.findByText('Session History Memory is disabled.')).toBeInTheDocument();
});

test('disabled latest-pack response clears stale Assistant proof tiles', async () => {
  proofSearchAPI.getAssistantLatestPack.mockResolvedValue(assistantPack);

  render(
    <WorkflowPanel
      isRunning={false}
      onOpenBoostSettings={vi.fn()}
      onOpenAssistantProof={vi.fn()}
      collapsed={false}
    />
  );

  expect(await screen.findByText('Memory.Helper')).toBeInTheDocument();
  act(() => {
    listeners.get('assistant_proof_pack_updated')?.forEach((callback) => callback({
      enabled: false,
      has_pack: false,
      results: [],
      disabled_reason: 'Session History Memory is disabled.',
    }));
  });
  await waitFor(() => {
    expect(screen.queryByText('Memory.Helper')).not.toBeInTheDocument();
  });
  expect(await screen.findByText('Session History Memory is disabled.')).toBeInTheDocument();
});

test('refreshes queued solution-path state and ignores stale revision events', async () => {
  workflowAPI.getSolutionPath
    .mockResolvedValueOnce({
      success: true,
      enabled: true,
      mode: 'autonomous',
      run_id: 'run-1',
      acceptance_count: 5,
      revision: 3,
      steps: [{ step_id: 'one', title: 'First', status: 'active' }],
      queued_proposals: 0,
      reviewing_proposals: 0,
    })
    .mockResolvedValueOnce({
      success: true,
      enabled: true,
      mode: 'autonomous',
      run_id: 'run-1',
      acceptance_count: 5,
      revision: 3,
      steps: [{ step_id: 'one', title: 'First', status: 'active' }],
      queued_proposals: 1,
      reviewing_proposals: 0,
    });

  render(
    <WorkflowPanel
      isRunning
      onOpenBoostSettings={vi.fn()}
      onOpenAssistantProof={vi.fn()}
      collapsed={false}
    />
  );
  expect(await screen.findByText(/1 steps · revision 3/i)).toBeInTheDocument();

  act(() => {
    listeners.get('solution_path_proposal_queued')?.forEach((callback) => callback({
      run_id: 'run-1',
      revision: 3,
    }));
  });
  await waitFor(() => expect(workflowAPI.getSolutionPath).toHaveBeenCalledTimes(2));
  expect(screen.getByText(/1 solution-path update\(s\) queued/i)).toBeInTheDocument();

  act(() => {
    listeners.get('solution_path_updated')?.forEach((callback) => callback({
      run_id: 'run-1',
      revision: 2,
    }));
  });
  expect(workflowAPI.getSolutionPath).toHaveBeenCalledTimes(2);
});

test('hides the solution path before five accepted ideas', async () => {
  workflowAPI.getSolutionPath.mockResolvedValue({
    success: true,
    enabled: false,
    ownership: 'active',
    mode: 'aggregator',
    run_id: 'run-pre-five',
    acceptance_count: 4,
    steps: [],
  });

  render(
    <WorkflowPanel
      isRunning
      onOpenBoostSettings={vi.fn()}
      onOpenAssistantProof={vi.fn()}
      collapsed={false}
    />
  );

  await waitFor(() => expect(workflowAPI.getSolutionPath).toHaveBeenCalled());
  expect(screen.queryByRole('button', { name: /open current solution path/i })).not.toBeInTheDocument();
});

test('ignores an older overlapping solution-path request', async () => {
  let resolveFirst;
  workflowAPI.getSolutionPath
    .mockImplementationOnce(() => new Promise((resolve) => { resolveFirst = resolve; }))
    .mockResolvedValueOnce({
      success: true,
      enabled: true,
      ownership: 'active',
      mode: 'autonomous',
      run_id: 'new-run',
      lifecycle_generation: 2,
      acceptance_count: 5,
      revision: 2,
      steps: [{ step_id: 'new', title: 'New route', status: 'active' }],
    });

  const { rerender } = render(
    <WorkflowPanel
      isRunning={false}
      onOpenBoostSettings={vi.fn()}
      onOpenAssistantProof={vi.fn()}
      collapsed={false}
    />
  );
  rerender(
    <WorkflowPanel
      isRunning
      onOpenBoostSettings={vi.fn()}
      onOpenAssistantProof={vi.fn()}
      collapsed={false}
    />
  );

  expect(await screen.findByText(/1 steps · revision 2/i)).toBeInTheDocument();
  await act(async () => {
    resolveFirst({
      success: true,
      enabled: false,
      ownership: 'resumable',
      mode: 'aggregator',
      run_id: 'old-run',
      acceptance_count: 5,
      steps: [],
    });
  });
  expect(screen.getByText(/1 steps · revision 2/i)).toBeInTheDocument();
});


test('token count checks list measured models with an on/off control and a way to measure again', async () => {
  const { resetTokenCalibrationStoreForTests } = await import('../hooks/useTokenCalibration');
  resetTokenCalibrationStoreForTests();
  const user = userEvent.setup();
  const measured = {
    provider: 'claude_api',
    model: 'claude-opus-5-5',
    state: 'counts_more',
    samples: 12,
    samples_required: 10,
    ratio: 1.25,
    applied: true,
    context_windows: [{ configured: 1000000, effective: 800000 }],
  };
  const calibration = (overrides = {}) => ({
    success: true,
    adjust_enabled: true,
    samples_required: 10,
    minimum_sample_tokens: 8000,
    models: [measured],
    ...overrides,
  });
  workflowAPI.getTokenCalibration = vi.fn().mockResolvedValue(calibration());
  workflowAPI.setTokenCalibrationAdjustEnabled = vi.fn().mockResolvedValue(calibration({ adjust_enabled: false }));
  workflowAPI.resetTokenCalibration = vi.fn().mockResolvedValue(calibration({ models: [] }));

  try {
    render(
      <WorkflowPanel
        isRunning={false}
        onOpenBoostSettings={vi.fn()}
        onOpenAssistantProof={vi.fn()}
        collapsed={false}
      />
    );

    await user.click(await screen.findByRole('button', { name: /Token count checks \(1\)/ }));
    expect(screen.getByText(/counts about 25% more tokens.*MOTO fits prompts to 800,000 tokens/)).toBeInTheDocument();

    await user.click(screen.getByRole('checkbox', { name: /smaller context window/i }));
    expect(workflowAPI.setTokenCalibrationAdjustEnabled).toHaveBeenCalledWith(false);
    expect(await screen.findByText(/The adjustment is turned off/)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Discard token count measurements for claude-opus-5-5/ }));
    expect(workflowAPI.resetTokenCalibration).toHaveBeenCalledWith('claude_api', 'claude-opus-5-5');
    await waitFor(() => {
      expect(screen.queryByRole('button', { name: /Token count checks/ })).not.toBeInTheDocument();
    });
  } finally {
    delete workflowAPI.getTokenCalibration;
    delete workflowAPI.setTokenCalibrationAdjustEnabled;
    delete workflowAPI.resetTokenCalibration;
    resetTokenCalibrationStoreForTests();
  }
});

const directorStatus = (overrides = {}) => ({
  enabled: true,
  status: 'running',
  goal: 'Prove the conjecture.',
  episode: 2,
  sub_goal: 'Bound the error term first.',
  started_at: '2026-12-01T00:00:00+00:00',
  review_requested: false,
  stop_after_episode: false,
  waiting_until: null,
  last_decision: {
    decision: 'continue_session',
    progress_assessment: 'Two new lemmas were proved.',
  },
  solved: false,
  solved_at: null,
  ...overrides,
});

const renderPanel = (props = {}) => render(
  <WorkflowPanel
    isRunning={false}
    onOpenBoostSettings={vi.fn()}
    onOpenAssistantProof={vi.fn()}
    collapsed={false}
    {...props}
  />
);

test('Director card is hidden when the Director is off', async () => {
  renderPanel({ directorStatus: directorStatus({ enabled: false }) });
  await screen.findByText('Token Usage');
  expect(screen.queryByRole('region', { name: 'Autonomous Director' })).not.toBeInTheDocument();
});

test('Director card shows progress and sends control actions', async () => {
  const user = userEvent.setup();
  autonomousAPI.controlDirector.mockResolvedValue({
    director: directorStatus({ stop_after_episode: true }),
  });
  renderPanel({ directorStatus: directorStatus() });

  expect(await screen.findByRole('region', { name: 'Autonomous Director' })).toBeInTheDocument();
  expect(screen.getByText('Researching')).toBeInTheDocument();
  expect(screen.getByText('Episode 2')).toBeInTheDocument();
  expect(screen.getByText(/Current focus: Bound the error term first\./)).toBeInTheDocument();
  expect(screen.getByText(/continue the current session - Two new lemmas were proved\./)).toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: 'Stop after this episode' }));
  expect(autonomousAPI.controlDirector).toHaveBeenCalledWith('stop_after_episode');
  expect(await screen.findByRole('button', { name: 'Keep going' })).toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: 'Review now' }));
  expect(autonomousAPI.controlDirector).toHaveBeenCalledWith('review_now');
});

test('Director card shows a waiting countdown and control errors', async () => {
  const user = userEvent.setup();
  autonomousAPI.controlDirector.mockRejectedValue(new Error('Not directing'));
  renderPanel({
    directorStatus: directorStatus({
      status: 'waiting',
      waiting_until: new Date(Date.now() + 125000).toISOString(),
    }),
  });
  expect(await screen.findByRole('timer')).toHaveTextContent(/Next episode in 2m \d+s/);
  await user.click(screen.getByRole('button', { name: 'Review now' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Not directing');
});

test('solved Director card opens the solution', async () => {
  const user = userEvent.setup();
  const onOpenDirectorSolution = vi.fn();
  renderPanel({
    directorStatus: directorStatus({ status: 'solved', solved: true, solved_at: '2026-12-02T00:00:00+00:00' }),
    onOpenDirectorSolution,
  });
  expect(await screen.findByText('★ Goal solved')).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Review now' })).not.toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'View solution' }));
  expect(onOpenDirectorSolution).toHaveBeenCalled();
});

test('spend block shows today, pace, and saves a model price', async () => {
  const user = userEvent.setup();
  const snapshot = {
    success: true,
    tracking_since: '2026-12-01T00:00:00',
    total_cost_usd: 12.5,
    today: '2026-12-08',
    today_cost_usd: 3,
    daily_target_usd: 10,
    target_progress: 0.3,
    expected_by_now_usd: 2,
    unpriced_models: ['local-model'],
    models: [
      { model: 'local-model', input_tokens: 10, output_tokens: 5, price: null, cost_usd: null },
    ],
    recent_days: [],
  };
  spendAPI.getSpend.mockResolvedValue(snapshot);
  spendAPI.setSpendSettings.mockResolvedValue(snapshot);
  renderPanel();

  expect(await screen.findByText('$12.50')).toBeInTheDocument();
  expect(screen.getByText('$3.00')).toBeInTheDocument();
  expect(screen.getByText(/Ahead of pace \(expected \$2\.00 by now\)/)).toBeInTheDocument();
  expect(screen.getByText(/1 model has no price yet/)).toBeInTheDocument();
  expect(screen.getByText(/never stops a run/)).toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: /Prices and target/ }));
  await user.type(screen.getByLabelText('Input price per million tokens for local-model'), '1.5');
  await user.type(screen.getByLabelText('Output price per million tokens for local-model'), '6');
  await user.click(screen.getByRole('button', { name: 'Save' }));
  expect(spendAPI.setSpendSettings).toHaveBeenCalledWith({
    prices: { 'local-model': { input_per_million: 1.5, output_per_million: 6 } },
    daily_target_usd: 10,
    update_daily_target: false,
  });
  expect(await screen.findByText('Saved.')).toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: 'Reset counts' }));
  expect(spendAPI.resetSpend).not.toHaveBeenCalled();
  await user.click(screen.getByRole('button', { name: 'Yes, reset' }));
  expect(spendAPI.resetSpend).toHaveBeenCalled();
});
