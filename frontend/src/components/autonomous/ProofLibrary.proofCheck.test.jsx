import React from 'react';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, test, vi } from 'vitest';
import ProofLibrary from './ProofLibrary';
import { autonomousAPI, proofSearchAPI } from '../../services/api';
import { buildResearchRunGroups } from '../../utils/researchRunHistory';

const runtime = vi.hoisted(() => ({
  getSourceState: vi.fn(() => null),
  queueManualProofCheck: vi.fn(),
  stopProofRun: vi.fn(),
  manualCheckEnabled: true,
}));

vi.mock('../../services/api', () => ({
  autonomousAPI: {
    getProofLibrary: vi.fn(),
    getSessions: vi.fn(),
    getLibraryProof: vi.fn(),
  },
  syntheticLib4API: {},
  proofSearchAPI: {
    getOverview: vi.fn(),
    search: vi.fn(),
    getProof: vi.fn(),
  },
}));

vi.mock('../../hooks/useProofCheckRuntime', () => ({
  isProofRunBusy: (run) => Boolean(run && run.status === 'running'),
  useProofCheckRuntime: () => ({
    getSourceState: runtime.getSourceState,
    manualCheckEnabled: runtime.manualCheckEnabled,
    manualCheckReason: '',
    queueManualProofCheck: runtime.queueManualProofCheck,
    stopProofRun: runtime.stopProofRun,
  }),
}));

vi.mock('./ProofRunStatusControls', () => ({ default: () => null }));
vi.mock('./ProofCheckModeModal', () => ({
  default: ({ sourceTitle, sourceType, sourceId, onConfirm }) => (
    <div role="dialog" aria-label="proof check mode">
      <span>{`${sourceType}|${sourceId}|${sourceTitle}`}</span>
      <button type="button" onClick={() => onConfirm('one_round', {})}>Confirm proof check</button>
    </div>
  ),
}));

vi.mock('../../utils/researchRunHistory', () => ({
  buildResearchRunGroups: vi.fn(() => []),
  formatRunPromptPreview: vi.fn((value) => value || 'Unknown run'),
}));

const PROOF = {
  proof_id: 'proof_1',
  library_id: 'session-folder:proof_1',
  session_id: 'session-folder',
  run_id: 'run-key',
  theorem_name: 'Run.Theorem',
  theorem_statement: 'A statement.',
  novelty_tier: 'gold',
  novel: true,
  user_prompt: 'Prove things',
};

const BUTTON_NAME = /Try to prove with Lean 4 theorem prover/i;

beforeEach(() => {
  vi.clearAllMocks();
  runtime.manualCheckEnabled = true;
  runtime.getSourceState.mockReturnValue(null);
  runtime.queueManualProofCheck.mockResolvedValue({ proof_run_id: 'r1' });
  localStorage.clear();
  Element.prototype.scrollIntoView = vi.fn();
  autonomousAPI.getProofLibrary.mockResolvedValue({ proofs: [PROOF], counts: {} });
  autonomousAPI.getSessions.mockResolvedValue({ sessions: [] });
  proofSearchAPI.getOverview.mockResolvedValue({ total_records: 1, result_cap: 7, corpora: [] });
  buildResearchRunGroups.mockReturnValue([{ sessionId: 'run-key', userPrompt: 'Prove things' }]);
});

async function expandRun(user) {
  await user.click(await screen.findByRole('button', { name: /Expand proof run Prove things/i }));
}

test('autonomous run groups offer a proof check over the session and current category', async () => {
  const user = userEvent.setup();
  render(<ProofLibrary />);
  await expandRun(user);

  const button = screen.getByRole('button', { name: BUTTON_NAME });
  expect(button).toBeEnabled();
  expect(runtime.getSourceState).toHaveBeenCalledWith('proof_set', 'session-folder:novel', 'autonomous');

  await user.click(button);
  expect(screen.getByText('proof_set|session-folder:novel|Novel Proofs of Prove things')).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Confirm proof check' }));

  await waitFor(() => expect(runtime.queueManualProofCheck).toHaveBeenCalledWith({
    sourceType: 'proof_set',
    sourceId: 'session-folder:novel',
    scope: 'autonomous',
    runMode: 'one_round',
  }));
  expect(await screen.findByText(
    'Queued one-round proof check for Novel Proofs of Prove things.',
  )).toBeInTheDocument();
});

test('the proof-check source follows the selected novelty filter', async () => {
  const user = userEvent.setup();
  render(<ProofLibrary />);
  await user.click(await screen.findByRole('button', { name: 'Not Novel Proofs' }));
  await waitFor(() => expect(autonomousAPI.getProofLibrary).toHaveBeenLastCalledWith('not_novel', 'autonomous'));
  await expandRun(user);

  await user.click(screen.getByRole('button', { name: BUTTON_NAME }));
  expect(screen.getByText('proof_set|session-folder:not_novel|Not Novel Proofs of Prove things')).toBeInTheDocument();
});

test('the proof-check button is disabled while checks are unavailable or a run is busy', async () => {
  const user = userEvent.setup();
  runtime.manualCheckEnabled = false;
  const { unmount } = render(<ProofLibrary />);
  await expandRun(user);
  expect(screen.getByRole('button', { name: BUTTON_NAME })).toBeDisabled();
  unmount();

  runtime.manualCheckEnabled = true;
  runtime.getSourceState.mockReturnValue({ status: 'running', candidateCount: 2 });
  render(<ProofLibrary />);
  await expandRun(user);
  expect(screen.getByRole('button', { name: 'Proof Check Running (2)' })).toBeDisabled();
});

test('a failed queue request shows an error banner', async () => {
  const user = userEvent.setup();
  runtime.queueManualProofCheck.mockRejectedValue(new Error('No proofs in this collection'));
  render(<ProofLibrary />);
  await expandRun(user);
  await user.click(screen.getByRole('button', { name: BUTTON_NAME }));
  await user.click(screen.getByRole('button', { name: 'Confirm proof check' }));
  expect(await screen.findAllByText('Failed to queue proof check: No proofs in this collection')).not.toHaveLength(0);
});

test('manual-scope history offers no proof check', async () => {
  const user = userEvent.setup();
  render(<ProofLibrary proofScope="manual" />);
  await expandRun(user);
  expect(await screen.findByText('Run.Theorem')).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: BUTTON_NAME })).not.toBeInTheDocument();
});

test('a session split over several run groups offers its collection check once', async () => {
  const user = userEvent.setup();
  autonomousAPI.getProofLibrary.mockResolvedValue({
    proofs: [PROOF, { ...PROOF, proof_id: 'proof_2', library_id: 'session-folder:proof_2', run_id: 'other-run' }],
    counts: {},
  });
  buildResearchRunGroups.mockReturnValue([
    { sessionId: 'run-key', userPrompt: 'Prove things' },
    { sessionId: 'other-run', userPrompt: 'Other run' },
  ]);
  render(<ProofLibrary />);
  await expandRun(user);
  await user.click(await screen.findByRole('button', { name: /Expand proof run Other run/i }));

  expect(screen.getAllByRole('button', { name: BUTTON_NAME })).toHaveLength(1);
});
