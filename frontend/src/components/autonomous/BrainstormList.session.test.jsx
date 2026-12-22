import React from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, test, vi } from 'vitest';
import BrainstormList from './BrainstormList';
import { AutoTranslateContext } from '../../hooks/useAutoTranslate';
import { translationAPI } from '../../services/api';
import { captureDownloads } from '../../test/downloads';

const { listeners, runtime, modalProps } = vi.hoisted(() => ({
  listeners: new Map(),
  runtime: { getSourceState: null, queueManualProofCheck: null },
  modalProps: { current: null },
}));
vi.mock('../../services/websocket', () => ({ websocket: { on: vi.fn((name, callback) => { listeners.set(name, callback); return () => listeners.delete(name); }) } }));
vi.mock('../LatexRenderer', () => ({ default: ({ content, documentId }) => <div data-testid="renderer" data-document={documentId}>{content}</div> }));
vi.mock('../../hooks/useProofCheckRuntime', () => ({
  isProofRunBusy: () => false,
  useProofCheckRuntime: () => ({
    getSourceState: runtime.getSourceState,
    queueManualProofCheck: runtime.queueManualProofCheck,
    manualCheckEnabled: true,
    stopProofRun: vi.fn(),
  }),
}));
vi.mock('./ProofRunStatusControls', () => ({ default: () => null }));
vi.mock('./ProofCheckModeModal', () => ({
  default: (props) => {
    modalProps.current = props;
    return <button type="button" onClick={() => props.onConfirm('one_round')}>Confirm proof check</button>;
  },
}));

const SESSION = 'earlier_goal_2026-12-01_10-00';
const brainstorms = [{ topic_id: 'topic_001', topic_prompt: 'Topic one', status: 'complete', submission_count: 2 }];

function translationContext() {
  return {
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
}

function renderSession(api, sessionId = SESSION) {
  return render(
    <AutoTranslateContext.Provider value={translationContext()}>
      <BrainstormList brainstorms={brainstorms} api={api} onRefresh={vi.fn()} sessionId={sessionId} />
    </AutoTranslateContext.Provider>,
  );
}

beforeEach(() => {
  listeners.clear();
  modalProps.current = null;
  runtime.getSourceState = vi.fn(() => null);
  runtime.queueManualProofCheck = vi.fn().mockResolvedValue({});
  vi.spyOn(console, 'warn').mockImplementation(() => {});
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

test('an earlier session uses session-qualified translation and renderer identities', async () => {
  const register = vi.spyOn(translationAPI, 'registerDocuments').mockImplementation(async ({ documents }) => ({
    success: true,
    documents: documents.map((document) => ({ doc_key: document.docKey, doc_hash: 'h', language: 'es', status: 'pending', translated_units: 0, total_units: 1, parts: null })),
  }));
  const api = { getBrainstorm: vi.fn().mockResolvedValue({ content: 'Earlier idea' }) };
  renderSession(api);
  fireEvent.click(screen.getByText('Topic one'));
  await waitFor(() => expect(screen.getByTestId('renderer')).toHaveAttribute('data-document', `brainstorm:${SESSION}:topic_001`));
  await waitFor(() => expect(register).toHaveBeenCalled(), { timeout: 3000 });
  const keys = register.mock.calls.flatMap(([request]) => request.documents.map((document) => document.docKey));
  expect(keys).toContain(`brainstorm:${SESSION}:topic_001`);
  expect(keys).not.toContain('brainstorm:current:topic_001');
});

test('an earlier session checks proofs on its composite source id', async () => {
  const api = { getBrainstorm: vi.fn().mockResolvedValue({ content: 'x' }) };
  renderSession(api);
  expect(runtime.getSourceState).toHaveBeenCalledWith('brainstorm', `${SESSION}:topic_001`, 'autonomous');
  fireEvent.click(screen.getByRole('button', { name: 'Try to prove with Lean 4 theorem prover' }));
  expect(modalProps.current.sourceId).toBe(`${SESSION}:topic_001`);
  await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Confirm proof check' })); });
  expect(runtime.queueManualProofCheck).toHaveBeenCalledWith(expect.objectContaining({
    sourceType: 'brainstorm', sourceId: `${SESSION}:topic_001`, scope: 'autonomous', runMode: 'one_round',
  }));
});

test('an earlier session download is named for its session', async () => {
  vi.spyOn(translationAPI, 'registerDocuments').mockResolvedValue({ success: true, documents: [] });
  const saved = captureDownloads();
  const api = { getBrainstorm: vi.fn().mockResolvedValue({ content: 'Earlier idea' }) };
  renderSession(api);
  fireEvent.click(screen.getByText('Topic one'));
  await waitFor(() => expect(screen.getByTestId('renderer')).toHaveTextContent('Earlier idea'));
  fireEvent.click(screen.getByRole('button', { name: 'Download' }));
  const [file] = await saved();
  expect(file.filename).toBe(`${SESSION}_topic_001_brainstorm.txt`);
  expect(file.text).toContain('Earlier idea');
});

test('an earlier session deletes through the session-bound api', async () => {
  const api = { getBrainstorm: vi.fn(), deleteBrainstorm: vi.fn().mockResolvedValue({ success: true }) };
  renderSession(api);
  fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
  await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Delete' })); });
  expect(api.deleteBrainstorm).toHaveBeenCalledWith('topic_001');
});

test('an earlier session refreshes only for its own events', async () => {
  vi.spyOn(translationAPI, 'registerDocuments').mockResolvedValue({ success: true, documents: [] });
  const api = { getBrainstorm: vi.fn().mockResolvedValue({ content: 'Earlier idea' }) };
  renderSession(api);
  fireEvent.click(screen.getByText('Topic one'));
  await waitFor(() => expect(api.getBrainstorm).toHaveBeenCalledTimes(1));

  act(() => {
    listeners.get('brainstorm_submission_accepted')({ topic_id: 'topic_001' });
    listeners.get('novel_proof_discovered')({ source_type: 'brainstorm', source_id: 'topic_001' });
    listeners.get('novel_proof_discovered')({ source_type: 'brainstorm', source_id: 'other_session:topic_001' });
  });
  expect(api.getBrainstorm).toHaveBeenCalledTimes(1);

  act(() => { listeners.get('novel_proof_discovered')({ source_type: 'brainstorm', source_id: `${SESSION}:topic_001` }); });
  expect(api.getBrainstorm).toHaveBeenCalledTimes(2);
  act(() => { listeners.get('brainstorm_submission_accepted')({ topic_id: 'topic_001', session_id: SESSION }); });
  expect(api.getBrainstorm).toHaveBeenCalledTimes(3);
});

test('the current session keeps plain identities', async () => {
  const api = { getBrainstorm: vi.fn().mockResolvedValue({ content: 'Now' }) };
  renderSession(api, '');
  expect(runtime.getSourceState).toHaveBeenCalledWith('brainstorm', 'topic_001', 'autonomous');
  fireEvent.click(screen.getByText('Topic one'));
  await waitFor(() => expect(screen.getByTestId('renderer')).toHaveAttribute('data-document', 'brainstorm:topic_001'));
  act(() => { listeners.get('novel_proof_discovered')({ source_type: 'brainstorm', source_id: 'topic_001' }); });
  expect(api.getBrainstorm).toHaveBeenCalledTimes(2);
});
