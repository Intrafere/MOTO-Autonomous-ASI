import React from 'react';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, expect, test, vi } from 'vitest';
import Stage1BrainstormHistory from './Stage1BrainstormHistory';

const { listProps } = vi.hoisted(() => ({ listProps: [] }));

vi.mock('./BrainstormList', () => ({
  default: (props) => {
    listProps.push(props);
    return (
      <div data-testid={`list-${props.sessionId || 'current'}`}>
        {props.brainstorms.map((brainstorm) => (
          <button type="button" key={brainstorm.topic_id} onClick={props.onRefresh}>
            {brainstorm.topic_prompt}
          </button>
        ))}
      </div>
    );
  },
}));

const CURRENT = 'current_goal_2026-12-10_10-00';
const OLD = 'old_goal_2026-12-01_10-00';

function makeApi() {
  return {
    getBrainstormHistory: vi.fn().mockResolvedValue({
      success: true,
      total_count: 3,
      brainstorms: [
        { topic_id: 'topic_001', topic_prompt: 'Current topic', session_id: CURRENT, history_id: `${CURRENT}:topic_001`, user_prompt: 'Current goal', created_at: '2026-12-10T10:00:00Z' },
        { topic_id: 'topic_001', topic_prompt: 'Old topic alpha', session_id: OLD, history_id: `${OLD}:topic_001`, user_prompt: 'Old goal', created_at: '2026-12-01T10:00:00Z' },
        { topic_id: 'topic_002', topic_prompt: 'Old topic beta', session_id: 'legacy', history_id: 'legacy:topic_002', user_prompt: '', created_at: '2026-11-01T10:00:00Z' },
      ],
    }),
    getSessions: vi.fn().mockResolvedValue({
      current_session_id: CURRENT,
      sessions: [
        { session_id: CURRENT, user_prompt: 'Current goal', created_at: '2026-12-10T10:00:00Z', paper_count: 2 },
        { session_id: OLD, user_prompt: 'Old goal', created_at: '2026-12-01T10:00:00Z' },
      ],
    }),
    getBrainstorm: vi.fn(),
    deleteBrainstorm: vi.fn(),
    getHistoryPaper: vi.fn(),
    deleteHistoryPaper: vi.fn(),
    deleteAllPrunedPapers: vi.fn(),
    getHistoryPaperCritiques: vi.fn(),
    generateHistoryPaperCritique: vi.fn(),
  };
}

afterEach(() => {
  cleanup();
  listProps.length = 0;
});

function latestProps(sessionId) {
  return [...listProps].reverse().find((props) => props.sessionId === sessionId);
}

test('groups brainstorms per run, binding earlier runs to their session and the current run to none', async () => {
  const api = makeApi();
  render(<Stage1BrainstormHistory api={api} />);

  expect(await screen.findByText('Current topic')).toBeTruthy();
  expect(screen.getByText('3 Brainstorms')).toBeTruthy();
  expect(screen.getByText('3 Research Runs')).toBeTruthy();
  expect(screen.getByText('Current Run')).toBeTruthy();

  const current = latestProps('');
  expect(current.api).toBe(api);
  expect(current.brainstorms.map((item) => item.topic_prompt)).toEqual(['Current topic']);

  const old = latestProps(OLD);
  expect(old.brainstorms.map((item) => item.topic_prompt)).toEqual(['Old topic alpha']);
  old.api.getBrainstorm('topic_001');
  expect(api.getBrainstorm).toHaveBeenCalledWith('topic_001', OLD);

  const legacy = latestProps('legacy');
  legacy.api.deleteBrainstorm('topic_002');
  expect(api.deleteBrainstorm).toHaveBeenCalledWith('topic_002', 'legacy');
  expect(screen.getByText('Research Run: Legacy')).toBeTruthy();
});

test('search filters by topic prompt, research prompt, session id, and topic id', async () => {
  render(<Stage1BrainstormHistory api={makeApi()} />);
  await screen.findByText('Current topic');
  const search = screen.getByPlaceholderText('Search by topic, prompt, session, or topic ID...');

  fireEvent.change(search, { target: { value: 'beta' } });
  expect(screen.queryByText('Current topic')).toBeNull();
  expect(screen.getByText('Old topic beta')).toBeTruthy();

  fireEvent.change(search, { target: { value: 'old goal' } });
  expect(screen.getByText('Old topic alpha')).toBeTruthy();
  expect(screen.queryByText('Old topic beta')).toBeNull();

  fireEvent.change(search, { target: { value: 'legacy' } });
  expect(screen.getByText('Old topic beta')).toBeTruthy();
  expect(screen.queryByText('Old topic alpha')).toBeNull();

  fireEvent.change(search, { target: { value: 'topic_001' } });
  expect(screen.getByText('Current topic')).toBeTruthy();
  expect(screen.getByText('Old topic alpha')).toBeTruthy();
  expect(screen.queryByText('Old topic beta')).toBeNull();

  fireEvent.change(search, { target: { value: 'nothing matches' } });
  expect(screen.getByText('No Stage 1 history brainstorms found')).toBeTruthy();
});

test('refreshing any run reloads history and the live session views', async () => {
  const api = makeApi();
  const onCurrentSessionDataChanged = vi.fn().mockResolvedValue();
  render(<Stage1BrainstormHistory api={api} onCurrentSessionDataChanged={onCurrentSessionDataChanged} />);
  await screen.findByText('Current topic');

  fireEvent.click(within(screen.getByTestId(`list-${OLD}`)).getByText('Old topic alpha'));
  await vi.waitFor(() => expect(onCurrentSessionDataChanged).toHaveBeenCalledTimes(1));
  expect(api.getBrainstormHistory).toHaveBeenCalledTimes(2);

  fireEvent.click(within(screen.getByTestId('list-current')).getByText('Current topic'));
  await vi.waitFor(() => expect(onCurrentSessionDataChanged).toHaveBeenCalledTimes(2));
  expect(api.getBrainstormHistory).toHaveBeenCalledTimes(3);
});

test('shows a retryable error when the history cannot load', async () => {
  const api = makeApi();
  api.getBrainstormHistory.mockRejectedValueOnce(new Error('offline'));
  render(<Stage1BrainstormHistory api={api} />);

  expect(await screen.findByText('Error loading Stage 1 history: offline')).toBeTruthy();
  fireEvent.click(screen.getByText('Retry'));
  expect(await screen.findByText('Current topic')).toBeTruthy();
});
