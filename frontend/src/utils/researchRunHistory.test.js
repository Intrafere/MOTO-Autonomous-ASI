import { expect, test } from 'vitest';
import { buildResearchRunGroups } from './researchRunHistory';

const sessionsResponse = {
  current_session_id: 'current_2026-12-10_10-00',
  sessions: [
    { session_id: 'current_2026-12-10_10-00', user_prompt: 'Current goal', created_at: '2026-12-10T10:00:00Z' },
    { session_id: 'old_2026-12-01_10-00', user_prompt: 'Old goal', created_at: '2026-12-01T10:00:00Z' },
  ],
};

test('groups Stage 1 brainstorms per run, sorted oldest first, with counts', () => {
  const groups = buildResearchRunGroups({
    sessionsResponse,
    stage1Brainstorms: [
      { topic_id: 'b', session_id: 'old_2026-12-01_10-00', created_at: '2026-12-03T10:00:00Z' },
      { topic_id: 'a', session_id: 'old_2026-12-01_10-00', created_at: '2026-12-02T10:00:00Z' },
      { topic_id: 'c', session_id: 'current_2026-12-10_10-00', created_at: '2026-12-10T11:00:00Z' },
    ],
  });

  expect(groups.map((group) => group.sessionId)).toEqual(['current_2026-12-10_10-00', 'old_2026-12-01_10-00']);
  expect(groups[0].isCurrent).toBe(true);
  expect(groups[1].stage1Brainstorms.map((item) => item.topic_id)).toEqual(['a', 'b']);
  expect(groups[1].stage1BrainstormCount).toBe(2);
  expect(groups[1].stage2PaperCount).toBe(0);
});

test('brainstorm activity counts toward latest activity and seeds the run prompt', () => {
  const groups = buildResearchRunGroups({
    stage1Brainstorms: [
      { topic_id: 'x', session_id: 'early_2026-11-01_10-00', user_prompt: 'Early goal', created_at: '2026-11-01T10:00:00Z', last_activity: '2026-12-15T10:00:00Z' },
      { topic_id: 'y', session_id: 'later_goal_2026-12-05_10-00', created_at: '2026-12-05T10:00:00Z' },
    ],
  });

  expect(groups[0].sessionId).toBe('early_2026-11-01_10-00');
  expect(groups[0].userPrompt).toBe('Early goal');
  expect(groups[0].latestActivityAt).toBe(new Date('2026-12-15T10:00:00Z').getTime());
  expect(groups[1].userPrompt).toBe('Later goal');
});

test('callers without brainstorms keep empty Stage 1 fields', () => {
  const groups = buildResearchRunGroups({
    sessionsResponse,
    stage2Papers: [{ paper_id: 'paper_1', session_id: 'old_2026-12-01_10-00', created_at: '2026-12-02T10:00:00Z' }],
  });

  expect(groups).toHaveLength(1);
  expect(groups[0].stage1Brainstorms).toEqual([]);
  expect(groups[0].stage1BrainstormCount).toBe(0);
  expect(groups[0].stage2PaperCount).toBe(1);
});
