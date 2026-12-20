import { describe, expect, test } from 'vitest';
import {
  proofRunSourceMatcher,
  selectSourceProofRun,
  splitSessionSourceId,
} from './useProofCheckRuntime';

const PLAIN_KEY = 'autonomous:brainstorm:topic_001';
const COMPOSITE_KEY = 'autonomous:brainstorm:S1:topic_001';

function run(id, extra = {}) {
  return {
    proof_run_id: id,
    status: 'running',
    lifecycle_generation: 1,
    ...extra,
  };
}

describe('splitSessionSourceId', () => {
  test('splits a session-qualified source ID at the first colon', () => {
    expect(splitSessionSourceId('S1:topic_001')).toEqual({ sessionId: 'S1', itemId: 'topic_001' });
    expect(splitSessionSourceId('sess_a:paper_001')).toEqual({ sessionId: 'sess_a', itemId: 'paper_001' });
  });

  test('returns null for plain or malformed IDs', () => {
    expect(splitSessionSourceId('topic_001')).toBeNull();
    expect(splitSessionSourceId(':topic_001')).toBeNull();
    expect(splitSessionSourceId('S1:')).toBeNull();
    expect(splitSessionSourceId('')).toBeNull();
    expect(splitSessionSourceId(null)).toBeNull();
    expect(splitSessionSourceId(undefined)).toBeNull();
  });
});

describe('proofRunSourceMatcher', () => {
  test('before the current session is known, a plain card claims no run that names a session', () => {
    const matches = proofRunSourceMatcher({
      scope: 'autonomous',
      sourceType: 'brainstorm',
      sourceId: 'topic_001',
      currentSessionId: '',
      currentSessionKnown: false,
    });
    expect(matches(run('old', { source_key: PLAIN_KEY, run_id: 'S1' }))).toBe(false);
    expect(matches(run('fresh', { source_key: PLAIN_KEY }))).toBe(true);
  });

  test('a plain current-session card ignores another session\'s run of the same topic ID', () => {
    const matches = proofRunSourceMatcher({
      scope: 'autonomous', sourceType: 'brainstorm', sourceId: 'topic_001', currentSessionId: 'S2',
    });
    expect(matches(run('a', { source_key: PLAIN_KEY, run_id: 'S1' }))).toBe(false);
    expect(matches(run('b', { source_key: PLAIN_KEY, run_id: 'S2' }))).toBe(true);
    expect(matches(run('c', { source_key: PLAIN_KEY }))).toBe(true);
    expect(matches(run('d', { source_key: 'autonomous:brainstorm:topic_002', run_id: 'S2' }))).toBe(false);
  });

  test('without a known current session a plain card does not filter by run_id', () => {
    const matches = proofRunSourceMatcher({
      scope: 'autonomous', sourceType: 'brainstorm', sourceId: 'topic_001',
    });
    expect(matches(run('a', { source_key: PLAIN_KEY, run_id: 'S1' }))).toBe(true);
    expect(matches(run('b', { source_key: PLAIN_KEY, run_id: 'S2' }))).toBe(true);
    expect(matches(run('c', { source_key: PLAIN_KEY }))).toBe(true);
  });

  test('a session-qualified card shows its composite runs and plain runs of that session', () => {
    const matches = proofRunSourceMatcher({
      scope: 'autonomous', sourceType: 'brainstorm', sourceId: 'S1:topic_001', currentSessionId: 'S2',
    });
    expect(matches(run('a', { source_key: COMPOSITE_KEY, run_id: 'S1' }))).toBe(true);
    expect(matches(run('b', { source_key: COMPOSITE_KEY }))).toBe(true);
    expect(matches(run('c', { source_key: PLAIN_KEY, run_id: 'S1' }))).toBe(true);
    expect(matches(run('d', { source_key: PLAIN_KEY, run_id: 'S2' }))).toBe(false);
    expect(matches(run('e', { source_key: PLAIN_KEY }))).toBe(false);
    expect(matches(run('f', { source_key: 'autonomous:paper:topic_001', run_id: 'S1' }))).toBe(false);
  });

  test('manual scope matches only the exact source key regardless of session', () => {
    const matches = proofRunSourceMatcher({
      scope: 'manual', sourceType: 'brainstorm', sourceId: 'topic_001', currentSessionId: 'S2',
    });
    expect(matches(run('a', { source_key: 'manual:brainstorm:topic_001', run_id: 'S1' }))).toBe(true);
    expect(matches(run('b', { source_key: 'manual:brainstorm:topic_001' }))).toBe(true);
    expect(matches(run('c', { source_key: PLAIN_KEY, run_id: 'S2' }))).toBe(false);
  });

  test('manual scope does not treat a colon in the source ID as a session qualifier', () => {
    const matches = proofRunSourceMatcher({
      scope: 'manual', sourceType: 'paper', sourceId: 'S1:paper_001', currentSessionId: 'S2',
    });
    expect(matches(run('a', { source_key: 'manual:paper:S1:paper_001' }))).toBe(true);
    expect(matches(run('b', { source_key: 'manual:paper:paper_001', run_id: 'S1' }))).toBe(false);
  });
});

describe('selectSourceProofRun with a matcher', () => {
  const runs = {
    old: run('old', {
      source_key: PLAIN_KEY, run_id: 'S1', lifecycle_generation: 2, updated_at: '2026-12-13T10:00:00Z',
    }),
    current: run('current', {
      source_key: PLAIN_KEY, run_id: 'S2', lifecycle_generation: 1, updated_at: '2026-12-13T09:00:00Z',
    }),
    composite: run('composite', {
      source_key: COMPOSITE_KEY, run_id: 'S1', lifecycle_generation: 1, updated_at: '2026-12-13T08:00:00Z',
    }),
  };

  test('a plain current-session card picks only the current session\'s run', () => {
    const matcher = proofRunSourceMatcher({
      scope: 'autonomous', sourceType: 'brainstorm', sourceId: 'topic_001', currentSessionId: 'S2',
    });
    expect(selectSourceProofRun(runs, matcher)?.proof_run_id).toBe('current');
  });

  test('a plain card with no newer-session run finds nothing', () => {
    const matcher = proofRunSourceMatcher({
      scope: 'autonomous', sourceType: 'brainstorm', sourceId: 'topic_001', currentSessionId: 'S3',
    });
    expect(selectSourceProofRun(runs, matcher)).toBeNull();
  });

  test('a session-qualified card sees both its composite run and its plain-ID run', () => {
    const matcher = proofRunSourceMatcher({
      scope: 'autonomous', sourceType: 'brainstorm', sourceId: 'S1:topic_001', currentSessionId: 'S2',
    });
    // Highest lifecycle generation wins between the two matching runs.
    expect(selectSourceProofRun(runs, matcher)?.proof_run_id).toBe('old');
    expect(selectSourceProofRun({ composite: runs.composite, current: runs.current }, matcher)?.proof_run_id)
      .toBe('composite');
  });

  test('a string source key keeps the exact-key behaviour', () => {
    expect(selectSourceProofRun(runs, COMPOSITE_KEY)?.proof_run_id).toBe('composite');
  });
});
