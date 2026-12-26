import { describe, expect, test } from 'vitest';

import { buildScopedProviderActivity } from '../App';
import {
  appendUniqueActivityEvents,
  hasRecentActivityDuplicate,
} from '../utils/activityNormalization';
import {
  compactLiveActivityEvent,
  MAX_LIVE_ACTIVITY_EVENTS,
  selectModelOutputNormalizedActivity,
} from '../utils/liveActivityPersistence';

// A stored manual proof check retry row on an Autonomous source, as recovery returns it.
const retryNotification = (attempt) => ({
  id: `provider_retry_cooldown:corr-1:${attempt}`,
  notification_key: `provider_retry_cooldown:corr-1:${attempt}`,
  event_id: `provider_retry_cooldown:corr-1:${attempt}`,
  event_type: 'provider_retry_cooldown',
  created_at: `2026-11-19T18:0${attempt}:00Z`,
  provider: 'openrouter',
  provider_label: 'OpenRouter',
  role_id: 'autonomous_proof_candidate_list_validator_manual',
  model: 'vendor/test-model',
  reason: 'rate_limited',
  retry_attempt: attempt,
  retry_after_seconds: 2,
  workflow_mode: 'manual_proof_check',
  source_type: 'paper',
  source_id: 'session-a:paper-1',
  message: 'OpenRouter API call will retry after a 2-second cooldown.',
});

const filler = (index) => compactLiveActivityEvent({
  event: 'submission_accepted',
  timestamp: `2026-11-20T00:00:00Z`,
  data: { submission_id: `sub-${index}`, workflow_mode: 'autonomous' },
});

describe('provider activity recovery hydration', () => {
  test('routes a manual proof check row on an Autonomous source to the Autonomous feed', () => {
    const scoped = buildScopedProviderActivity(retryNotification(1));
    expect(scoped.feed).toBe('autonomous');
    expect(scoped.event.activityIdentity).toContain('provider_retry_cooldown:corr-1:1');
  });

  test('shows each Auto effort step-down of one call as its own row in the owning feed', () => {
    const route = '[Manual proof check · Proof discovery · claude-haiku-5-5 · Claude API]';
    const stepDown = (attempt, from, to) => ({
      event_id: `provider_retry_cooldown:auto-effort-step-down:call-1:${attempt}`,
      correlation_id: 'auto-effort-step-down:call-1',
      event_type: 'provider_retry_cooldown',
      provider: 'claude_api',
      role_id: 'autonomous_proof_identification_manual_brainstorm_run',
      model: 'claude-haiku-5-5',
      reason: 'reasoning_output_exhausted',
      retry_attempt: attempt,
      retry_after_seconds: 0,
      workflow_mode: 'manual_proof_check',
      source_type: 'brainstorm',
      source_id: 'topic_003',
      route_identity: route,
      message: `${route} claude-haiku-5-5 reached its output limit (128,000 tokens) while still thinking `
        + `at reasoning effort ${from} and wrote no answer. Auto reasoning effort is stepping down from `
        + `${from} to ${to} and sending the request again.`,
    });

    const first = buildScopedProviderActivity(stepDown(1, 'max', 'xhigh'));
    const second = buildScopedProviderActivity(stepDown(2, 'xhigh', 'high'));

    expect(first.feed).toBe('autonomous');
    expect(first.event.message).toBe(stepDown(1, 'max', 'xhigh').message);
    expect(first.event.message.split(route)).toHaveLength(2);
    expect(second.event.message).toContain('stepping down from xhigh to high');
    expect(appendUniqueActivityEvents([], [first.event, second.event], 10)).toHaveLength(2);
  });

  test('shows a reply cut off at a chosen effort as an output-limit row in the owning feed', () => {
    const message = 'claude-haiku-5-5 reached its output limit (128,000 tokens) while still thinking at '
      + "reasoning effort max and wrote no answer. This role's reasoning effort is set to a fixed level, "
      + 'so MOTO did not lower it. Choose a lower effort or Auto, or raise Max Output Tokens.';
    const scoped = buildScopedProviderActivity({
      event_id: 'model_output_contract_failed:abc',
      event_type: 'model_output_contract_failed',
      contract_stage: 'output_limit',
      role_id: 'autonomous_proof_identification_manual_brainstorm_run',
      workflow_mode: 'manual_proof_check',
      source_type: 'brainstorm',
      source_id: 'topic_003',
      message,
    });

    expect(scoped.feed).toBe('autonomous');
    expect(scoped.event.message).toBe(message);
  });

  test('a Wolfram Alpha row goes only to the feed that owns the workflow', () => {
    const row = (workflowMode) => buildScopedProviderActivity({
      event_id: 'wolfram_tool_used:agg_sub1_001:abc',
      event_type: 'wolfram_tool_used',
      role_id: 'aggregator_submitter_1',
      workflow_mode: workflowMode,
      message: 'Wolfram Alpha: the model checked 2 calculations for this answer.',
    });
    expect(row('aggregator').feed).toBe('aggregator');
    expect(row('autonomous').feed).toBe('autonomous');
    expect(row('aggregator').event.message).toBe('Wolfram Alpha: the model checked 2 calculations for this answer.');
    expect(selectModelOutputNormalizedActivity([row('aggregator').event])).toHaveLength(1);
  });

  test('a replayed row older than the recent window is not appended again', () => {
    const { event: original } = buildScopedProviderActivity(retryNotification(1));
    // The original row was persisted, then thousands of newer rows followed.
    const feed = [
      compactLiveActivityEvent(original),
      ...Array.from({ length: MAX_LIVE_ACTIVITY_EVENTS - 1 }, (_, index) => filler(index)),
    ];
    const replay = buildScopedProviderActivity(retryNotification(1)).event;

    // The recent-window check used for live rows misses it ...
    expect(hasRecentActivityDuplicate(feed, replay)).toBe(false);
    // ... but recovery hydration checks the whole feed.
    expect(appendUniqueActivityEvents(feed, [replay], MAX_LIVE_ACTIVITY_EVENTS)).toBe(feed);
  });

  test('appends only new rows, once each, in order, within the feed cap', () => {
    const feed = [filler(0), filler(1)];
    const second = buildScopedProviderActivity(retryNotification(2)).event;
    const third = buildScopedProviderActivity(retryNotification(3)).event;

    const next = appendUniqueActivityEvents(feed, [second, third, second], 3);

    expect(next.map((event) => event.activityIdentity)).toEqual([
      feed[1].activityIdentity,
      second.activityIdentity,
      third.activityIdentity,
    ]);
    expect(appendUniqueActivityEvents(next, [second, third], 3)).toBe(next);
  });
});
