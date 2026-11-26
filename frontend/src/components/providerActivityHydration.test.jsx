import { describe, expect, test } from 'vitest';

import { buildScopedProviderActivity } from '../App';
import {
  appendUniqueActivityEvents,
  hasRecentActivityDuplicate,
} from '../utils/activityNormalization';
import { compactLiveActivityEvent, MAX_LIVE_ACTIVITY_EVENTS } from '../utils/liveActivityPersistence';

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
