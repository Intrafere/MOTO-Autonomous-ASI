import { describe, expect, test } from 'vitest';
import {
  boundedActivityDetail,
  formatValidatorDecisionActivity,
  getActivityIdentity,
  hasRecentActivityDuplicate,
  normalizeActivityEvent,
  withProofModel,
} from './activityNormalization';
import { formatMasterProofMessage } from './activityStyles';

describe('shared activity normalization', () => {
  test('normalizes legacy names and additive assurance fields', () => {
    const event = normalizeActivityEvent({
      type: 'reject',
      timestamp: '2026-10-05T12:00:00Z',
      data: {
        submission_id: 'sub-1',
        reasoning: 'Missing a required argument.',
      },
    });

    expect(event.event).toBe('submission_rejected');
    expect(event.type).toBe('submission_rejected');
    expect(event.category).toBe('validation');
    expect(event.severity).toBe('error');
    expect(event.outcome).toBe('rejected');
    expect(event.validatorFeedback).toBe('Missing a required argument.');
    expect(event.activityIdentity).toContain('sub-1');
  });

  test('redacts and bounds validator and error details', () => {
    const detail = boundedActivityDetail(`api_key=secret ${'x'.repeat(1300)}`);
    expect(detail).not.toContain('secret');
    expect(detail.length).toBeLessThanOrEqual(1200);

    const event = normalizeActivityEvent({
      event: 'compiler_error',
      data: { error_summary: 'Authorization: Bearer abc.def' },
    });
    expect(event.errorDetail).toContain('[redacted]');
    expect(event.errorDetail).not.toContain('abc.def');
  });

  test('uses stable identifiers to dedupe replay but preserves distinct attempts', () => {
    const first = {
      event: 'compiler_rejection',
      data: { submission_id: 'sub-1', attempt: 1, reasoning: 'first' },
    };
    const replay = {
      event: 'compiler_rejection',
      data: { submission_id: 'sub-1', attempt: 1, reasoning: 'replayed wording' },
    };
    const nextAttempt = {
      event: 'compiler_rejection',
      data: { submission_id: 'sub-1', attempt: 2, reasoning: 'second' },
    };

    expect(getActivityIdentity(first)).toBe(getActivityIdentity(replay));
    expect(hasRecentActivityDuplicate([first], replay)).toBe(true);
    expect(hasRecentActivityDuplicate([first], nextAttempt)).toBe(false);
  });

  test('reads the identity already stored on feed rows instead of normalizing them again', () => {
    const candidate = normalizeActivityEvent({
      event: 'compiler_rejection',
      data: { submission_id: 'sub-1', attempt: 1 },
    });
    let reads = 0;
    const feedRow = {
      get activityIdentity() {
        reads += 1;
        return candidate.activityIdentity;
      },
    };
    const feed = Array.from({ length: 500 }, () => feedRow);

    expect(hasRecentActivityDuplicate(feed, candidate)).toBe(true);
    expect(reads).toBe(1);
  });

  test('does not collapse repeated lifecycle events that lack an instance identity', () => {
    const first = {
      event: 'phase_transition',
      timestamp: '2026-10-05T12:00:00Z',
      data: { workflow_mode: 'autonomous', from_phase: 'body', to_phase: 'conclusion' },
    };
    const later = {
      ...first,
      timestamp: '2026-10-05T13:00:00Z',
    };
    expect(getActivityIdentity(first)).not.toBe(getActivityIdentity(later));
    expect(hasRecentActivityDuplicate([first], later)).toBe(false);
  });

  test('keeps a secondary proof model attempt that repeats the primary attempt number', () => {
    const attempt = (data) => ({
      event: 'proof_attempt_started',
      data: { run_id: 'run-1', source_id: 'topic-1', theorem_id: 'thm-a', attempt: 1, ...data },
    });
    const primary = attempt({ competitor_index: 0 });
    const secondary = attempt({ competitor_index: 1 });
    expect(getActivityIdentity(primary)).toBe(getActivityIdentity(attempt({})));
    expect(hasRecentActivityDuplicate([primary], secondary)).toBe(false);
    expect(hasRecentActivityDuplicate([primary, secondary], attempt({ competitor_index: 1 }))).toBe(true);
    // The backend's own identity, when present, already separates the two models.
    const withIds = [primary, secondary].map((event, index) => ({
      ...event, data: { ...event.data, activity_id: `proof_attempt_started:${index}` },
    }));
    expect(hasRecentActivityDuplicate([withIds[0]], withIds[1])).toBe(false);
  });

  test('formats validator decisions identically and safely with absent feedback', () => {
    expect(formatValidatorDecisionActivity({
      type: 'compiler_rejection',
      data: { mode: 'construction', reasoning: 'Use an exact edit anchor.' },
    })).toBe(
      'Submission REJECTED (construction mode). Validator feedback: Use an exact edit anchor.',
    );

    expect(formatValidatorDecisionActivity({
      type: 'submission_accepted',
      data: {},
    }, { subject: 'Submission from Submitter 2', includeMode: false })).toBe(
      'Submission from Submitter 2 ACCEPTED.',
    );
  });

  test('prefers explicit normalized envelope fields over legacy inference', () => {
    const event = normalizeActivityEvent({
      type: 'compiler_rejection',
      data: {
        activity_outcome: 'error',
        activity_category: 'workflow',
        activity_feedback: 'Structured validator feedback.',
        activity_detail: 'Structured operational detail.',
        activity_workflow: 'compiler',
        activity_run_id: 'manual-run-1',
        activity_generation: 4,
        activity_source_type: 'paper',
        activity_source_id: 'paper-1',
        activity_role_id: 'comp_val_001',
        retry_attempt: 2,
      },
    });

    expect(event.outcome).toBe('error');
    expect(event.category).toBe('workflow');
    expect(event.validatorFeedback).toBe('Structured validator feedback.');
    expect(event.errorDetail).toBe('Structured operational detail.');
    expect(event.activityIdentity).toContain('manual-run-1');
    expect(event.activityIdentity).toContain('paper-1');
  });

  test.each(['failed', 'failure', 'invalid'])(
    'keeps explicit operational outcome %s out of semantic rejection',
    (activityOutcome) => {
      const event = normalizeActivityEvent({
        type: 'validator_call_failed',
        data: { activity_outcome: activityOutcome, activity_category: 'workflow' },
      });
      expect(event.outcome).toBe('error');
      expect(event.severity).toBe('error');
    },
  );

  test.each(['paused', 'retrying'])(
    'preserves explicit transitional outcome %s',
    (activityOutcome) => {
      expect(normalizeActivityEvent({
        type: 'provider_retry_cooldown',
        data: { activity_outcome: activityOutcome },
      }).outcome).toBe(activityOutcome);
    },
  );
});

describe('proof activity names its model', () => {
  test('every proof line in every feed shows the proof model once', () => {
    const data = { proof_label: 'A', proof_model: 'anthropic/claude-haiku-5', kind: 'attempt_started', message: 'Master proof obligation `x`: attempt 1 started.' };
    const event = normalizeActivityEvent({ type: 'master_proof_progress', message: formatMasterProofMessage(data), data });
    expect(event.message).toBe('Proof A [claude-haiku-5] - Master proof obligation `x`: attempt 1 started.');
    // Restored or re-normalized rows are not tagged twice.
    expect(normalizeActivityEvent(event).message).toBe(event.message);
  });

  test('lines without a proof label get the model in front', () => {
    expect(withProofModel('Brainstorm proof verified', { proof_model: 'm/solver' }, 'leanoj_brainstorm_proof_verified'))
      .toBe('[solver] Brainstorm proof verified');
  });

  test('validator decisions name the Validator model, not the proof model', () => {
    expect(withProofModel('Proof list approved.', { proof_model: 'p', validator_model: 'v/check' }, 'proof_candidate_list_review_accepted'))
      .toBe('[Validator: check] Proof list approved.');
  });

  test('lines that already name the model, or have none, stay unchanged', () => {
    expect(withProofModel('Proof A (primary proof model: m1) started', { proof_model: 'm1' }, 'proof_attempt_started'))
      .toBe('Proof A (primary proof model: m1) started');
    expect(withProofModel('Proof A started', {}, 'proof_attempt_started')).toBe('Proof A started');
  });
});
