import {
  ASSISTANT_PROOF_PACK_EVENTS,
  REJECTION_FEEDBACK_NOTICE,
  TENTH_REJECTION_FEEDBACK_NOTICE,
  buildAutonomousProofProviderPauseActivity,
  buildRejectionFeedbackNoticeActivity,
  formatAssistantProofPackEventMessage,
  formatAssistantProofPackMessage,
  formatContextOverflowActivityMessage,
  formatEmptyProofDiscoveryMessage,
  formatHungConnectionMessage,
  MASTER_PROOF_EXPANSION_EVENT,
  WOLFRAM_TOOL_USED_EVENT,
  formatWolframToolUsedMessage,
  formatMasterProofExpansionMessage,
  MODEL_OUTPUT_NORMALIZED_EVENT,
  formatModelOutputNormalizedMessage,
  formatMasterProofMessage,
  formatProofAttemptStartedMessage,
  formatProofModelLabel,
  formatProofName,
  masterProofCountNote,
  formatProofRunEventMessage,
  formatProofCheckCompleteText,
  isProofCheckErrorEvent,
  formatProviderRetryCooldownMessage,
  formatProviderUsageLimitActivityMessage,
  formatProviderUsageLimitResumedMessage,
  formatSolutionPathEventMessage,
  getActivityClass,
  getActivityIcon,
  getAssistantProofPackDuplicateKey,
  getProofActivityIdentity,
  getProofActivityScope,
  hasRecentProofActivityDuplicate,
  isProviderUsageLimitActive,
  shouldShowProviderUsageLimitPopup,
  shouldAddRejectionFeedbackNotice,
  withRouteIdentity,
} from './activityStyles';
import { formatMasterProofBadge, isMasterProof } from './proofPresentation';
import { DIRECTOR_EVENTS, formatDirectorEventMessage } from './activityStyles';

test('context overflow activity identifies the effective or configured model', () => {
  expect(formatContextOverflowActivityMessage({
    message: 'Research stopped.',
    configured_model: 'configured/model',
    configured_provider: 'openrouter',
  })).toBe('Research stopped. Configured route: configured/model via openrouter.');

  expect(formatContextOverflowActivityMessage({
    message: 'Research stopped.',
    configured_model: 'configured/model',
    effective_model: 'fallback/model',
    effective_provider: 'lm_studio',
  })).toBe(
    'Research stopped. Effective route: fallback/model via lm_studio. '
    + 'Configured route: configured/model.'
  );

  expect(formatContextOverflowActivityMessage({
    message: 'Proof formalization skipped.',
    configured_model: 'configured/model',
    configured_provider: 'openrouter',
  })).toBe('Proof formalization skipped. Configured route: configured/model via openrouter.');
});

test('context overflow activity states attempted and allowed token counts', () => {
  expect(formatContextOverflowActivityMessage({
    message: 'Research stopped.',
    required_tokens: 152340,
    available_tokens: 120000,
    context_window: 131072,
    output_reserve: 11072,
    configured_model: 'local/model',
    configured_provider: 'lm_studio',
  })).toBe(
    'Research stopped. Tried to inject about 152,340 tokens, but only 120,000 tokens of input fit '
    + '(model context window 131,072 tokens, 11,072 tokens reserved for output). '
    + 'Configured route: local/model via lm_studio.'
  );

  expect(formatContextOverflowActivityMessage({
    message: 'Proof stopped.',
    prompt_tokens: 50000,
    max_input_tokens: 30000,
  })).toBe('Proof stopped. Tried to inject about 50,000 tokens, but only 30,000 tokens of input fit.');

  expect(formatContextOverflowActivityMessage({
    message: 'Research stopped.',
    context_window: 32768,
  })).toBe('Research stopped. Model context window 32,768 tokens.');

  // A message that already states the counts is not repeated.
  expect(formatContextOverflowActivityMessage({
    message: 'Formalization deferred: requires 50,000 input tokens but the budget is 30,000.',
    prompt_tokens: 50000,
    max_input_tokens: 30000,
  })).toBe('Formalization deferred: requires 50,000 input tokens but the budget is 30,000.');
});

test('proof context overflow uses fatal activity styling without implying workflow stop', () => {
  expect(getActivityClass('proof_context_overflow')).toBe('activity-reject');
});

test('proof truncation recovery exhaustion uses its dedicated warning activity style', () => {
  expect(getActivityIcon('proof_truncation_recovery_exhausted')).toBe('⚠');
  expect(getActivityClass('proof_truncation_recovery_exhausted')).toBe('activity-reject');
});

test('master proof progress is styled by kind and names the proof and feedback', () => {
  expect(getActivityIcon('master_proof_progress')).toBe('M');
  expect(getActivityClass('master_proof_progress', { data: { kind: 'sorry_closed' } })).toBe('activity-success');
  expect(getActivityClass('master_proof_progress', { data: { kind: 'scaffold_change_rejected' } })).toBe('activity-reject');
  expect(getActivityClass('master_proof_progress', { data: { kind: 'attempt_started' } })).toBe('activity-info');
  expect(formatMasterProofMessage({
    proof_label: 'B',
    kind: 'attempt_failed',
    message: 'Master proof obligation `step`: attempt 2 of 15 failed.',
    lean_was_run: false,
    error_summary: 'SUBMISSION REJECTED: statement changed.',
  })).toBe('Proof B - Master proof obligation `step`: attempt 2 of 15 failed. Lean 4 was not run. Feedback: SUBMISSION REJECTED: statement changed.');
  expect(formatMasterProofMessage({
    kind: 'scaffold_change_rejected',
    message: 'Validator rejected the scaffold change proposed for `step`.',
    validator_feedback: 'No gain.',
  })).toBe('Proof - Validator rejected the scaffold change proposed for `step`. Validator feedback: No gain.');
});

test('proof attempt lines name the proof model when proof model competition is on', () => {
  const base = { proof_label: 'B', theorem_statement: 'Target T' };
  // Without competition nothing changes.
  expect(formatProofModelLabel(base)).toBe('');
  expect(formatProofName(base)).toBe('Proof B');
  expect(formatProofAttemptStartedMessage({ ...base, attempt: 2, message: 'B, Attempt 2 started' }))
    .toBe('B, Attempt 2 started Target: Target T');

  const primary = { ...base, competitor_index: 0, competitor_model: 'grok-4.7' };
  const secondary = { ...base, competitor_index: 1, competitor_model: 'claude-haiku-5-5' };
  expect(formatProofName(primary)).toBe('Proof B (primary proof model: grok-4.7)');
  expect(formatProofName({ ...base, competitor_index: 2 })).toBe('Proof B (secondary proof model 2)');
  expect(formatProofAttemptStartedMessage({ ...primary, attempt: 1, message: 'B, Attempt 1 started' }))
    .toBe('B, Attempt 1 started (primary proof model: grok-4.7). Target: Target T');
  // The secondary's first attempt is the hand-off; later ones only name the model.
  expect(formatProofAttemptStartedMessage({ ...secondary, attempt: 1, message: 'B, Attempt 1 started' }))
    .toBe('B, Attempt 1 started (secondary proof model 1: claude-haiku-5-5). It takes over after the primary proof model used all its attempts. Target: Target T');
  expect(formatProofAttemptStartedMessage({ ...secondary, attempt: 2, message: 'B, Attempt 2 started after truncation using compact same model.' }))
    .toBe('B, Attempt 2 started after truncation using compact same model (secondary proof model 1: claude-haiku-5-5). Target: Target T');
  // Compiler rigor attempts carry no backend message.
  expect(formatProofAttemptStartedMessage({ ...secondary, proof_label: 'A', attempt: 3 }))
    .toBe('Proof A (secondary proof model 1: claude-haiku-5-5), Attempt 3 started: Target T');
});

test('proof candidate-list Validator events have visible activity styles', () => {
  expect(getActivityIcon('proof_candidate_list_review_started')).toBe('?');
  expect(getActivityIcon('proof_candidate_list_review_accepted')).toBe('✓');
  expect(getActivityIcon('proof_candidate_list_review_rejected')).toBe('×');
  expect(getActivityIcon('proof_candidate_list_review_interrupted')).toBe('!');
  expect(getActivityIcon('proof_candidate_list_regeneration_started')).toBe('↻');
  expect(getActivityClass('proof_candidate_list_review_accepted')).toBe('activity-success');
  expect(getActivityClass('proof_candidate_list_review_rejected')).toBe('activity-reject');
  expect(getActivityClass('proof_candidate_list_review_interrupted')).toBe('activity-reject');
});

test('proof novelty assessment start is visible as in-progress activity', () => {
  expect(getActivityIcon('proof_novelty_assessment_started')).toBe('?');
  expect(getActivityClass('proof_novelty_assessment_started')).toBe('activity-info');
});

test('candidate-list activity identity preserves each attempt and deduplicates replay only', () => {
  const base = {
    scope: 'manual',
    proof_run_id: 'proof-run-1',
    lifecycle_generation: 2,
    proof_round_index: 1,
  };
  const first = {
    ...base,
    list_attempt: 1,
    list_fingerprint: 'list-a',
    manual_event_id: 'event-1',
  };
  const second = {
    ...base,
    list_attempt: 2,
    list_fingerprint: 'list-b',
    manual_event_id: 'event-2',
  };

  expect(getProofActivityIdentity('proof_candidate_list_review_rejected', first))
    .not.toBe(getProofActivityIdentity('proof_candidate_list_review_rejected', second));
  expect(hasRecentProofActivityDuplicate(
    [{ event: 'proof_candidate_list_review_rejected', data: first }],
    'proof_candidate_list_review_rejected',
    first,
  )).toBe(true);
  expect(hasRecentProofActivityDuplicate(
    [{ event: 'proof_candidate_list_review_rejected', data: first }],
    'proof_candidate_list_review_rejected',
    second,
  )).toBe(false);
});

test('formats durable provider cooldown and confirmed resume activity', () => {
  const resetAt = 1_800_000_000;
  const fallbackMessage = formatProviderUsageLimitActivityMessage({
    provider_label: 'Sakana Fugu',
    role_id: 'proof_formalization',
    reason: 'usage_limit_reached',
    cooldown_until: resetAt,
    fallback_model: 'local-proof-model',
  });
  expect(fallbackMessage).toContain('Using LM Studio fallback (local-proof-model)');
  expect(fallbackMessage).toContain('Reset time:');

  const waitingMessage = formatProviderUsageLimitActivityMessage({
    provider_label: 'Sakana Fugu',
    role_id: 'proof_formalization',
    reason: 'usage_limit_reached',
    cooldown_until: resetAt,
  });
  expect(waitingMessage).toContain('waiting for the provider cooldown to end');
  expect(formatProviderUsageLimitResumedMessage({
    provider_label: 'Sakana Fugu',
    role_id: 'proof_formalization',
  })).toBe(
    'Sakana Fugu usage limit ended for proof_formalization; provider work resumed.'
  );
  expect(getActivityIcon('provider_usage_limit_resumed')).toBe('▶');
  expect(getActivityClass('provider_usage_limit_resumed')).toBe('activity-success');
});

test('formats additive provider retry cooldown activity', () => {
  expect(formatProviderRetryCooldownMessage({
    provider_label: 'OpenRouter',
    retry_after_seconds: 60,
    retry_attempt: 2,
  })).toBe('OpenRouter API call will retry after a 60-second cooldown (retry 2).');
  expect(getActivityIcon('provider_retry_cooldown')).toBe('↺');
  expect(getActivityClass('provider_retry_cooldown')).toBe('activity-warning');
});

test('formats provider error detail with retry cooldown and preserves legacy fallback', () => {
  expect(formatProviderRetryCooldownMessage({
    provider_label: 'OpenRouter',
    retry_after_seconds: 60,
    retry_attempt: 1,
    reason: 'http_error',
    error_summary: 'HTTP 503 upstream unavailable.',
  })).toBe(
    'OpenRouter server-side error: HTTP 503 upstream unavailable. '
    + 'OpenRouter API call will retry after a 60-second cooldown (retry 1).'
  );
  expect(formatProviderRetryCooldownMessage({
    provider_label: 'OpenAI Codex',
    retry_after_seconds: 2,
    retry_attempt: 1,
    reason: 'connection_error',
    error_summary: '[RemoteProtocolError] incomplete chunked read',
  })).toContain('OpenAI Codex connection error: [RemoteProtocolError] incomplete chunked read.');
  expect(formatProviderRetryCooldownMessage({
    provider_label: 'OpenRouter',
    retry_after_seconds: 60,
    retry_attempt: 2,
  })).toBe('OpenRouter API call will retry after a 60-second cooldown (retry 2).');
  expect(formatProviderRetryCooldownMessage({
    provider_label: 'LM Studio',
    retry_after_seconds: 3,
    retry_attempt: 3,
    activity_detail: 'Embedding endpoint temporarily unavailable.',
  })).toContain('Embedding endpoint temporarily unavailable.');
});

test('shows usage-limit popup only for an active waiting cooldown', () => {
  const now = 1_700_000_000_000;
  const active = {
    reason: 'usage_limit_reached',
    cooldown_until: (now + 60_000) / 1000,
  };
  expect(isProviderUsageLimitActive(active, now)).toBe(true);
  expect(shouldShowProviderUsageLimitPopup(active, now)).toBe(true);
  expect(shouldShowProviderUsageLimitPopup({
    ...active,
    fallback_model: 'local-model',
  }, now)).toBe(false);
  expect(isProviderUsageLimitActive({
    ...active,
    cooldown_until: (now - 1) / 1000,
  }, now)).toBe(false);
  expect(shouldShowProviderUsageLimitPopup({
    ...active,
    cooldown_until: (now - 1) / 1000,
  }, now)).toBe(false);
});

test('formats proof-run lifecycle activity and source-specific state', () => {
  expect(formatProofRunEventMessage('proof_run_repair_required', {}))
    .toContain('start a new proof loop');
  expect(formatProofRunEventMessage('proof_run_terminal', {
    terminal_reason: 'repair_required',
    last_error_summary: 'Prompt exceeds the loaded LM Studio context window.',
  })).toBe('Proof run ended: Prompt exceeds the loaded LM Studio context window.');
  expect(formatProofRunEventMessage('proof_run_terminal', {
    terminal_reason: 'repair_required',
  })).toBe('Proof run ended: repair_required');
  expect(formatProofRunEventMessage('proof_run_provider_paused', {}))
    .toBe('Proof run paused for provider credits.');
  expect(getActivityClass('proof_run_repair_required')).toBe('activity-warning');
});

test('formats detailed continuous round activity with no-discovery progress', () => {
  expect(formatEmptyProofDiscoveryMessage()).toBe(
    'Proof discovery: the model searched for useful novel proof candidates and found none, '
    + 'so no Lean proof attempts were needed.'
  );
  expect(formatProofRunEventMessage('proof_run_round_started', {
    run_mode: 'loop_with_pruning',
    current_round: 1,
  })).toContain('Proof discovery will identify prompt-relevant candidates');
  expect(formatProofRunEventMessage('proof_run_round_complete', {
    run_mode: 'loop_with_pruning',
    current_round: 1,
    candidate_count: 0,
    consecutive_no_discovery_rounds: 1,
    no_discovery_round_limit: 10,
    next_round_automatic: true,
  })).toBe(
    'Round 1 complete. Discovery: the model searched for useful novel proof candidates and found none, '
    + 'so no Lean proof attempts were needed. No candidates found; 1/10 consecutive no-discovery rounds. '
    + 'The next round will start automatically; the loop continues until you press Stop or '
    + '10 consecutive rounds find no candidates.'
  );
  expect(formatProofRunEventMessage('proof_run_round_complete', {
    run_mode: 'loop_with_pruning',
    current_round: 2,
    candidate_count: 2,
    next_round_automatic: true,
  })).toContain('Discovery found 2 candidates for this round');
  expect(formatProofRunEventMessage('proof_run_terminal', {
    terminal_reason: 'consecutive_no_discovery_limit',
    no_discovery_round_limit: 10,
  })).toContain('completed after 10 consecutive rounds');
});

test('errored proof rounds and checks never read as completed or continuing', () => {
  const errored = {
    run_mode: 'loop_with_pruning',
    current_round: 1,
    candidate_count: null,
    round_outcome: 'error',
    next_round_automatic: false,
  };
  const fatal = { current_round: 2, candidate_count: null, round_outcome: 'fatal_stop' };
  // Older saved records carry no outcome and a stale continuation flag.
  const legacy = {
    run_mode: 'loop_with_pruning',
    current_round: 1,
    candidate_count: null,
    no_discovery_round_limit: 10,
    next_round_automatic: true,
  };
  const messages = [errored, fatal, legacy].map((data) => (
    formatProofRunEventMessage('proof_run_round_complete', data)
  ));
  messages.forEach((message) => {
    expect(message).not.toContain('found none');
    expect(message).not.toContain('will start automatically');
  });
  expect(messages[0]).toBe(
    'Round 1 stopped on an error before proof discovery finished, so no next round will start. '
    + 'The error checkpoint is kept.'
  );
  expect(messages[1]).toContain('Round 2 stopped before finishing');
  expect(messages[2]).toBe('Round 1 ended without a usable proof discovery result.');

  const checkError = {
    verified_count: 0,
    novel_count: 0,
    total_candidates: 0,
    had_error: true,
    message: 'Proof verification encountered an error: Expecting property name enclosed in double quotes',
  };
  expect(formatProofCheckCompleteText(checkError, {
    label: 'Proof round 1',
    detail: checkError.message,
    includeTotal: true,
  })).toBe('Proof round 1 stopped on an error: Expecting property name enclosed in double quotes');
  const legacyCheckError = { ...checkError, had_error: undefined };
  expect(isProofCheckErrorEvent(legacyCheckError)).toBe(true);
  expect(formatProofCheckCompleteText({ ...checkError, verified_count: 2, novel_count: 1 }, {
    detail: 'formalization error: boom',
  })).toBe('Proof check stopped on an error after 2 verified, 1 novel: formalization error: boom');
  expect(formatProofCheckCompleteText({ verified_count: 1, novel_count: 0 }, {
    label: 'Proof round 3',
  })).toBe('Proof round 3 complete: 1 verified, 0 novel');

  expect(getActivityIcon('proof_check_complete', { data: checkError })).toBe('!');
  expect(getActivityClass('proof_check_complete', { data: checkError })).toBe('activity-warning');
  expect(getActivityIcon('proof_check_complete', { data: { verified_count: 1 } })).toBe('✓');
  expect(getActivityIcon('proof_run_round_complete', { data: errored })).toBe('!');
  expect(getActivityClass('proof_run_round_complete', { data: errored })).toBe('activity-warning');
  expect(getActivityClass('proof_run_round_complete', { data: { candidate_count: 0 } })).toBe('activity-info');
});

test('dedupes proof activity by notification or run identity while preserving scope', () => {
  const autonomous = {
    run_id: 'run-1',
    proof_scope: 'autonomous',
    lifecycle_generation: 2,
  };
  const manual = {
    ...autonomous,
    proof_scope: 'manual',
  };
  expect(getProofActivityScope(autonomous)).toBe('autonomous');
  expect(getProofActivityScope(manual)).toBe('manual');
  expect(getProofActivityIdentity('proof_run_round_started', autonomous))
    .not.toBe(getProofActivityIdentity('proof_run_round_started', manual));
  expect(hasRecentProofActivityDuplicate([
    { event: 'proof_run_round_started', data: autonomous },
  ], 'proof_run_round_started', autonomous)).toBe(true);
  expect(hasRecentProofActivityDuplicate([
    { event: 'proof_run_round_started', data: autonomous },
  ], 'proof_run_round_started', manual)).toBe(false);
  expect(hasRecentProofActivityDuplicate([
    {
      event: 'proof_run_round_started',
      data: { ...autonomous, round_index: 1 },
    },
  ], 'proof_run_round_started', { ...autonomous, round_index: 2 })).toBe(false);
  expect(hasRecentProofActivityDuplicate([
    {
      event: 'proof_run_round_started',
      data: { ...autonomous, round_index: 2 },
    },
  ], 'proof_run_round_started', { ...autonomous, round_index: 2 })).toBe(true);
  expect(getProofActivityIdentity('proof_run_failed', {
    notification_key: 'proof-run:failed:1',
  })).toBe('proof-notification:proof-run:failed:1');
});

test('styles and formats every solution-path lifecycle event', () => {
  const expectations = {
    solution_path_proposal_queued: ['+', 'activity-info'],
    solution_path_proposal_reviewing: ['◎', 'activity-info'],
    solution_path_updated: ['✓', 'activity-success'],
    solution_path_proposal_rejected: ['✗', 'activity-reject'],
    solution_path_proposal_retry_queued: ['↺', 'activity-warning'],
    solution_path_proposal_user_repair_required: ['⚠', 'activity-warning'],
    solution_path_proposal_resumed: ['▶', 'activity-info'],
  };

  Object.entries(expectations).forEach(([event, [icon, activityClass]]) => {
    expect(getActivityIcon(event)).toBe(icon);
    expect(getActivityClass(event)).toBe(activityClass);
    expect(formatSolutionPathEventMessage(event, {})).not.toBe('Solution path changed.');
  });
  expect(formatSolutionPathEventMessage('solution_path_proposal_queued', {
    queued_proposals: 2,
  })).toContain('(2 queued)');
  expect(formatSolutionPathEventMessage('solution_path_updated', {
    message: 'Engine supplied message.',
  })).toBe('Engine supplied message.');
});

test('formats clean empty Assistant proof pack as info instead of warning', () => {
  const message = formatAssistantProofPackMessage({
    result_count: 0,
    max_result_count: 7,
    candidate_count: 64,
    local_result_count: 0,
    syntheticlib4_result_count: 0,
    target_kind: 'brainstorm_context',
    workflow_phase: 'brainstorm',
    assistant_role_id: 'autonomous_assistant',
    assistant_model_id: 'openai/gpt-oss-20b',
    warnings: [],
  });

  expect(message).toBe(
    'Assistant memory found no useful proofs for brainstorm context during brainstorm via Assistant (openai/gpt-oss-20b): used 0 local and 0 SyntheticLib4'
  );
  expect(message).not.toContain('warning');
});

test('keeps incidental Assistant pack warnings out of valid zero-selection activity', () => {
  const message = formatAssistantProofPackMessage({
    result_count: 0,
    max_result_count: 7,
    candidate_count: 64,
    local_result_count: 0,
    syntheticlib4_result_count: 0,
    target_kind: 'brainstorm_context',
    workflow_phase: 'brainstorm',
    assistant_role_id: 'autonomous_assistant',
    assistant_model_id: 'openai/gpt-oss-20b',
    warnings: ['Assistant LLM selection failed: provider unavailable'],
  });

  expect(message).toBe(
    'Assistant memory found no useful proofs for brainstorm context during brainstorm via Assistant (openai/gpt-oss-20b): used 0 local and 0 SyntheticLib4'
  );
  expect(message).not.toContain('warning');
});

test('keeps incidental Assistant pack warnings out of successful selection activity', () => {
  const message = formatAssistantProofPackMessage({
    result_count: 2,
    max_result_count: 7,
    local_result_count: 2,
    syntheticlib4_result_count: 0,
    target_kind: 'brainstorm_context',
    workflow_phase: 'brainstorm',
    assistant_role_id: 'autonomous_assistant',
    assistant_model_id: 'openai/gpt-oss-20b',
    warnings: ['semantic lane query failed.'],
  });

  expect(message).toBe(
    'Assistant memory returned 2/7 proofs for brainstorm context during brainstorm via Assistant (openai/gpt-oss-20b): used 2 local and 0 SyntheticLib4'
  );
  expect(message).not.toContain('warning');
});

test('formats Assistant model-output failure as an error activity', () => {
  const data = {
    candidate_count: 64,
    shortlist_count: 20,
    target_kind: 'brainstorm_context',
    workflow_phase: 'brainstorm',
    assistant_role_id: 'autonomous_assistant',
    assistant_model_id: 'google/gemma-4-26b-a4b',
    reason: 'assistant_llm_selection_failed',
    error_message: 'No JSON found in response',
  };

  expect(formatAssistantProofPackEventMessage('assistant_proof_pack_failed', data)).toBe(
    'Assistant memory model call failed for brainstorm context during brainstorm via Assistant (google/gemma-4-26b-a4b): No JSON found in response'
  );
  expect(getActivityClass('assistant_proof_pack_failed')).toBe('activity-reject');
});

test('formats federated Assistant lane counts without exposing proof content', () => {
  const message = formatAssistantProofPackEventMessage('assistant_proof_pack_updated', {
    result_count: 5,
    max_result_count: 7,
    candidate_count: 32,
    shortlist_count: 21,
    target_kind: 'paper',
    local_result_count: 4,
    syntheticlib4_result_count: 1,
    retrieval_observability: {
      raw_by_lane: {
        local: { total: 40 },
        duplicate_neighborhood: { total: 12 },
        syntheticlib4: { total: 8 },
      },
      deduped_distinct: {
        total: 48,
        by_corpus: { moto: 40, syntheticlib4: 8 },
      },
      fused_cap_64: { total: 32 },
      shortlist_21: { total: 21 },
      final_selected: {
        total: 5,
        by_corpus: { moto: 4, syntheticlib4: 1 },
      },
      matching_runs_examined: 9,
      matching_occurrences_examined: 60,
    },
  });

  expect(message).toContain('reviewed 40 local and 8 SyntheticLib4');
  expect(message).toContain('used 4 local and 1 SyntheticLib4');
  expect(message).not.toContain('64 candidates');
});

test('adds rejection feedback notice on first and tenth consecutive rejection only', () => {
  expect(shouldAddRejectionFeedbackNotice({ total_rejections: 1 })).toBe(true);
  expect(shouldAddRejectionFeedbackNotice({ total_rejections: 7, consecutive_rejections: 10 })).toBe(true);
  expect(shouldAddRejectionFeedbackNotice({ total_rejections: 7, consecutive_rejections: 2 })).toBe(false);
  expect(shouldAddRejectionFeedbackNotice({ total_rejections: 1 }, null, { first: true })).toBe(false);
  expect(shouldAddRejectionFeedbackNotice({}, 10, { tenth: true })).toBe(false);
});

test('builds first and tenth rejection notices with accurate wording', () => {
  const firstActivity = buildRejectionFeedbackNoticeActivity('2026-06-21T19:27:19.000Z', {
    total_rejections: 1,
    consecutive_rejections: 1,
  });

  expect(firstActivity.event).toBe('rejection_feedback_notice');
  expect(firstActivity.message).toBe(REJECTION_FEEDBACK_NOTICE);
  expect(firstActivity.message).toContain('feedback was provided');
  expect(firstActivity.message).toContain('rejection streaks can be expected on difficult problems');
  expect(firstActivity.message).not.toMatch(/\b10\b|\bten(?:th)?\b/i);
  expect(firstActivity.timestamp).toBe('2026-06-21T19:27:19.001Z');
  expect(firstActivity.data.total_rejections).toBe(1);

  const tenthActivity = buildRejectionFeedbackNoticeActivity('2026-06-21T19:27:19.000Z', {
    total_rejections: 14,
    consecutive_rejections: 10,
  });
  expect(tenthActivity.message).toBe(TENTH_REJECTION_FEEDBACK_NOTICE);
  expect(tenthActivity.message).toContain('feedback was provided');
  expect(tenthActivity.message).toContain('rejection streaks can be expected on difficult problems');
  expect(tenthActivity.message).toContain('tenth consecutive rejection');
});

test('does not treat Assistant skip or cooldown events as displayable live activity', () => {
  expect(ASSISTANT_PROOF_PACK_EVENTS.has('assistant_proof_memory_unavailable')).toBe(false);
  expect(ASSISTANT_PROOF_PACK_EVENTS.has('assistant_proof_memory_cooldown')).toBe(false);
  expect(ASSISTANT_PROOF_PACK_EVENTS.has('assistant_proof_memory_shutdown')).toBe(false);
  expect(ASSISTANT_PROOF_PACK_EVENTS.has('assistant_proof_pack_failed')).toBe(true);
  expect(getAssistantProofPackDuplicateKey('assistant_proof_memory_cooldown', {
    target_hash: 'target',
    cooldown_kind: 'zero_useful',
  })).toBe('');
});

test('keeps distinct Assistant failure details out of duplicate suppression', () => {
  const base = {
    target_hash: 'target-1',
    workflow_mode: 'autonomous',
    target_kind: 'brainstorm_context',
    workflow_phase: 'brainstorm',
    source_type: 'brainstorm',
    source_id: 'topic_1',
    reason: 'assistant_llm_selection_failed',
  };

  expect(getAssistantProofPackDuplicateKey('assistant_proof_pack_failed', {
    ...base,
    error_message: 'No JSON found in response',
  })).not.toBe(getAssistantProofPackDuplicateKey('assistant_proof_pack_failed', {
    ...base,
    error_message: 'Response exceeded context window',
  }));
});

test('distinguishes autonomous proof transient provider pauses from credit pauses', () => {
  const transient = buildAutonomousProofProviderPauseActivity({
    reason: 'transient_provider_error',
    message: 'OpenRouter gateway timeout',
  });
  expect(transient.isCreditPause).toBe(false);
  expect(transient.message).toContain('will retry automatically');
  expect(transient.message).not.toContain('credits are reset');

  const credit = buildAutonomousProofProviderPauseActivity({
    reason: 'openrouter_credit_exhaustion',
    message: 'credits exhausted',
  });
  expect(credit.isCreditPause).toBe(true);
  expect(credit.message).toContain('credits are reset');
});

describe('provider route identity', () => {
  const ROUTE_IDENTITY = '[Autonomous · Submitter 2 · vendor/test-free:free via OpenRouter · host auto → TestHost]';
  const routeData = {
    workflow_mode: 'autonomous',
    role_id: 'aggregator_submitter_2',
    role_label: 'Submitter 2',
    model: 'vendor/test-free:free',
    provider: 'openrouter',
    provider_label: 'OpenRouter',
    host_routing: 'auto',
    configured_host_provider: '',
    effective_host_provider: 'TestHost',
    route_identity: ROUTE_IDENTITY,
  };

  test('prefixes provider error lines with backend route identity once', () => {
    const backendMessage = 'OpenRouter server-side error: OpenRouter returned a successful response without '
      + 'completion choices (upstream 429: rate limited). OpenRouter API call will retry after a '
      + '2-second cooldown (retry 1).';
    const rendered = formatProviderRetryCooldownMessage({ ...routeData, message: backendMessage });

    expect(rendered).toBe(`${ROUTE_IDENTITY} ${backendMessage}`);
    expect(rendered.split(ROUTE_IDENTITY)).toHaveLength(2);
    expect(withRouteIdentity(rendered, routeData)).toBe(rendered);
    expect(formatProviderRetryCooldownMessage({ ...routeData, message: rendered })).toBe(rendered);
  });

  test('prefixes the built retry cooldown fallback with route identity', () => {
    expect(formatProviderRetryCooldownMessage({
      ...routeData,
      retry_after_seconds: 60,
      retry_attempt: 1,
      reason: 'invalid_response',
      error_summary: 'OpenRouter returned a successful response without completion choices.',
    })).toBe(
      `${ROUTE_IDENTITY} OpenRouter server-side error: OpenRouter returned a successful response `
      + 'without completion choices. OpenRouter API call will retry after a 60-second cooldown (retry 1).'
    );
  });

  test('leaves legacy items without route identity unchanged', () => {
    const legacyMessage = 'OpenRouter API call will retry after a 2-second cooldown (retry 1).';
    expect(withRouteIdentity(`  ${legacyMessage}  `, {})).toBe(legacyMessage);
    expect(withRouteIdentity(legacyMessage, null)).toBe(legacyMessage);
    expect(withRouteIdentity(legacyMessage, { route_identity: '   ' })).toBe(legacyMessage);
    expect(formatProviderRetryCooldownMessage({
      provider_label: 'OpenRouter',
      message: legacyMessage,
      role_id: 'aggregator_submitter_2',
      model: 'vendor/test-free:free',
    })).toBe(legacyMessage);
    expect(formatHungConnectionMessage({
      model: 'vendor/test-model',
      provider: 'openrouter',
      elapsed_minutes: 25,
    })).toBe(
      'Possible hung model call: vendor/test-model via openrouter (25+ min). It may still be thinking; '
      + 'you can keep waiting or lower reasoning effort in Settings if this repeats.'
    );
  });

  test('does not duplicate identity already composed into the backend message', () => {
    const composed = `${ROUTE_IDENTITY} OpenRouter API call will retry after a 60-second cooldown (retry 2).`;
    expect(withRouteIdentity(composed, routeData)).toBe(composed);
    expect(withRouteIdentity(`Detail first ${ROUTE_IDENTITY} then more`, routeData))
      .toBe(`Detail first ${ROUTE_IDENTITY} then more`);
    expect(withRouteIdentity('', routeData)).toBe(ROUTE_IDENTITY);
  });

  test('prefixes usage-limit, resumed, Assistant failure, pause, and hung formatters', () => {
    const codexIdentity = '[Compiler · Writing Submitter · gpt-test via OpenAI Codex]';
    const codexData = {
      provider: 'openai_codex_oauth',
      provider_label: 'OpenAI Codex',
      role_id: 'compiler_writer',
      reason: 'usage_limit_reached',
      route_identity: codexIdentity,
    };
    expect(formatProviderUsageLimitActivityMessage(codexData)).toBe(
      `${codexIdentity} OpenAI Codex usage limit reached for compiler_writer. `
      + 'This role is waiting for the provider cooldown to end.'
    );
    expect(formatProviderUsageLimitActivityMessage({ ...codexData, fallback_model: 'local-test-model' }))
      .toBe(
        `${codexIdentity} OpenAI Codex usage limit reached for compiler_writer. `
        + 'Using LM Studio fallback (local-test-model) until reset.'
      );
    expect(formatProviderUsageLimitActivityMessage({
      ...codexData, fallback_model: 'Qwen/Qwen2.5', fallback_provider: 'vllm',
    })).toBe(
      `${codexIdentity} OpenAI Codex usage limit reached for compiler_writer. `
      + 'Using vLLM fallback (Qwen/Qwen2.5) until reset.'
    );
    expect(formatProviderUsageLimitResumedMessage(codexData)).toBe(
      `${codexIdentity} OpenAI Codex usage limit ended for compiler_writer; provider work resumed.`
    );

    const assistantIdentity = '[Autonomous · Assistant (autonomous) · vendor/test-ultra:free via OpenRouter · host TestHost (pinned)]';
    expect(formatAssistantProofPackEventMessage('assistant_proof_pack_failed', {
      target_kind: 'brainstorm_context',
      assistant_role_id: 'autonomous_assistant',
      assistant_model_id: 'vendor/test-ultra:free',
      error_message: 'No JSON found in response',
      route_identity: assistantIdentity,
    })).toBe(
      `${assistantIdentity} Assistant memory model call failed for brainstorm context `
      + 'via Assistant (vendor/test-ultra:free): No JSON found in response'
    );

    const pause = buildAutonomousProofProviderPauseActivity({
      ...routeData,
      reason: 'transient_provider_error',
      message: 'OpenRouter gateway timeout',
    });
    expect(pause.isCreditPause).toBe(false);
    expect(pause.message).toBe(
      `${ROUTE_IDENTITY} Autonomous proof verification paused for a transient provider error `
      + 'and will retry automatically: OpenRouter gateway timeout'
    );

    expect(formatHungConnectionMessage({
      ...routeData,
      elapsed_minutes: 25,
    })).toBe(
      `${ROUTE_IDENTITY} Possible hung model call: vendor/test-free:free via openrouter (25+ min). `
      + 'It may still be thinking; you can keep waiting or lower reasoning effort in Settings if this repeats.'
    );
  });

  test('keeps the LeanOJ model-call failure error text after the identity prefix', () => {
    const leanojIdentity = '[LeanOJ · Brainstorm Submitter 2 · vendor/test-free:free via OpenRouter · host auto (upstream not reported; request gen-test-1)]';
    const errorText = 'OpenRouter returned a successful response without completion choices.';
    const composed = `Brainstorm Submitter 2 call failed; retrying: ${errorText}`;
    const rendered = withRouteIdentity(composed, { route_identity: leanojIdentity, message: errorText });

    expect(rendered).toBe(`${leanojIdentity} ${composed}`);
    expect(rendered).toContain(errorText);
    expect(rendered.endsWith(errorText)).toBe(true);
  });

  test('prefixes proof run pruning and solution path provider lines once', () => {
    const paused = formatProofRunEventMessage('proof_run_provider_paused', routeData);
    expect(paused).toBe(`${ROUTE_IDENTITY} Proof run paused for provider credits.`);
    const resumed = formatProofRunEventMessage('proof_run_provider_resumed', {
      ...routeData,
      message: `${ROUTE_IDENTITY} Proof run resumed after the provider pause.`,
    });
    expect(resumed).toBe(`${ROUTE_IDENTITY} Proof run resumed after the provider pause.`);
    expect(formatProofRunEventMessage('proof_prune_repair_required', routeData)).toBe(
      `${ROUTE_IDENTITY} Pruning needs provider or settings repair; healthy proof solving continues independently.`,
    );
    expect(formatSolutionPathEventMessage('solution_path_proposal_user_repair_required', routeData)
      .startsWith(`${ROUTE_IDENTITY} A solution-path update needs`)).toBe(true);
    expect(formatProofRunEventMessage('proof_run_provider_paused', {})).toBe('Proof run paused for provider credits.');
    expect(formatSolutionPathEventMessage('solution_path_updated', { revision: 2 }))
      .toBe('Main Submitter 1 approved solution path revision 2.');
  });
});

test('proof list lines say how many candidates are master proofs', () => {
  expect(masterProofCountNote({})).toBe('');
  expect(masterProofCountNote({ master_proof_count: 6 }, 'proposed')).toBe(', 6 of them master proofs');
  expect(masterProofCountNote({ master_proof_count: 1 })).toBe(' (1 as master proof, each built from several steps)');
});

test('a stored master proof is recognised by its kind and reports its steps', () => {
  const master = { proof_kind: 'master_proof', master_proof: { steps: [{ name: 'a' }, { name: 'b' }] } };
  expect(isMasterProof(master)).toBe(true);
  expect(formatMasterProofBadge(master)).toBe('Master proof · 2 steps');
  expect(formatMasterProofBadge({ proof_kind: 'master_proof' })).toBe('Master proof');
  expect(isMasterProof({ proof_kind: 'individual', solver: 'Lean 4' })).toBe(false);
  expect(isMasterProof({})).toBe(false);
});

test('Wolfram Alpha activity keeps the backend sentence and is informational', () => {
  expect(getActivityIcon(WOLFRAM_TOOL_USED_EVENT)).toBe('∑');
  expect(getActivityClass(WOLFRAM_TOOL_USED_EVENT, { data: {} })).toBe('activity-info');
  expect(formatWolframToolUsedMessage({
    message: 'Wolfram Alpha: the model checked 2 calculations for this answer.',
  })).toBe('Wolfram Alpha: the model checked 2 calculations for this answer.');
});

test('master proof expansion activity keeps the backend sentence and is informational', () => {
  expect(getActivityIcon(MASTER_PROOF_EXPANSION_EVENT)).toBe('⤢');
  expect(getActivityClass(MASTER_PROOF_EXPANSION_EVENT, { data: {} })).toBe('activity-info');
  expect(formatMasterProofExpansionMessage({
    message: 'Proof expansion: the model viewed master proof `m` and carried 2 declarations into its task.',
  })).toBe('Proof expansion: the model viewed master proof `m` and carried 2 declarations into its task.');
  expect(formatMasterProofExpansionMessage({
    proof_kind: 'individual',
    message: 'Proof expansion: the model viewed proof `helper` and carried nothing into its task.',
  })).toBe('Proof expansion: the model viewed proof `helper` and carried nothing into its task.');
  // Without a backend sentence the fallback names any verified proof, not only master proofs.
  expect(formatMasterProofExpansionMessage({})).toBe('Proof expansion: the model viewed a verified proof.');
  expect(formatMasterProofExpansionMessage({ route_identity: '[Aggregator · Submitter 1]' }))
    .toBe('[Aggregator · Submitter 1] Proof expansion: the model viewed a verified proof.');
});

describe('model output normalization activity', () => {
  const routeIdentity = '[Autonomous · Proof formalization · gemma-3 via LM Studio]';
  const payload = {
    event_id: 'model_output_normalized:abc123',
    role_id: 'autonomous_proof_identification',
    workflow_mode: 'autonomous',
    route_identity: routeIdentity,
    repairs: [{ kind: 'key_label', item_path: 'theorems[2]', from_key: 'novelty_rationally', to_key: 'novelty_rationale' }],
    repair_count: 1,
    message: `${routeIdentity} Accepted gemma-3's mislabeled field 'novelty_rationally' as 'novelty_rationale' (theorems[2] 'lemma_b').`,
    activity_outcome: 'normalized',
    activity_severity: 'info',
  };

  test('shows the backend sentence with the route identity exactly once', () => {
    const message = formatModelOutputNormalizedMessage(payload);
    expect(message).toBe(payload.message);
    expect(message.split(routeIdentity)).toHaveLength(2);
    const unprefixed = formatModelOutputNormalizedMessage({
      ...payload,
      message: "Accepted gemma-3's mislabeled field 'novelty_rationally' as 'novelty_rationale'.",
    });
    expect(unprefixed.startsWith(`${routeIdentity} Accepted`)).toBe(true);
  });

  test('falls back to a counted summary when no sentence arrived', () => {
    expect(formatModelOutputNormalizedMessage({ ...payload, message: '' }))
      .toBe(`${routeIdentity} Accepted model output for autonomous_proof_identification after 1 normalization.`);
    expect(formatModelOutputNormalizedMessage({ role_id: 'agg_val', repair_count: 2 }))
      .toBe('Accepted model output for agg_val after 2 normalizations.');
  });

  test('is informational, neither success nor error', () => {
    expect(MODEL_OUTPUT_NORMALIZED_EVENT).toBe('model_output_normalized');
    expect(getActivityIcon(MODEL_OUTPUT_NORMALIZED_EVENT, { data: payload })).toBe('ℹ');
    expect(getActivityClass(MODEL_OUTPUT_NORMALIZED_EVENT, { data: payload })).toBe('activity-info');
  });
});

test('a proof check stopped by a model-output contract failure renders as an error', () => {
  const contractFailure = {
    verified_count: 0,
    novel_count: 0,
    had_error: true,
    message: "Proof verification encountered an error: 2 of 3 theorem entries were invalid; theorems[1] 'lemma_b': missing required field 'novelty_rationale'. No Lean work was attempted.",
  };
  const text = formatProofCheckCompleteText(contractFailure, { detail: contractFailure.message });
  expect(text).toBe("Proof check stopped on an error: 2 of 3 theorem entries were invalid; theorems[1] 'lemma_b': missing required field 'novelty_rationale'. No Lean work was attempted.");
  expect(text).not.toContain('complete:');
  expect(getActivityClass('proof_check_complete', { data: contractFailure })).toBe('activity-warning');
  expect(getActivityIcon('proof_check_complete', { data: contractFailure })).toBe('!');
});

describe('Autonomous Director activity', () => {
  test('writes plain messages for each Director event', () => {
    expect(formatDirectorEventMessage('director_decision', {
      decision: 'continue_session',
      progress_assessment: 'Two new lemmas were proved.',
      route_changes: [],
    })).toBe('Director review: continue the current session - Two new lemmas were proved.');
    expect(formatDirectorEventMessage('director_decision', {
      decision: 'new_session', route_changes: [{ role: 'validator' }],
    })).toBe('Director review: start a new episode (1 model change)');
    expect(formatDirectorEventMessage('director_review_started', { reason: 'no_progress' }))
      .toBe('Director review started (no recent progress)');
    expect(formatDirectorEventMessage('director_episode_started', { episode: 3, sub_goal: true }))
      .toBe('Director: episode 3 started with a new focus');
    expect(formatDirectorEventMessage('director_waiting', { delay_seconds: 120, repair: false }))
      .toBe('Director: next episode starts in 2 min');
    expect(formatDirectorEventMessage('director_waiting', { delay_seconds: 30, repair: false, new_episode: false, episode: 4 }))
      .toBe('Director: episode 4 resumes in 30 s');
    expect(formatDirectorEventMessage('director_episode_started', { episode: 4, resumed: true }))
      .toBe('Director: episode 4 resumed');
    expect(formatDirectorEventMessage('director_stopped', { reason: 'repair_required', episode: 4 }))
      .toBe('Director stopped: the research needs your repair. Fix the failing model or setting '
        + 'in Settings, then press Start with the 24/7 Director on to continue episode 4.');
    expect(formatDirectorEventMessage('director_verification_failed', { first_reason: 'Requirement 2 lacks a proof.' }))
      .toBe('Director: the solution did not pass verification yet - Requirement 2 lacks a proof. Research continues.');
    expect(formatDirectorEventMessage('director_goal_solved', {}))
      .toBe('Director: research goal solved and verified');
    expect(formatDirectorEventMessage('director_start_failed', { error_detail: 'RuntimeError' }))
      .toBe('Director could not start the next episode: RuntimeError. It will try again.');
  });

  test('gives every Director event an icon and the solved event a gold class', () => {
    DIRECTOR_EVENTS.forEach((event) => {
      expect(getActivityIcon(event, { data: {} })).toBeTruthy();
    });
    expect(getActivityClass('director_goal_solved', { data: {} })).toBe('activity-director-solved');
    expect(getActivityClass('director_review_failed', { data: {} })).toBe('activity-warning');
  });
});
