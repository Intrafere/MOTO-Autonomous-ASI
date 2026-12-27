import { getCloudAccessProvider } from './oauthProviders';

const cloudAccessProviderLabelOrNull = (providerId) => getCloudAccessProvider(providerId)?.label || null;

export const CONTEXT_OVERFLOW_STOP_MESSAGE = 'Research stopped. Some required source content must be injected directly to preserve answer quality, and it reached the maximum context size for the selected model. Start a new session with a condensed prompt, or choose a model with a higher context limit.';

export const REJECTION_FEEDBACK_NOTICE = 'Validator feedback was provided for this rejection. Rejections are normal, and extended rejection streaks can be expected on difficult problems.';

export const TENTH_REJECTION_FEEDBACK_NOTICE = `${REJECTION_FEEDBACK_NOTICE} This is the tenth consecutive rejection in the current streak.`;

// The backend composes `route_identity` (mode, role, model, provider, host) for
// provider/API-error activity; the frontend only prefixes it, exactly once.
export const withRouteIdentity = (message = '', data = {}) => {
  const text = String(message ?? '').trim();
  const identity = String(data?.route_identity ?? '').trim();
  if (!identity || text.includes(identity)) return text;
  return `${identity} ${text}`.trim();
};

export const formatHungConnectionMessage = (data = {}) => {
  const model = data.model || 'model';
  const provider = data.provider || 'provider';
  const elapsed = data.elapsed_minutes || 15;
  return withRouteIdentity(
    `Possible hung model call: ${model} via ${provider} (${elapsed}+ min). It may still be thinking; you can keep waiting or lower reasoning effort in Settings if this repeats.`,
    data,
  );
};

const positiveTokenCount = (...values) => {
  for (const value of values) {
    const number = Number(value);
    if (Number.isFinite(number) && number > 0) return Math.round(number);
  }
  return null;
};

const formatTokens = (count) => `${count.toLocaleString('en-US')} tokens`;

// States how much context MOTO tried to send and how much the model allowed.
// Proof payloads name the same counts prompt_tokens / max_input_tokens.
export const formatContextOverflowTokenSummary = (data = {}, message = '') => {
  const required = positiveTokenCount(data.required_tokens, data.prompt_tokens);
  const available = positiveTokenCount(
    data.available_tokens,
    data.max_input_tokens,
    data.available_input_tokens,
  );
  const contextWindow = positiveTokenCount(data.context_window);
  const outputReserve = positiveTokenCount(data.output_reserve);
  if (!required && !available && !contextWindow) return '';
  const text = String(message || '');
  const mentions = (count) => Boolean(count) && (
    text.includes(count.toLocaleString('en-US')) || text.includes(String(count))
  );
  if (mentions(required) && (!available || mentions(available))) return '';

  let summary = '';
  if (required && available) {
    summary = `Tried to inject about ${formatTokens(required)}, but only ${formatTokens(available)} of input fit`;
  } else if (required) {
    summary = `Tried to inject about ${formatTokens(required)}`;
  } else if (available) {
    summary = `Input budget was ${formatTokens(available)}`;
  }
  const limits = [];
  if (contextWindow) limits.push(`model context window ${formatTokens(contextWindow)}`);
  if (outputReserve) limits.push(`${formatTokens(outputReserve)} reserved for output`);
  if (limits.length) {
    summary = summary
      ? `${summary} (${limits.join(', ')})`
      : limits.join(', ').replace(/^model/, 'Model');
  }
  return summary ? `${summary}.` : '';
};

export const formatContextOverflowActivityMessage = (data = {}) => {
  const baseMessage = data.message || CONTEXT_OVERFLOW_STOP_MESSAGE;
  const tokenSummary = formatContextOverflowTokenSummary(data, baseMessage);
  const message = tokenSummary
    ? `${baseMessage}${/[.!?]$/.test(baseMessage.trim()) ? ' ' : '. '}${tokenSummary}`
    : baseMessage;
  const configuredModel = data.configured_model || '';
  const configuredProvider = data.configured_provider || '';
  const effectiveModel = data.effective_model || data.model || '';
  const effectiveProvider = data.effective_provider || data.provider || '';
  const effectiveHost = data.effective_host_provider || data.host_provider || '';
  const configuredIdentity = [configuredModel, configuredProvider].filter(Boolean).join(' via ');
  const effectiveRoute = [
    [effectiveModel, effectiveProvider].filter(Boolean).join(' via '),
    effectiveHost ? `host ${effectiveHost}` : '',
  ].filter(Boolean).join(', ');
  const hasConfigured = Boolean(configuredIdentity);
  const hasEffective = Boolean(effectiveRoute);
  const routeChanged = hasConfigured && hasEffective && (
    (configuredModel && effectiveModel && configuredModel !== effectiveModel)
    || (configuredProvider && effectiveProvider && configuredProvider !== effectiveProvider)
  );
  let identity = '';
  if (routeChanged) {
    identity = `Effective route: ${effectiveRoute}. Configured route: ${configuredIdentity}.`;
  } else if (hasEffective) {
    identity = `Route: ${effectiveRoute}.`;
  } else if (hasConfigured) {
    identity = `Configured route: ${configuredIdentity}.`;
  }
  if (!identity) return message;
  const separator = /[.!?]$/.test(message.trim()) ? ' ' : '. ';
  return `${message}${separator}${identity}`;
};

export const shouldAddRejectionFeedbackNotice = (data = {}, observedConsecutiveRejections = null, shown = {}) => {
  const total = Number(data.total_rejections ?? data.total_rejection_count ?? data.rejection_count);
  const consecutive = Number(data.consecutive_rejections ?? data.consecutive);
  const observed = Number(observedConsecutiveRejections);
  const isFirstRejection = total === 1 || consecutive === 1 || observed === 1;
  const isTenthConsecutiveRejection = consecutive === 10 || observed === 10;
  return (isFirstRejection && !shown.first) || (isTenthConsecutiveRejection && !shown.tenth);
};

const timestampAfter = (timestamp) => {
  const parsed = new Date(timestamp || '').getTime();
  return Number.isNaN(parsed) ? timestamp : new Date(parsed + 1).toISOString();
};

export const buildRejectionFeedbackNoticeActivity = (timestamp, data = {}) => ({
  event: 'rejection_feedback_notice',
  type: 'rejection_feedback_notice',
  timestamp: timestampAfter(timestamp),
  message: Number(data.consecutive_rejections ?? data.consecutive) === 10
    ? TENTH_REJECTION_FEEDBACK_NOTICE
    : REJECTION_FEEDBACK_NOTICE,
  data: {
    total_rejections: data.total_rejections,
    consecutive_rejections: data.consecutive_rejections ?? data.consecutive,
  },
});

const AUTO_RESUME_REASON_LABELS = {
  backend_restart: 'the backend restarted',
  internal_error: 'an unexpected error',
  proof_stage_error: 'a proof check error',
  lean_workspace_repair_required: 'a Lean 4 setup problem',
  local_model_unavailable: 'an unavailable local model',
};

const formatAutoResumeDelay = (seconds = 0) => {
  const value = Math.max(0, Math.round(Number(seconds) || 0));
  if (value < 60) return `${value} s`;
  const minutes = Math.round(value / 60);
  return `${minutes} min`;
};

// Opt-in Autonomous auto-resume (MOTO_AUTONOMOUS_AUTO_RESUME_ENABLED).
export const formatAutoResumeEventMessage = (event = '', data = {}) => {
  const reason = AUTO_RESUME_REASON_LABELS[data.reason] || 'a recoverable stop';
  const attempt = Number(data.attempt) > 1 ? ` (attempt ${data.attempt})` : '';
  if (event === 'autonomous_auto_resume_scheduled') {
    return `Research stopped after ${reason}; resuming automatically in ${formatAutoResumeDelay(data.delay_seconds)}${attempt}`;
  }
  if (event === 'autonomous_auto_resume_started') {
    return `Research resumed automatically after ${reason}${attempt}`;
  }
  const detail = data.error_detail ? `: ${data.error_detail}` : '';
  return `Automatic resume could not start${attempt}${detail}. It will try again.`;
};

export const DIRECTOR_EVENTS = Object.freeze([
  'director_episode_started',
  'director_review_started',
  'director_decision',
  'director_verification_failed',
  'director_goal_solved',
  'director_waiting',
  'director_start_failed',
  'director_review_failed',
  'director_stopped',
]);

const DIRECTOR_DECISION_LABELS = {
  continue_session: 'continue the current session',
  rescope_prompt: 'narrow the focus and start a new episode',
  new_session: 'start a new episode',
  candidate_solved: 'check whether the goal is solved',
  wait_for_repair: 'wait for a provider or setup fix',
};

const DIRECTOR_REVIEW_REASON_LABELS = {
  user_requested: 'you asked for a review',
  no_progress: 'no recent progress',
  final_answer_complete: 'the final answer is done',
  context_overflow: 'a prompt did not fit',
  proof_truncation: 'proof replies kept getting cut off',
  provider_repair: 'a provider needs attention',
};

const humanizeDirectorReason = (reason) => (
  DIRECTOR_REVIEW_REASON_LABELS[reason]
  || String(reason || '').replace(/_/g, ' ').trim()
);

const formatDirectorDelay = (seconds = 0) => {
  const value = Math.max(0, Math.round(Number(seconds) || 0));
  if (value < 60) return `${value} s`;
  if (value < 3600) return `${Math.round(value / 60)} min`;
  const hours = value / 3600;
  return `${Number.isInteger(hours) ? hours : hours.toFixed(1)} h`;
};

export const formatDirectorDecisionLabel = (decision) => (
  DIRECTOR_DECISION_LABELS[decision] || String(decision || '').replace(/_/g, ' ').trim()
);

// The 24/7 Autonomous Director (desktop only).
export const formatDirectorEventMessage = (event = '', data = {}) => {
  const episode = Number(data.episode) > 0 ? ` ${data.episode}` : '';
  switch (event) {
    case 'director_episode_started':
      if (data.resumed === true) return `Director: episode${episode} resumed`;
      return data.sub_goal
        ? `Director: episode${episode} started with a new focus`
        : `Director: episode${episode} started`;
    case 'director_review_started': {
      const reason = humanizeDirectorReason(data.reason);
      return `Director review started${reason ? ` (${reason})` : ''}`;
    }
    case 'director_decision': {
      const label = formatDirectorDecisionLabel(data.decision) || 'no change';
      const assessment = String(data.progress_assessment || '').trim();
      const changes = Array.isArray(data.route_changes) && data.route_changes.length
        ? ` (${data.route_changes.length} model change${data.route_changes.length === 1 ? '' : 's'})`
        : '';
      return `Director review: ${label}${changes}${assessment ? ` - ${assessment}` : ''}`;
    }
    case 'director_verification_failed': {
      const first = String(data.first_reason || '').trim().replace(/[.\s]+$/, '');
      return `Director: the solution did not pass verification yet${first ? ` - ${first}` : ''}. Research continues.`;
    }
    case 'director_goal_solved':
      return 'Director: research goal solved and verified';
    case 'director_waiting': {
      const delay = formatDirectorDelay(data.delay_seconds);
      return data.new_episode === false
        ? `Director: episode${episode} resumes in ${delay}`
        : `Director: next episode starts in ${delay}`;
    }
    case 'director_start_failed': {
      const detail = data.error_detail ? `: ${data.error_detail}` : '';
      return `Director could not start the next episode${detail}. It will try again.`;
    }
    case 'director_review_failed': {
      const detail = data.error_detail ? `: ${data.error_detail}` : '';
      return `Director review failed${detail}. Research continues.`;
    }
    case 'director_stopped':
      return 'Director stopped: the research needs your repair. Fix the failing model or '
        + `setting in Settings, then press Start with the 24/7 Director on to continue episode${episode}.`;
    default:
      return 'Director update';
  }
};

export const formatSolutionPathEventMessage = (event = '', data = {}) => (
  withRouteIdentity(formatSolutionPathEventBase(event, data), data)
);

const formatSolutionPathEventBase = (event = '', data = {}) => {
  if (data.message) return data.message;
  const queued = Number(data.queued_proposals || 0);
  switch (event) {
    case 'solution_path_proposal_queued':
      return `A solution-path update was queued for Main Submitter 1 review${queued ? ` (${queued} queued)` : ''}.`;
    case 'solution_path_proposal_reviewing':
      return 'Main Submitter 1 is reviewing a proposed solution-path update.';
    case 'solution_path_updated':
      return `Main Submitter 1 approved solution path revision ${Number(data.revision || 0)}.`;
    case 'solution_path_proposal_rejected':
      return 'Main Submitter 1 rejected a proposed solution-path update.';
    case 'solution_path_proposal_retry_queued':
      return `A solution-path update remains queued for retry${queued ? ` (${queued} queued)` : ''}.`;
    case 'solution_path_proposal_user_repair_required':
      return 'A solution-path update needs a provider, model, key, privacy, or context setting repaired before review can continue.';
    case 'solution_path_proposal_resumed':
      return 'The repaired solution-path update was explicitly returned to the Main Submitter 1 review queue.';
    default:
      return 'Solution path changed.';
  }
};

const PROOF_RUN_EVENT_PREFIXES = ['proof_run_', 'proof_prune_'];

export const isProofRunActivityEvent = (event = '') => (
  PROOF_RUN_EVENT_PREFIXES.some((prefix) => String(event).startsWith(prefix))
  || [
    'proof_check_started',
    'proof_candidate_list_review_started',
    'proof_candidate_list_review_accepted',
    'proof_candidate_list_review_rejected',
    'proof_candidate_list_review_interrupted',
    'proof_candidate_list_regeneration_started',
    'proof_check_no_candidates',
    'proof_check_candidates_found',
    'proof_check_complete',
  ].includes(event)
);

export const getProofActivityScope = (data = {}) => {
  const explicit = String(data.proof_scope || data.scope || data.workflow_mode || '').toLowerCase();
  if (explicit === 'manual' || explicit === 'manual_proof_check') return 'manual';
  if (explicit === 'autonomous') return 'autonomous';
  const sourceId = String(data.source_id || '').toLowerCase();
  const trigger = String(data.trigger || '').toLowerCase();
  if (
    sourceId === 'manual_aggregator'
    || sourceId === 'manual_compiler_current'
    || sourceId.startsWith('manual_compiler_')
    || trigger.startsWith('manual')
  ) {
    return 'manual';
  }
  return 'autonomous';
};

export const getProofActivityIdentity = (event = '', data = {}) => {
  if (!isProofRunActivityEvent(event)) return '';
  const notificationIdentity = data.notification_key || data.notification_id;
  if (notificationIdentity) return `proof-notification:${notificationIdentity}`;
  const runId = data.proof_run_id || data.run_id;
  if (!runId) return '';
  const round = data.proof_round_index || data.round_index || data.current_round || '';
  const generation = data.lifecycle_generation || '';
  const eventInstance = data.manual_event_id || data.event_id || data.sequence || '';
  const subject = (
    data.proposal_id
    || data.candidate_id
    || data.proof_id
    || data.theorem_id
    || data.proof_label
    || ''
  );
  const attempt = (
    data.list_attempt
    || data.generation_attempt
    || data.attempt
    || data.attempt_index
    || ''
  );
  const listIdentity = data.list_fingerprint || data.candidate_list_fingerprint || '';
  return [
    'proof-run',
    getProofActivityScope(data),
    runId,
    event,
    `generation-${generation}`,
    `round-${round}`,
    `subject-${subject}`,
    `list-${listIdentity}`,
    `attempt-${attempt}`,
    `instance-${eventInstance}`,
  ].join(':');
};

export const hasRecentProofActivityDuplicate = (events = [], event = '', data = {}) => {
  const identity = getProofActivityIdentity(event, data);
  if (!identity) return false;
  return events.slice(-250).some((item) => (
    getProofActivityIdentity(item.event || item.type || '', item.data || item) === identity
  ));
};

export const formatEmptyProofDiscoveryMessage = (prefix = 'Proof discovery') => (
  `${prefix}: the model searched for useful novel proof candidates and found none, `
  + 'so no Lean proof attempts were needed.'
);

const PROOF_STAGE_ERROR_PREFIX = 'Proof verification encountered an error:';

// Older saved activity has no had_error flag; the stage's error text marks it.
export const isProofCheckErrorEvent = (data = {}) => (
  data.had_error === true
  || String(data.message || '').trim().startsWith(PROOF_STAGE_ERROR_PREFIX)
);

/**
 * Text for a proof_check_complete event. `label` is the round or check name,
 * `detail` the caller's already-compacted message text. An errored check never
 * reads as a completed one.
 */
export const formatProofCheckCompleteText = (data = {}, { label = 'Proof check', detail = '', includeTotal = false } = {}) => {
  const verified = Number(data.verified_count || 0);
  const novel = Number(data.novel_count || 0);
  const hasTotal = includeTotal && data.total_candidates !== undefined && data.total_candidates !== null;
  const counts = hasTotal
    ? `${verified}/${data.total_candidates} candidates verified, ${novel} novel`
    : `${verified} verified, ${novel} novel`;
  const text = String(detail || '').trim();
  if (isProofCheckErrorEvent(data)) {
    const reason = text.startsWith(PROOF_STAGE_ERROR_PREFIX)
      ? text.slice(PROOF_STAGE_ERROR_PREFIX.length).trim()
      : text;
    const kept = verified > 0 ? ` after ${counts}` : '';
    return `${label} stopped on an error${kept}${reason ? `: ${reason}` : '.'}`;
  }
  return `${label} complete: ${counts}${text ? ` - ${text}` : ''}`;
};

const hasRoundCandidateCount = (value) => (
  value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value)) && Number(value) >= 0
);

const parseProviderResetTime = (data = {}) => {
  const raw = data.cooldown_until ?? data.resets_at;
  const numeric = Number(raw);
  if (Number.isFinite(numeric) && numeric > 0) {
    return numeric > 1e12 ? numeric : numeric * 1000;
  }
  return null;
};

export const isProviderUsageLimitActive = (data = {}, nowMs = Date.now()) => {
  if ((data.reason || '') !== 'usage_limit_reached') return false;
  const resetTime = parseProviderResetTime(data);
  return resetTime === null || resetTime > nowMs;
};

export const shouldShowProviderUsageLimitPopup = (data = {}, nowMs = Date.now()) => (
  isProviderUsageLimitActive(data, nowMs) && !data.fallback_model
);

// The backend names the provider serving a role's local fallback; older events
// name none, which always meant LM Studio.
const fallbackProviderName = (data = {}) => (
  cloudAccessProviderLabelOrNull(data.fallback_provider) || 'LM Studio'
);

export const formatProviderUsageLimitActivityMessage = (
  data = {},
  fallbackProviderLabel = 'Provider',
) => {
  const providerLabel = data.provider_label || fallbackProviderLabel;
  const roleId = data.role_id || 'a role';
  const resetTime = parseProviderResetTime(data);
  const resetText = resetTime === null
    ? ''
    : ` Reset time: ${new Date(resetTime).toLocaleString()}.`;
  if (data.fallback_model) {
    return withRouteIdentity(
      `${providerLabel} usage limit reached for ${roleId}. `
        + `Using ${fallbackProviderName(data)} fallback (${data.fallback_model}) until reset.${resetText}`,
      data,
    );
  }
  return withRouteIdentity(
    `${providerLabel} usage limit reached for ${roleId}. `
      + `This role is waiting for the provider cooldown to end.${resetText}`,
    data,
  );
};

export const formatProviderUsageLimitResumedMessage = (
  data = {},
  fallbackProviderLabel = 'Provider',
) => {
  const providerLabel = data.provider_label || fallbackProviderLabel;
  const roleId = data.role_id || 'a role';
  return withRouteIdentity(
    `${providerLabel} usage limit ended for ${roleId}; provider work resumed.`,
    data,
  );
};

export const formatProviderRetryCooldownMessage = (data = {}) => {
  if (data.message || data.activity_message) {
    return withRouteIdentity(data.message || data.activity_message, data);
  }
  const providerLabel = data.provider_label || data.provider || 'Provider';
  const errorSummary = String(data.error_summary || data.activity_detail || '').trim();
  const reason = String(data.reason || '');
  const errorLabel = ['connection_error', 'stream_error'].includes(reason)
    ? 'connection error'
    : ['http_error', 'invalid_response', 'transient_http_error', 'upstream_provider_error'].includes(reason)
      ? 'server-side error'
      : 'API error';
  const waitSeconds = Number(data.retry_after_seconds || 0);
  const formattedWait = Number.isInteger(waitSeconds) ? String(waitSeconds) : waitSeconds.toFixed(1);
  const waitText = waitSeconds > 0 ? ` after a ${formattedWait}-second cooldown` : '';
  const retryAttempt = Number(data.retry_attempt || 1);
  const retryMessage = `${providerLabel} API call will retry${waitText} (retry ${retryAttempt}).`;
  return withRouteIdentity(
    errorSummary
      ? `${providerLabel} ${errorLabel}: ${errorSummary.replace(/\.+$/, '')}. ${retryMessage}`
      : retryMessage,
    data,
  );
};

export const formatProofRunEventMessage = (event = '', data = {}) => (
  withRouteIdentity(formatProofRunEventBase(event, data), data)
);

// Says how many candidates in a proof list are master proofs, so a list of separate
// master proofs is not mistaken for the steps of one.
export const masterProofCountNote = (data = {}, wording = 'as') => {
  const masters = Number(data.master_proof_count || 0);
  if (!masters) return '';
  const noun = masters === 1 ? 'master proof' : 'master proofs';
  return wording === 'proposed'
    ? `, ${masters} of them ${noun}`
    : ` (${masters} as ${noun}, each built from several steps)`;
};

// Live Activity line for proof_check_candidates_found. A round that continues the
// stopped check's unfinished master proofs proposes nothing new, so it is never
// described as discovery.
export const proofCandidatesFoundText = (data = {}, discoveryPrefix = 'Proof discovery') => {
  const count = Number(data.count || 0);
  const resumed = Number(data.resumed_master_count || 0);
  const subject = count === 1 ? 'proof candidate' : 'proof candidates';
  if (resumed > 0 && resumed >= count) {
    const roundLabel = String(discoveryPrefix).replace(/\s*discovery$/i, '').trim();
    const lead = roundLabel && roundLabel !== 'Proof' ? `${roundLabel}: continuing` : 'Continuing';
    const noun = resumed === 1 ? 'master proof' : 'master proofs';
    return `${lead} ${resumed} unfinished ${noun} of the stopped check from ${resumed === 1 ? 'its' : 'their'} saved steps; no new proofs were proposed`;
  }
  const resumedNote = resumed > 0
    ? `; ${resumed} of them continue${resumed === 1 ? 's' : ''} an unfinished master proof from its saved steps`
    : '';
  return `${discoveryPrefix} found ${count} ${subject}; ${count} will be attempted${masterProofCountNote(data)}${resumedNote}`;
};

export const MASTER_PROOF_EVENT = 'master_proof_progress';

// A model asked to view a verified master proof's hidden Lean code for its task.
export const MASTER_PROOF_EXPANSION_EVENT = 'master_proof_context_expanded';

export const formatMasterProofExpansionMessage = (data = {}) => withRouteIdentity(
  data.message || 'Proof expansion: the model viewed a verified proof.',
  data,
);

// A role checked calculations with Wolfram Alpha before answering (counts only).
export const WOLFRAM_TOOL_USED_EVENT = 'wolfram_tool_used';

export const formatWolframToolUsedMessage = (data = {}) => withRouteIdentity(
  data.message || 'Wolfram Alpha: the model checked a calculation for this answer.',
  data,
);

// A model reply MOTO accepted after a visible, guarded normalization (a
// mislabeled field or stray characters in its JSON). The backend composes the
// sentence; the fallback only covers payloads that arrive without one.
export const MODEL_OUTPUT_NORMALIZED_EVENT = 'model_output_normalized';

export const formatModelOutputNormalizedMessage = (data = {}) => {
  const composed = String(data.message || data.activity_message || '').trim();
  if (composed) return withRouteIdentity(composed, data);
  const count = Number(data.repair_count) || (Array.isArray(data.repairs) ? data.repairs.length : 0);
  const role = data.role_id || 'a role';
  const subject = count === 1 ? 'normalization' : 'normalizations';
  return withRouteIdentity(
    `Accepted model output for ${role} after ${count > 0 ? `${count} ${subject}` : 'a normalization'}.`,
    data,
  );
};

// A role's reply still broke its JSON format after its bounded retry. It is
// operational (no decision was recorded), never a semantic rejection or a
// provider error; the backend says what happens next.
export const MODEL_OUTPUT_CONTRACT_FAILED_EVENT = 'model_output_contract_failed';
export const VALIDATOR_OUTPUT_CONTRACT_FAILED_EVENT = 'validator_output_contract_failed';
export const MODEL_OUTPUT_CONTRACT_EVENTS = [
  MODEL_OUTPUT_CONTRACT_FAILED_EVENT,
  VALIDATOR_OUTPUT_CONTRACT_FAILED_EVENT,
];

export const formatModelOutputContractFailedMessage = (data = {}) => {
  const composed = String(data.message || data.activity_message || '').trim();
  if (composed) return withRouteIdentity(composed, data);
  const role = data.role_id || 'A role';
  return withRouteIdentity(
    `${role} returned output that did not match its required JSON format; no decision was recorded.`,
    data,
  );
};

// An internal error stopped a batch validation before any decision. The
// submissions were restored for one-at-a-time validation; it is not a model
// output format problem, a provider error, or a rejection.
export const VALIDATOR_BATCH_INTERRUPTED_EVENT = 'validator_batch_interrupted';

export const formatValidatorBatchInterruptedMessage = (data = {}) => {
  const composed = String(data.message || data.activity_message || '').trim();
  if (composed) return withRouteIdentity(composed, data);
  const errorType = data.error_type ? ` (${data.error_type})` : '';
  return withRouteIdentity(
    `Batch validation stopped on an internal error${errorType} before any decision; the submissions are validated again one at a time. This is not a rejection.`,
    data,
  );
};

// The proof framing gate either decided, or (unresolved) could not be read and
// framing stays on for the run until the gate is asked again on resume.
export const formatProofFramingDecidedMessage = (data = {}, runNoun = 'research run') => {
  if (data.unresolved) {
    return withRouteIdentity(
      String(data.message || '').trim()
        || `The proof framing decision could not be read; proof framing is on for this ${runNoun} and will be asked again on resume.`,
      data,
    );
  }
  return data.is_proof_amenable
    ? `Submitter 1 (Main Submitter) chose proof framing for this ${runNoun}`
    : `Submitter 1 (Main Submitter) did not choose proof framing for this ${runNoun}`;
};

// With proof model competition on, attempt events say which model made the attempt.
export const formatProofModelLabel = (data = {}) => {
  if (data.competitor_index === undefined || data.competitor_index === null) return '';
  const index = Number(data.competitor_index);
  if (!Number.isInteger(index) || index < 0) return '';
  const role = index > 0 ? `secondary proof model ${index}` : 'primary proof model';
  return data.competitor_model ? `${role}: ${data.competitor_model}` : role;
};

export const formatProofName = (data = {}) => {
  const name = data.proof_label ? `Proof ${data.proof_label}` : 'Proof';
  const model = formatProofModelLabel(data);
  return model ? `${name} (${model})` : name;
};

export const formatProofAttemptStartedMessage = (data = {}) => {
  const target = data.theorem_statement || data.theorem_id || '';
  if (!data.message) return `${formatProofName(data)}, Attempt ${data.attempt || 1} started: ${target}`;
  const model = formatProofModelLabel(data);
  if (!model) return `${data.message} Target: ${target}`;
  // A secondary's first attempt is the hand-off from the primary.
  const handoff = Number(data.competitor_index) > 0 && Number(data.attempt) === 1
    ? ' It takes over after the primary proof model used all its attempts.'
    : '';
  return `${String(data.message).replace(/\.$/, '')} (${model}).${handoff} Target: ${target}`;
};

const MASTER_PROOF_SUCCESS_KINDS = ['scaffold_accepted', 'sorry_closed', 'sorry_expanded', 'scaffold_changed', 'completed'];
const MASTER_PROOF_REJECT_KINDS = ['attempt_failed', 'failed', 'scaffold_change_rejected', 'scaffold_change_unreviewed'];

export const formatMasterProofMessage = (data = {}) => {
  const label = data.proof_label ? `Proof ${data.proof_label}` : 'Proof';
  const base = data.message || 'Master proof update.';
  const feedback = data.validator_feedback ? ` Validator feedback: ${data.validator_feedback}` : '';
  const detail = data.kind === 'attempt_failed' && data.error_summary
    ? ` ${data.lean_was_run === false ? 'Lean 4 was not run. ' : ''}Feedback: ${data.error_summary}`
    : '';
  return `${label} - ${base}${feedback}${detail}`;
};

const formatProofRunEventBase = (event = '', data = {}) => {
  if (data.message) return data.message;
  const round = Number(data.proof_round_index || data.round_index || data.current_round || 0);
  const roundLabel = round > 0 ? `Round ${round}` : 'Proof run';
  switch (event) {
    case 'proof_run_started':
    case 'proof_run_queued':
      return `${roundLabel} started${data.run_mode === 'loop_with_pruning' ? ' in continuous mode' : ''}.`;
    case 'proof_run_round_started':
      return `${roundLabel} started. Proof discovery will identify prompt-relevant candidates, Lean 4 will verify each attempted proof, and accepted proofs may trigger a non-blocking pruning review.`;
    case 'proof_run_round_complete': {
      if (data.round_outcome === 'error') {
        return `${roundLabel} stopped on an error before proof discovery finished, so no next round will start. The error checkpoint is kept.`;
      }
      if (data.round_outcome === 'fatal_stop') {
        return `${roundLabel} stopped before finishing and the proof run is ending; see the stop reason in the activity.`;
      }
      const hasCandidateCount = hasRoundCandidateCount(data.candidate_count);
      if (!hasCandidateCount && data.round_outcome !== 'completed') {
        return `${roundLabel} ended without a usable proof discovery result.`;
      }
      const candidateCount = Number(data.candidate_count);
      const noDiscoveryStreak = Number(data.consecutive_no_discovery_rounds || 0);
      const noDiscoveryLimit = Number(data.no_discovery_round_limit || 0);
      const streakText = (
        candidateCount === 0
        && noDiscoveryStreak > 0
        && noDiscoveryLimit > 0
      )
        ? ` No candidates found; ${noDiscoveryStreak}/${noDiscoveryLimit} consecutive no-discovery rounds.`
        : '';
      const candidateText = hasCandidateCount
        ? (candidateCount === 0
          ? formatEmptyProofDiscoveryMessage('Discovery')
          : `Discovery found ${candidateCount} ${candidateCount === 1 ? 'candidate' : 'candidates'} for this round.`)
        : 'The round finished its proof discovery and verification work.';
      const nextText = data.run_mode === 'loop_with_pruning' && data.next_round_automatic !== false
        ? (
          noDiscoveryLimit > 0
            ? ` The next round will start automatically; the loop continues until you press Stop or ${noDiscoveryLimit} consecutive rounds find no candidates.`
            : ' The next round will start automatically; the loop continues until you press Stop.'
        )
        : '';
      return `${roundLabel} complete. ${candidateText}${streakText}${nextText}`;
    }
    case 'proof_run_provider_resumed':
      return `${roundLabel} resumed after the provider pause.`;
    case 'proof_run_stopping':
      return 'Proof run is stopping after its active work drains.';
    case 'proof_run_stopped':
      return 'Proof run stopped.';
    case 'proof_run_provider_paused':
      return 'Proof run paused for provider credits.';
    case 'proof_run_repair_required':
      return data.last_error_summary || data.error_detail
        || 'Proof run needs provider, model, source, or runtime repair. Repair settings, then start a new proof loop.';
    case 'proof_run_terminal':
    case 'proof_run_failed':
      if (data.terminal_reason === 'consecutive_no_discovery_limit') {
        const limit = Number(data.no_discovery_round_limit || 10);
        return `Proof run completed after ${limit} consecutive rounds found no useful novel proof candidates. The search finished normally; start a new loop if you want to continue searching.`;
      }
      if (data.last_error_summary || data.error_detail) {
        return `Proof run ended: ${data.last_error_summary || data.error_detail}`;
      }
      return `Proof run ended${(data.terminal_reason || data.reason) ? `: ${data.terminal_reason || data.reason}` : '.'}`;
    case 'proof_prune_review_queued':
      return 'Proof solving continues while a non-destructive pruning review waits to start.';
    case 'proof_prune_review_started':
      return 'Proof solving continues while the pruning review examines the active proof context.';
    case 'proof_prune_proposed':
      return data.proposal?.action === 'no_prune'
        ? 'Rigor & Proofs proposed no pruning; keeping every proof is normal.'
        : `Rigor & Proofs proposed excluding ${data.proposal?.proof_id || 'one occurrence'} from this run’s later context.`;
    case 'proof_prune_validation_started':
      return 'Validator is independently reviewing the non-destructive pruning proposal.';
    case 'proof_prune_no_change':
      return `No proof was pruned; this is a normal review result${data.reason ? `: ${data.reason}` : '.'}`;
    case 'proof_prune_applied':
      return `Proof occurrence ${data.proof_id || ''} was excluded only from this owning run’s later context; its record and exports remain available.`;
    case 'proof_prune_rejected':
      return `Validator rejected the pruning proposal${data.reason ? `: ${data.reason}` : '.'}`;
    case 'proof_prune_stale':
      return `The pruning proposal became stale and made no change${data.reason ? `: ${data.reason}` : '.'}`;
    case 'proof_prune_provider_paused':
      return 'Pruning paused for provider credits; proof solving continues independently.';
    case 'proof_prune_repair_required':
      return 'Pruning needs provider or settings repair; healthy proof solving continues independently.';
    case 'proof_prune_error':
      return `Pruning failed without changing proof validity or storage${data.message ? `: ${data.message}` : '.'}`;
    default:
      return String(event || 'proof run').replaceAll('_', ' ');
  }
};

const isFailedProofRoundEvent = (event = '', data = {}) => (
  (event === 'proof_check_complete' && isProofCheckErrorEvent(data))
  || (
    event === 'proof_run_round_complete'
    && (data.round_outcome === 'error' || data.round_outcome === 'fatal_stop')
  )
);

export const getActivityIcon = (event = '', item = {}) => {
  if (isFailedProofRoundEvent(event, item?.data || item || {})) return '!';
  switch (event) {
    case 'solution_path_proposal_queued':
      return '+';
    case 'solution_path_proposal_reviewing':
      return '◎';
    case 'solution_path_updated':
      return '✓';
    case 'solution_path_proposal_rejected':
      return '✗';
    case 'solution_path_proposal_retry_queued':
      return '↺';
    case 'solution_path_proposal_user_repair_required':
      return '⚠';
    case 'solution_path_proposal_resumed':
      return '▶';
    case 'assistant_proof_pack_updated':
      return 'A';
    case 'assistant_proof_pack_failed':
      return '!';
    case 'brainstorm_submission_accepted':
    case 'submission_accepted':
    case 'compiler_acceptance':
    case 'outline_locked':
      return '✓';
    case 'system_started':
      return '▶';
    case 'system_stopped':
      return '■';
    case 'system_reset':
      return '↻';
    case 'new_submission':
      return '+';
    case 'brainstorm_submission_rejected':
    case 'submission_rejected':
    case 'compiler_rejection':
      return '✗';
    case 'rejection_feedback_notice':
      return 'i';
    case 'topic_selected':
      return '»';
    case 'topic_selection_rejected':
      return '⚠';
    case 'topic_exploration_started':
      return '◉';
    case 'topic_exploration_progress':
      return '◈';
    case 'topic_exploration_rejected':
      return '⚠';
    case 'topic_exploration_complete':
      return '✓';
    case 'paper_title_exploration_started':
      return '◉';
    case 'paper_title_exploration_progress':
      return '◈';
    case 'paper_title_exploration_complete':
      return '✓';
    case 'completion_review_started':
      return '◎';
    case 'hung_connection_alert':
      return '⧗';
    case MASTER_PROOF_EXPANSION_EVENT:
      return '⤢';
    case WOLFRAM_TOOL_USED_EVENT:
      return '∑';
    case MODEL_OUTPUT_NORMALIZED_EVENT:
      return 'ℹ';
    case MODEL_OUTPUT_CONTRACT_FAILED_EVENT:
    case VALIDATOR_OUTPUT_CONTRACT_FAILED_EVENT:
    case VALIDATOR_BATCH_INTERRUPTED_EVENT:
    case 'compiler_warning':
      return '⚠';
    case 'oauth_provider_usage_limited':
      return '⏳';
    case 'provider_retry_cooldown':
      return '↺';
    case 'provider_usage_limit_resumed':
      return '▶';
    case 'openai_codex_oauth_error':
    case 'oauth_provider_error':
    case 'subscription_provider_error':
    case 'sakana_fugu_error':
      return '⚠';
    case 'completion_review_result':
      return '□';
    case 'manual_paper_writing_triggered':
      return '▶';
    case 'brainstorm_hard_limit_reached':
      return '⊘';
    case 'paper_writing_started':
    case 'paper_writing_resumed':
      return '▬';
    case 'critique_phase_started':
      return '◎';
    case 'critique_progress':
      return '⊟';
    case 'self_review_appended':
      return '◈';
    case 'critique_phase_ended':
      return '✓';
    case 'compiler_decline':
      return '↷';
    case 'phase_transition':
      return '□';
    case 'paper_completed':
      return '⊟';
    case 'paper_redundancy_review':
      return '◇';
    case 'brainstorm_continuation_started':
      return '◎';
    case 'brainstorm_continuation_decided':
      return '⊞';
    case 'brainstorm_paper_limit_reached':
      return '⊘';
    case 'reference_selection_started':
      return '▭';
    case 'reference_selection_complete':
      return '✓';
    case 'director_goal_solved':
      return '★';
    case 'director_review_started':
    case 'director_decision':
      return '◈';
    case 'director_episode_started':
    case 'director_waiting':
      return '⟳';
    case 'director_verification_failed':
    case 'director_start_failed':
    case 'director_review_failed':
    case 'director_stopped':
      return '⚠';
    case 'auto_research_resumed':
    case 'autonomous_auto_resume_scheduled':
    case 'autonomous_auto_resume_started':
    case 'autonomous_auto_resume_failed':
      return '↻';
    case 'tier3_started':
      return '★';
    case 'tier3_result':
      return '⊟';
    case 'tier3_format_selected':
      return '▬';
    case 'tier3_volume_organized':
      return '▭';
    case 'tier3_chapter_started':
      return '✎';
    case 'tier3_chapter_complete':
      return '✓';
    case 'tier3_complete':
      return '◆';
    case 'tier3_rejection':
      return '⚠';
    case 'tier3_forced':
      return '▶';
    case 'tier3_phase_changed':
      return '↻';
    case 'tier3_paper_started':
      return '▬';
    case 'tier3_short_form_complete':
    case 'tier3_long_form_complete':
      return '✓';
    case 'final_answer_complete':
      return '◆';
    case 'proof_framing_decided':
      return 'P';
    case 'proof_check_started':
    case 'proof_run_started':
    case 'proof_run_queued':
    case 'proof_run_round_started':
      return '◌';
    case 'proof_run_stopping':
    case 'proof_run_stopped':
      return '■';
    case 'proof_run_provider_paused':
      return '⏳';
    case 'proof_run_repair_required':
    case 'proof_run_terminal':
    case 'proof_run_failed':
      return '!';
    case 'proof_retry_scheduled':
      return '↺';
    case 'proof_retry_started':
      return '↻';
    case 'proof_check_candidates_found':
      return '#';
    case 'proof_candidate_list_review_started':
      return '?';
    case 'proof_candidate_list_review_accepted':
      return '✓';
    case 'proof_candidate_list_review_rejected':
      return '×';
    case 'proof_candidate_list_review_interrupted':
      return '!';
    case 'proof_candidate_list_regeneration_started':
      return '↻';
    case 'proof_check_no_candidates':
      return '-';
    case 'smt_check_started':
      return 'S';
    case 'smt_check_error':
      return '!';
    case 'smt_check_complete':
      return 'Z';
    case 'proof_attempt_started':
      return '>';
    case 'master_proof_progress':
      return 'M';
    case 'proof_lean_accepted':
      return '>';
    case 'proof_novelty_assessment_started':
      return '?';
    case 'proof_integrity_rejected':
      return '⚠';
    case 'proof_attempt_failed':
    case 'proof_attempts_exhausted':
    case 'proof_truncation_recovery_exhausted':
      return '⚠';
    case 'context_overflow_error':
    case 'proof_context_overflow':
    case 'lean_workspace_repair_required':
      return '!';
    case 'proof_verified':
    case 'known_proof_verified':
    case 'proof_registration_duplicate':
    case 'proof_check_complete':
      return '✓';
    case 'novel_proof_discovered':
      return '◆';
    case 'proof_dependency_added':
      return '↗';
    case 'proof_prune_review_queued':
    case 'proof_prune_review_started':
    case 'proof_prune_proposed':
    case 'proof_prune_validation_started':
      return '◌';
    case 'proof_prune_no_change':
    case 'proof_prune_applied':
      return '✓';
    case 'proof_prune_rejected':
    case 'proof_prune_stale':
    case 'proof_prune_provider_paused':
    case 'proof_prune_repair_required':
    case 'proof_prune_error':
      return '!';
    case 'leanoj_started':
      return '▶';
    case 'leanoj_stopped':
      return '■';
    case 'leanoj_phase_changed':
    case 'leanoj_path_decided':
    case 'leanoj_path_validated':
    case 'leanoj_role_json_retrying':
    case 'leanoj_model_call_started':
    case 'leanoj_brainstorm_submitters_started':
    case 'leanoj_brainstorm_submission_queued':
    case 'leanoj_brainstorm_batch_validation_started':
    case 'leanoj_sufficiency_check_started':
    case 'leanoj_brainstorm_phase_limit_reached':
      return '□';
    case 'leanoj_skip_brainstorm_requested':
    case 'leanoj_brainstorm_skip_deferred':
    case 'leanoj_brainstorm_skipped':
    case 'leanoj_force_brainstorm_requested':
    case 'leanoj_brainstorm_forced':
      return '↷';
    case 'leanoj_recursive_brainstorm_started':
      return '◎';
    case 'leanoj_recursive_brainstorm_completed':
      return '✓';
    case 'leanoj_topic_validated':
    case 'leanoj_model_call_completed':
    case 'leanoj_brainstorm_accepted':
    case 'leanoj_sufficiency_checked':
    case 'leanoj_brainstorm_prune_applied':
    case 'leanoj_brainstorm_proof_verified':
    case 'leanoj_master_proof_edit_applied':
    case 'leanoj_final_verified':
      return '✓';
    case 'leanoj_brainstorm_rejected':
    case 'leanoj_brainstorm_submitter_failed':
    case 'leanoj_brainstorm_prune_rejected':
    case 'leanoj_brainstorm_prune_apply_failed':
    case 'leanoj_brainstorm_prune_error':
    case 'leanoj_brainstorm_proof_failed':
    case 'leanoj_brainstorm_proof_registration_failed':
    case 'leanoj_model_call_failed':
    case 'leanoj_master_proof_edit_rejected':
    case 'leanoj_final_attempt_failed':
    case 'leanoj_final_attempt_cycle_exhausted':
    case 'leanoj_master_proof_stuck':
    case 'leanoj_master_proof_progress_watchdog':
    case 'leanoj_error':
      return '✗';
    case 'leanoj_final_attempt_started':
      return '>';
    case 'leanoj_partial_proof_saved':
      return '▭';
    case 'leanoj_master_proof_initialized':
      return 'P';
    case 'leanoj_master_proof_edit_started':
    case 'leanoj_master_proof_edit_validation_started':
      return '✎';
    case 'leanoj_brainstorm_prune_review_complete':
      return '◇';
    default:
      return '•';
  }
};

export const getActivityClass = (event = '', item = {}) => {
  const data = item?.data || item || {};
  if (event === MASTER_PROOF_EVENT) {
    if (MASTER_PROOF_SUCCESS_KINDS.includes(data.kind)) return 'activity-success';
    if (MASTER_PROOF_REJECT_KINDS.includes(data.kind)) return 'activity-reject';
    return 'activity-info';
  }
  if (isFailedProofRoundEvent(event, data)) {
    return 'activity-warning';
  }
  if (event === 'proof_framing_decided' && data.unresolved) {
    return 'activity-warning';
  }
  if (event === 'leanoj_path_validated') {
    return data.validated === false ? 'activity-reject' : 'activity-success';
  }

  if (event === 'leanoj_sufficiency_checked') {
    return data.enough ? 'activity-success' : 'activity-info';
  }

  if (event === 'tier3_complete' || event === 'final_answer_complete') {
    return 'activity-tier3-complete';
  }

  if (event === 'director_goal_solved') {
    return 'activity-director-solved';
  }

  if (
    event === 'director_verification_failed'
    || event === 'director_start_failed'
    || event === 'director_review_failed'
    || event === 'director_stopped'
  ) {
    return 'activity-warning';
  }

  if (event === 'hung_connection_alert') {
    return 'activity-warning';
  }

  if (
    event === MASTER_PROOF_EXPANSION_EVENT
    || event === WOLFRAM_TOOL_USED_EVENT
    || event === MODEL_OUTPUT_NORMALIZED_EVENT
  ) {
    return 'activity-info';
  }

  if (
    MODEL_OUTPUT_CONTRACT_EVENTS.includes(event)
    || event === VALIDATOR_BATCH_INTERRUPTED_EVENT
    || event === 'compiler_warning'
  ) {
    return 'activity-warning';
  }

  if (event === 'oauth_provider_usage_limited') {
    return 'activity-warning';
  }

  if (event === 'provider_retry_cooldown') {
    return 'activity-warning';
  }

  if (event === 'provider_usage_limit_resumed') {
    return 'activity-success';
  }

  if (
    event === 'proof_run_provider_paused'
    || event === 'proof_run_repair_required'
    || event === 'proof_run_terminal'
    || event === 'proof_run_failed'
  ) {
    return 'activity-warning';
  }

  if (
    event === 'proof_run_round_complete'
    || event === 'proof_run_stopping'
    || event === 'proof_run_stopped'
  ) {
    return 'activity-info';
  }

  if (
    event === 'openai_codex_oauth_error'
    || event === 'oauth_provider_error'
    || event === 'subscription_provider_error'
    // Persisted notifications written before subscription providers shared one event.
    || event === 'sakana_fugu_error'
  ) {
    return 'activity-warning';
  }

  if (
    event === 'assistant_proof_pack_updated' ||
    event === 'proof_novelty_assessment_started' ||
    event === 'solution_path_proposal_queued' ||
    event === 'solution_path_proposal_reviewing'
  ) {
    return 'activity-info';
  }

  if (event === 'solution_path_updated') {
    return 'activity-success';
  }

  if (event === 'solution_path_proposal_rejected') {
    return 'activity-reject';
  }

  if (
    event === 'solution_path_proposal_retry_queued'
    || event === 'solution_path_proposal_user_repair_required'
  ) {
    return 'activity-warning';
  }

  if (event === 'solution_path_proposal_resumed') {
    return 'activity-info';
  }

  if (
    event.includes('accepted') ||
    event === 'compiler_acceptance' ||
    event === 'outline_locked' ||
    event === 'paper_completed' ||
    event === 'self_review_appended' ||
    event === 'topic_exploration_complete' ||
    event === 'paper_title_exploration_complete' ||
    event === 'tier3_chapter_complete' ||
    event === 'tier3_short_form_complete' ||
    event === 'tier3_long_form_complete' ||
    event === 'reference_selection_complete' ||
    event === 'proof_verified' ||
    event === 'proof_lean_accepted' ||
    event === 'novel_proof_discovered' ||
    event === 'known_proof_verified' ||
    event === 'proof_registration_duplicate' ||
    event === 'proof_check_complete' ||
    event === 'smt_check_complete' ||
    event === 'leanoj_model_call_completed' ||
    event === 'leanoj_recursive_brainstorm_completed' ||
    event === 'leanoj_topic_validated' ||
    event === 'leanoj_brainstorm_prune_applied' ||
    event === 'leanoj_brainstorm_proof_verified' ||
    event === 'leanoj_master_proof_edit_applied' ||
    event === 'leanoj_final_verified'
  ) {
    return 'activity-success';
  }

  if (
    event.includes('rejected') ||
    event === 'compiler_rejection' ||
    event === 'tier3_rejection' ||
    event === 'proof_attempt_failed' ||
    event === 'proof_attempts_exhausted' ||
    event === 'proof_truncation_recovery_exhausted' ||
    event === 'proof_candidate_list_review_interrupted' ||
    event === 'assistant_proof_pack_failed' ||
    event === 'proof_integrity_rejected' ||
    event === 'smt_check_error' ||
    event === 'context_overflow_error' ||
    event === 'proof_context_overflow' ||
    event === 'lean_workspace_repair_required' ||
    event === 'leanoj_brainstorm_rejected' ||
    event === 'leanoj_brainstorm_submitter_failed' ||
    event === 'leanoj_brainstorm_prune_rejected' ||
    event === 'leanoj_brainstorm_prune_apply_failed' ||
    event === 'leanoj_brainstorm_prune_error' ||
    event === 'leanoj_brainstorm_proof_failed' ||
    event === 'leanoj_brainstorm_proof_registration_failed' ||
    event === 'leanoj_model_call_failed' ||
    event === 'leanoj_master_proof_edit_rejected' ||
    event === 'leanoj_final_attempt_failed' ||
    event === 'leanoj_final_attempt_cycle_exhausted' ||
    event === 'leanoj_master_proof_stuck' ||
    event === 'leanoj_master_proof_progress_watchdog' ||
    event === 'leanoj_error'
  ) {
    return 'activity-reject';
  }

  if (event === 'rejection_feedback_notice') {
    return 'activity-info';
  }

  if (
    event.includes('review') ||
    event.includes('started') ||
    event.includes('resumed') ||
    event.includes('progress') ||
    event.includes('transition') ||
    event === 'new_submission' ||
    event === 'system_stopped' ||
    event === 'system_reset' ||
    event === 'manual_paper_writing_triggered' ||
    event === 'brainstorm_hard_limit_reached' ||
    event === 'tier3_forced' ||
    event === 'tier3_phase_changed' ||
    event === 'tier3_result' ||
    event === 'tier3_format_selected' ||
    event === 'tier3_volume_organized' ||
    event === 'topic_selected' ||
    event === 'reference_selection_started' ||
    event === 'compiler_decline' ||
    event === 'critique_phase_ended' ||
    event === 'brainstorm_continuation_decided' ||
    event === 'brainstorm_paper_limit_reached' ||
    event === 'proof_framing_decided' ||
    event === 'proof_retry_scheduled' ||
    event === 'proof_retry_started' ||
    event === 'proof_candidate_list_review_started' ||
    event === 'proof_candidate_list_review_interrupted' ||
    event === 'proof_candidate_list_regeneration_started' ||
    event === 'proof_check_candidates_found' ||
    event === 'proof_check_no_candidates' ||
    event === 'proof_attempt_started' ||
    event === 'smt_check_started' ||
    event === 'leanoj_started' ||
    event === 'leanoj_stopped' ||
    event === 'leanoj_phase_changed' ||
    event === 'leanoj_model_call_started' ||
    event === 'leanoj_recursive_brainstorm_started' ||
    event === 'leanoj_brainstorm_submitters_started' ||
    event === 'leanoj_brainstorm_submission_queued' ||
    event === 'leanoj_brainstorm_batch_validation_started' ||
    event === 'leanoj_sufficiency_check_started' ||
    event === 'leanoj_brainstorm_phase_limit_reached' ||
    event === 'leanoj_role_json_retrying' ||
    event === 'leanoj_skip_brainstorm_requested' ||
    event === 'leanoj_brainstorm_skip_deferred' ||
    event === 'leanoj_brainstorm_skipped' ||
    event === 'leanoj_force_brainstorm_requested' ||
    event === 'leanoj_brainstorm_forced' ||
    event === 'leanoj_path_decided' ||
    event === 'leanoj_partial_proof_saved' ||
    event === 'leanoj_master_proof_initialized' ||
    event === 'leanoj_master_proof_edit_started' ||
    event === 'leanoj_brainstorm_prune_review_complete' ||
    event === 'leanoj_final_attempt_started'
  ) {
    return 'activity-info';
  }

  return 'activity-neutral';
};

export const formatAssistantProofPackMessage = (data = {}) => {
  const total = Number.isFinite(Number(data.result_count)) ? Number(data.result_count) : 0;
  const max = Number.isFinite(Number(data.max_result_count)) ? Number(data.max_result_count) : 7;
  const local = Number.isFinite(Number(data.local_result_count)) ? Number(data.local_result_count) : 0;
  const synthetic = Number.isFinite(Number(data.syntheticlib4_result_count))
    ? Number(data.syntheticlib4_result_count)
    : 0;
  const target = String(data.target_kind || '').replace(/_/g, ' ') || 'current target';
  const phase = String(data.workflow_phase || '').replace(/_/g, ' ').trim();
  const phaseText = phase ? ` during ${phase}` : '';
  const rawSelectionMode = String(data.selection_mode || '').trim();
  const selectionMode = rawSelectionMode.replace(/_/g, ' ').trim();
  const assistantModel = String(data.assistant_model_id || '').trim();
  const assistantSelected = Boolean(String(data.assistant_role_id || assistantModel || '').trim());
  const selectorText = assistantSelected
    ? ` via Assistant${assistantModel ? ` (${assistantModel})` : ''}`
    : (selectionMode ? ` via ${selectionMode}` : '');
  const reviewedByCorpus = data.retrieval_observability?.deduped_distinct?.by_corpus || {};
  const reviewedSynthetic = Number(reviewedByCorpus.syntheticlib4 || 0);
  const reviewedLocal = Object.entries(reviewedByCorpus)
    .filter(([corpus]) => corpus !== 'syntheticlib4')
    .reduce((sum, [, count]) => sum + Number(count || 0), 0);
  const countsText = Object.keys(reviewedByCorpus).length
    ? `: reviewed ${reviewedLocal} local and ${reviewedSynthetic} SyntheticLib4; used ${local} local and ${synthetic} SyntheticLib4`
    : `: used ${local} local and ${synthetic} SyntheticLib4`;

  if (total === 0) {
    return `Assistant memory found no useful proofs for ${target}${phaseText}${selectorText}${countsText}`;
  }

  return `Assistant memory returned ${total}/${max} proofs for ${target}${phaseText}${selectorText}${countsText}`;
};

export const ASSISTANT_PROOF_PACK_EVENTS = new Set([
  'assistant_proof_pack_updated',
  'assistant_proof_pack_failed',
]);

export const ASSISTANT_PROOF_PACK_DUPLICATE_WINDOW_MS = 15000;

export const getAssistantProofPackDuplicateKey = (event = '', data = {}) => {
  if (!ASSISTANT_PROOF_PACK_EVENTS.has(event)) {
    return '';
  }
  return [
    event,
    data.target_hash || '',
    data.workflow_mode || '',
    data.target_kind || '',
    data.workflow_phase || '',
    data.source_type || '',
    data.source_id || '',
    data.assistant_role_id || '',
    data.assistant_model_id || '',
    data.result_count ?? '',
    data.max_result_count ?? '',
    data.local_result_count ?? '',
    data.syntheticlib4_result_count ?? '',
    data.candidate_count ?? '',
    data.shortlist_count ?? '',
    data.selection_mode || '',
    data.cooldown_kind || '',
    data.cooldown_stage ?? '',
    data.eligible_turns_remaining ?? '',
    data.batch_attempts ?? '',
    data.batch_size ?? '',
    data.reason || '',
    data.error_message || '',
    Array.isArray(data.warnings) ? data.warnings.join('|') : '',
  ].join('::');
};

const parseActivityTimestamp = (...values) => {
  for (const value of values) {
    if (!value) {
      continue;
    }
    const parsed = new Date(value).getTime();
    if (!Number.isNaN(parsed)) {
      return parsed;
    }
  }
  return NaN;
};

export const hasRecentAssistantProofPackDuplicate = (
  events = [],
  event = '',
  data = {},
  timestamp = new Date().toISOString(),
  windowMs = ASSISTANT_PROOF_PACK_DUPLICATE_WINDOW_MS
) => {
  const key = getAssistantProofPackDuplicateKey(event, data);
  if (!key) {
    return false;
  }
  const eventTime = parseActivityTimestamp(timestamp);
  const safeEventTime = Number.isNaN(eventTime) ? Date.now() : eventTime;
  return events.some((existing) => {
    const existingType = existing.event || existing.type || '';
    const existingData = existing.data || {};
    if (getAssistantProofPackDuplicateKey(existingType, existingData) !== key) {
      return false;
    }
    const existingTime = parseActivityTimestamp(
      existing.fullTimestamp,
      existing.timestamp,
      existing.data?._serverTimestamp
    );
    if (Number.isNaN(existingTime)) {
      return false;
    }
    return Math.abs(safeEventTime - existingTime) <= windowMs;
  });
};

export const formatAssistantProofPackEventMessage = (event = '', data = {}) => {
  const target = String(data.target_kind || '').replace(/_/g, ' ') || 'current target';
  const phase = String(data.workflow_phase || '').replace(/_/g, ' ').trim();
  const phaseText = phase ? ` during ${phase}` : '';
  const assistantModel = String(data.assistant_model_id || '').trim();
  const assistantSelected = Boolean(String(data.assistant_role_id || assistantModel || '').trim());
  const modelText = assistantSelected ? ` via Assistant${assistantModel ? ` (${assistantModel})` : ''}` : '';
  const observability = data.retrieval_observability || {};
  const reviewedByCorpus = observability.deduped_distinct?.by_corpus || {};
  const usedByCorpus = observability.final_selected?.by_corpus || {};
  const sumLocal = (counts) => Object.entries(counts)
    .filter(([corpus]) => corpus !== 'syntheticlib4')
    .reduce((sum, [, count]) => sum + Number(count || 0), 0);
  const counterText = Object.keys(reviewedByCorpus).length
    ? `: reviewed ${sumLocal(reviewedByCorpus)} local and ${Number(reviewedByCorpus.syntheticlib4 || 0)} SyntheticLib4; used ${sumLocal(usedByCorpus)} local and ${Number(usedByCorpus.syntheticlib4 || 0)} SyntheticLib4`
    : '';
  if (event === 'assistant_proof_pack_refresh_started') {
    return `Assistant memory refresh started for ${target}${phaseText}${modelText}`;
  }
  if (event === 'assistant_proof_pack_warning') {
    const warnings = Array.isArray(data.warnings) ? data.warnings.filter(Boolean).join('; ') : '';
    return `Assistant memory refresh warning for ${target}${phaseText}: ${warnings || 'proof-search support could not be refreshed'}`;
  }
  if (event === 'assistant_proof_pack_failed') {
    const detail = String(data.error_message || data.reason || '').trim();
    const failureText = detail ? `: ${detail}` : '';
    return withRouteIdentity(
      `Assistant memory model call failed for ${target}${phaseText}${modelText}${failureText}${counterText}`,
      data,
    );
  }
  if (event === 'assistant_proof_pack_stopped') {
    return `Assistant memory stopped (${data.reason || 'parent stopped'})`;
  }
  return formatAssistantProofPackMessage(data);
};

export const buildAutonomousProofProviderPauseActivity = (data = {}) => {
  const isCreditPause = data.reason === 'openrouter_credit_exhaustion';
  return {
    isCreditPause,
    message: withRouteIdentity(
      isCreditPause
        ? `Autonomous proof verification paused until OpenRouter credits are reset: ${data.message || data.source_id || 'provider credits exhausted'}`
        : `Autonomous proof verification paused for a transient provider error and will retry automatically: ${data.message || data.source_id || 'provider retry pending'}`,
      data,
    ),
  };
};
