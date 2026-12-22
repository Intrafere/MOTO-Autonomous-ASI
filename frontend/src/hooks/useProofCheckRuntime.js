import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  API_ERROR_KINDS,
  autonomousAPI,
  buildProofSourceKey,
  normalizeProofRunSnapshot,
} from '../services/api';
import { websocket } from '../services/websocket';
import {
  enabledCompetitionSecondaries,
  getStoredAutonomousSettings,
  settingsToAutonomousConfig,
} from '../utils/autonomousProfiles';
import {
  MANUAL_AGGREGATOR_PROOF_SOURCE_ID,
  MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID,
} from '../utils/manualProofSources';
import { isCloudAccessProvider } from '../utils/oauthProviders';
import { normalizeRoleTemperature } from '../utils/roleTemperature';
import { normalizeRoleMaxCallSeconds } from '../utils/roleMaxCallTime';
import { normalizeSuperchargeAcceptanceDepth } from '../utils/superchargeDepth';
import { isReplayedProofRunActivity } from '../utils/proofRunActivityRecovery';
import { proofSelectionStartRole } from '../utils/proofRunOverrides';

export {
  MANUAL_AGGREGATOR_PROOF_SOURCE_ID,
  MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID,
};
const PROOF_STATUS_STARTUP_POLL_MS = 30000;
const SESSION_REFRESH_MIN_INTERVAL_MS = 5000;
// Events after which the current Autonomous session may be a different one.
const SESSION_CHANGE_EVENTS = [
  'auto_research_started',
  'auto_research_resumed',
  'director_episode_started',
];

/**
 * The current Autonomous session, shared by every proof-check controller on the
 * page so they agree and ask the backend once. `known` is false until the first
 * answer; plain cards then claim no run that names a session.
 */
const sharedSession = {
  id: '',
  known: false,
  lastRefresh: 0,
  pending: null,
  // Bumped by every request; a forced refresh starts its own request, and answers
  // to requests older than the latest forced one are never published.
  generation: 0,
  forcedGeneration: 0,
  listeners: new Set(),
};

function publishSharedSession(id) {
  sharedSession.id = id;
  sharedSession.known = true;
  sharedSession.listeners.forEach((listener) => listener({ id, known: true }));
}

export function refreshSharedSession({ force = false } = {}) {
  if (typeof autonomousAPI.getCurrentSession !== 'function') {
    if (!sharedSession.known) publishSharedSession('');
    return Promise.resolve(sharedSession.id);
  }
  // A forced refresh follows a possible session switch, so an answer already on its
  // way may name the previous session: it never reuses that request.
  if (sharedSession.pending && !force) return sharedSession.pending;
  const now = Date.now();
  if (!force && sharedSession.known && now - sharedSession.lastRefresh < SESSION_REFRESH_MIN_INTERVAL_MS) {
    return Promise.resolve(sharedSession.id);
  }
  sharedSession.lastRefresh = now;
  const generation = ++sharedSession.generation;
  if (force) sharedSession.forcedGeneration = generation;
  const isCurrent = () => generation >= sharedSession.forcedGeneration;
  const pending = Promise.resolve()
    .then(() => autonomousAPI.getCurrentSession())
    .then((session) => {
      const id = session?.is_active && session?.session_id ? String(session.session_id) : '';
      if (!isCurrent()) return sharedSession.pending || sharedSession.id;
      publishSharedSession(id);
      return id;
    })
    .catch(() => (isCurrent() ? sharedSession.id : (sharedSession.pending || sharedSession.id)))
    .finally(() => {
      if (sharedSession.pending === pending) sharedSession.pending = null;
    });
  sharedSession.pending = pending;
  return pending;
}

function inferProofScope(sourceType, sourceId, requestedScope = null) {
  if (requestedScope) return requestedScope;
  if (
    (sourceType === 'brainstorm' && sourceId === MANUAL_AGGREGATOR_PROOF_SOURCE_ID)
    || (sourceType === 'paper' && sourceId === MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID)
  ) {
    return 'manual';
  }
  return 'autonomous';
}

function buildSourceKey(sourceType, sourceId, scope = null) {
  return buildProofSourceKey(inferProofScope(sourceType, sourceId, scope), sourceType, sourceId);
}

const TERMINAL_PROOF_RUN_STATUSES = new Set(['completed', 'error', 'stopped', 'repair_required']);
const NON_BUSY_PROOF_RUN_STATUSES = new Set([
  'completed',
  'error',
  'stopped',
  'repair_required',
]);
const PROOF_RUN_EVENTS = [
  'proof_run_queued',
  'proof_run_round_started',
  'proof_run_round_complete',
  'proof_run_provider_paused',
  'proof_run_provider_resumed',
  'proof_run_repair_required',
  'proof_run_terminal',
  'context_overflow_error',
  'proof_prune_review_queued',
  'proof_prune_review_started',
  'proof_prune_proposed',
  'proof_prune_validation_started',
  'proof_prune_provider_paused',
  'proof_prune_repair_required',
  'proof_prune_applied',
  'proof_prune_no_change',
  'proof_prune_rejected',
  'proof_prune_stale',
  'proof_prune_error',
  'proof_check_started',
  'proof_candidate_list_review_started',
  'proof_candidate_list_review_accepted',
  'proof_candidate_list_review_rejected',
  'proof_candidate_list_review_interrupted',
  'proof_candidate_list_regeneration_started',
  'proof_check_candidates_found',
  'proof_check_no_candidates',
  'proof_check_complete',
];

export function proofRunStatusLabel(run) {
  if (!run) return '';
  if (run.status === 'provider_paused') return 'Provider paused';
  if (run.status === 'repair_required') return 'Settings repair required';
  if (run.status === 'stopping') return 'Stopping';
  if (run.status === 'queued') return 'Queued';
  if (run.status === 'running') {
    return run.pruning_status && !['disabled', 'idle'].includes(run.pruning_status)
      ? `Running · pruning ${String(run.pruning_status).replaceAll('_', ' ')}`
      : 'Running';
  }
  return String(run.status || 'unknown').replaceAll('_', ' ');
}

export function mergeProofRun(current, incoming) {
  if (!incoming) return current;
  if (!current) return incoming;
  const currentGeneration = Number(current.lifecycle_generation || 0);
  const incomingGeneration = Number(incoming.lifecycle_generation || 0);
  if (incomingGeneration < currentGeneration) return current;
  if (
    incomingGeneration === currentGeneration
    && TERMINAL_PROOF_RUN_STATUSES.has(current.status)
    && !TERMINAL_PROOF_RUN_STATUSES.has(incoming.status)
  ) {
    // A finished generation never resumes, so a non-terminal snapshot is stale;
    // it may only fill fields the terminal record lacks, such as source identity.
    return { ...incoming, ...current };
  }
  return { ...current, ...incoming };
}

export function isProofRunBusy(run) {
  return Boolean(run && !NON_BUSY_PROOF_RUN_STATUSES.has(String(run.status || 'unknown')));
}

/**
 * Split an Autonomous `{session_id}:{item_id}` source ID (a brainstorm or paper of
 * one particular session, such as an earlier 24/7 Director episode), or null.
 */
export function splitSessionSourceId(sourceId) {
  const text = String(sourceId || '');
  const separator = text.indexOf(':');
  if (separator <= 0 || separator === text.length - 1) return null;
  return { sessionId: text.slice(0, separator), itemId: text.slice(separator + 1) };
}

/**
 * Which proof runs belong to one source card.
 *
 * Every Autonomous session numbers its brainstorms and papers from 1, so a plain
 * ID such as `topic_001` names a different brainstorm in each session. A check
 * started on a current-session card is queued under the plain ID and reports its
 * session as its `run_id`. So:
 * - a plain Autonomous card shows only runs of the current session (when known);
 * - a `{session_id}:{item_id}` card also shows plain-ID runs started while that
 *   session was current.
 */
export function proofRunSourceMatcher({
  scope,
  sourceType,
  sourceId,
  currentSessionId = '',
  currentSessionKnown = true,
}) {
  const resolvedScope = inferProofScope(sourceType, sourceId, scope);
  const sourceKey = buildProofSourceKey(resolvedScope, sourceType, sourceId);
  if (resolvedScope !== 'autonomous') {
    return (run) => run?.source_key === sourceKey;
  }
  const sessionSource = splitSessionSourceId(sourceId);
  if (sessionSource) {
    const plainKey = buildProofSourceKey(resolvedScope, sourceType, sessionSource.itemId);
    return (run) => run?.source_key === sourceKey
      || (run?.source_key === plainKey && run.run_id === sessionSource.sessionId);
  }
  if (!currentSessionKnown) {
    // Until the current session is known, a run naming a session may be another one's.
    return (run) => run?.source_key === sourceKey && !run.run_id;
  }
  if (!currentSessionId) {
    return (run) => run?.source_key === sourceKey;
  }
  return (run) => run?.source_key === sourceKey
    && (!run.run_id || run.run_id === currentSessionId);
}

export function selectSourceProofRun(runs, sourceKeyOrMatcher, preferredProofRunId = null) {
  const matches = typeof sourceKeyOrMatcher === 'function'
    ? sourceKeyOrMatcher
    : (run) => run?.source_key === sourceKeyOrMatcher;
  const matchingRuns = Object.values(runs || {})
    .filter((run) => matches(run))
    .sort((a, b) => (
      Number(b.lifecycle_generation || 0) - Number(a.lifecycle_generation || 0)
      || String(b.updated_at || '').localeCompare(String(a.updated_at || ''))
    ));
  if (preferredProofRunId) {
    const preferred = matchingRuns.find((run) => run.proof_run_id === preferredProofRunId);
    if (preferred) return preferred;
  }
  return matchingRuns.find((run) => !TERMINAL_PROOF_RUN_STATUSES.has(run.status))
    || matchingRuns[0]
    || null;
}

function normalizeProvider(provider) {
  if (provider === 'openrouter' || isCloudAccessProvider(provider)) {
    return provider;
  }
  return 'lm_studio';
}

function toPositiveInteger(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : null;
}

function readStoredJson(key) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : null;
  } catch (error) {
    console.warn(`Failed to read ${key}:`, error);
    return null;
  }
}

// Sends the saved temperature (null is Default). The backend leaves it out on
// routes that take none and still uses it if the role falls back to a local model.
// The saved Max call time (null is Off) is sent beside it.
function withRequestTemperature(role) {
  return {
    ...role,
    temperature: normalizeRoleTemperature(role.temperature),
    max_call_seconds: normalizeRoleMaxCallSeconds(role.max_call_seconds),
  };
}

function roleFromSubmitterConfig(config = {}) {
  return withRequestTemperature({
    provider: normalizeProvider(config.provider),
    model_id: config.modelId || config.model_id || '',
    openrouter_provider: config.openrouterProvider ?? config.openrouter_provider ?? null,
    openrouter_reasoning_effort: config.openrouterReasoningEffort ?? config.openrouter_reasoning_effort ?? 'auto',
    lm_studio_fallback_id: config.lmStudioFallbackId ?? config.lm_studio_fallback_id ?? null,
    context_window: toPositiveInteger(config.contextWindow ?? config.context_window),
    max_output_tokens: toPositiveInteger(config.maxOutputTokens ?? config.max_output_tokens),
    supercharge_enabled: Boolean(config.superchargeEnabled ?? config.supercharge_enabled),
    supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(config.superchargeAcceptanceDepth ?? config.supercharge_acceptance_depth),
    temperature: config.temperature ?? null,
    max_call_seconds: config.maxCallSeconds ?? config.max_call_seconds ?? null,
  });
}

function roleFromAggregatorValidatorSettings(settings = {}) {
  return withRequestTemperature({
    provider: normalizeProvider(settings.validatorProvider),
    model_id: settings.validatorModel || settings.validator_model || '',
    openrouter_provider: settings.validatorOpenrouterProvider ?? settings.validator_openrouter_provider ?? null,
    openrouter_reasoning_effort: settings.validatorOpenrouterReasoningEffort ?? settings.validator_openrouter_reasoning_effort ?? 'auto',
    lm_studio_fallback_id: settings.validatorLmStudioFallback ?? settings.validator_lm_studio_fallback ?? null,
    context_window: toPositiveInteger(settings.validatorContextSize ?? settings.validator_context_size),
    max_output_tokens: toPositiveInteger(settings.validatorMaxOutput ?? settings.validator_max_output_tokens),
    supercharge_enabled: Boolean(settings.validatorSuperchargeEnabled ?? settings.validator_supercharge_enabled),
    supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(settings.validatorSuperchargeAcceptanceDepth ?? settings.validator_supercharge_acceptance_depth),
    temperature: settings.validatorTemperature ?? settings.validator_temperature ?? null,
    max_call_seconds: settings.validatorMaxCallSeconds ?? settings.validator_max_call_seconds ?? null,
  });
}

function roleFromCompilerSettings(settings = {}, prefix) {
  return withRequestTemperature({
    provider: normalizeProvider(settings[`${prefix}Provider`]),
    model_id: settings[`${prefix}Model`] || '',
    openrouter_provider: settings[`${prefix}OpenrouterProvider`] ?? null,
    openrouter_reasoning_effort: settings[`${prefix}OpenrouterReasoningEffort`] ?? 'auto',
    lm_studio_fallback_id: settings[`${prefix}LmStudioFallback`] ?? null,
    context_window: toPositiveInteger(settings[`${prefix}ContextSize`]),
    max_output_tokens: toPositiveInteger(settings[`${prefix}MaxOutput`]),
    supercharge_enabled: Boolean(settings[`${prefix}SuperchargeEnabled`]),
    supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(settings[`${prefix}SuperchargeAcceptanceDepth`]),
    temperature: settings[`${prefix}Temperature`] ?? null,
    max_call_seconds: settings[`${prefix}MaxCallSeconds`] ?? null,
  });
}

function roleFromAutonomousConfig(config, rolePrefix, fallbackModelId = '') {
  return withRequestTemperature({
    provider: normalizeProvider(config[`${rolePrefix}_provider`]),
    model_id: config[`${rolePrefix}_model`] || fallbackModelId || '',
    openrouter_provider: config[`${rolePrefix}_openrouter_provider`] ?? null,
    openrouter_reasoning_effort: config[`${rolePrefix}_openrouter_reasoning_effort`] ?? 'auto',
    lm_studio_fallback_id: config[`${rolePrefix}_lm_studio_fallback`] ?? null,
    context_window: toPositiveInteger(config[`${rolePrefix}_context_window`]),
    max_output_tokens: toPositiveInteger(config[`${rolePrefix}_max_tokens`]),
    supercharge_enabled: Boolean(config[`${rolePrefix}_supercharge_enabled`]),
    supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(config[`${rolePrefix}_supercharge_acceptance_depth`]),
    temperature: config[`${rolePrefix}_temperature`] ?? null,
    max_call_seconds: config[`${rolePrefix}_max_call_seconds`] ?? null,
  });
}

function roleWithDefaults(role = {}, defaults = {}) {
  const hasExplicitModel = Boolean(role?.model_id);
  return {
    provider: hasExplicitModel ? role.provider : defaults.provider,
    model_id: role.model_id || defaults.model_id || '',
    openrouter_provider: hasExplicitModel ? (role.openrouter_provider ?? null) : (defaults.openrouter_provider ?? null),
    openrouter_reasoning_effort: hasExplicitModel
      ? (role.openrouter_reasoning_effort || 'auto')
      : (defaults.openrouter_reasoning_effort || 'auto'),
    lm_studio_fallback_id: hasExplicitModel
      ? (role.lm_studio_fallback_id ?? null)
      : (defaults.lm_studio_fallback_id ?? null),
    context_window: role.context_window || defaults.context_window || null,
    max_output_tokens: role.max_output_tokens || defaults.max_output_tokens || null,
    supercharge_enabled: hasExplicitModel
      ? Boolean(role.supercharge_enabled)
      : Boolean(defaults.supercharge_enabled),
    supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(hasExplicitModel
      ? role.supercharge_acceptance_depth
      : defaults.supercharge_acceptance_depth),
    // The role card always has its own temperature control, also while its model
    // falls back to the default role's, and Start requests send that value.
    temperature: role.temperature ?? null,
    max_call_seconds: normalizeRoleMaxCallSeconds(role.max_call_seconds),
  };
}

function roleFromAggregatorAssistantSettings(settings = {}, defaults = {}) {
  return roleWithDefaults({
    provider: normalizeProvider(settings.assistantProvider),
    model_id: settings.assistantModel || '',
    openrouter_provider: settings.assistantOpenrouterProvider ?? null,
    openrouter_reasoning_effort: settings.assistantOpenrouterReasoningEffort ?? 'auto',
    lm_studio_fallback_id: settings.assistantLmStudioFallback ?? null,
    context_window: toPositiveInteger(settings.assistantContextSize),
    max_output_tokens: toPositiveInteger(settings.assistantMaxOutput),
    supercharge_enabled: Boolean(settings.assistantSuperchargeEnabled),
    supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(settings.assistantSuperchargeAcceptanceDepth ?? settings.validatorSuperchargeAcceptanceDepth),
    temperature: normalizeRoleTemperature(settings.assistantTemperature),
    max_call_seconds: normalizeRoleMaxCallSeconds(settings.assistantMaxCallSeconds),
  }, defaults);
}

function competitionFromAutonomousConfig(config) {
  // Same shape Autonomous Start sends: backup proof models only while the switch is on.
  return {
    enabled: config.proof_competition?.enabled === true,
    secondaries: enabledCompetitionSecondaries(config.proof_competition).map((route) => withRequestTemperature({
      provider: normalizeProvider(route.provider),
      model_id: route.model_id || '',
      openrouter_provider: route.openrouter_provider ?? null,
      openrouter_reasoning_effort: route.openrouter_reasoning_effort ?? 'auto',
      lm_studio_fallback_id: route.lm_studio_fallback_id ?? null,
      context_window: toPositiveInteger(route.context_window),
      max_output_tokens: toPositiveInteger(route.max_output_tokens ?? route.max_tokens),
      supercharge_enabled: Boolean(route.supercharge_enabled),
      supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(route.supercharge_acceptance_depth),
      temperature: route.temperature ?? null,
      max_call_seconds: route.max_call_seconds ?? null,
    })),
  };
}

export function proofCompetitionConfigProblem(config) {
  const secondaries = config?.proof_competition?.secondaries || [];
  const index = secondaries.findIndex((route) => (
    !route.model_id.trim()
    || !route.context_window
    || !route.max_output_tokens
    || route.max_output_tokens >= route.context_window
  ));
  if (index < 0) return '';
  return `Secondary proof model ${index + 1} is incomplete. In Autonomous Settings, select its model and set `
    + 'positive context and output limits with output smaller than context, or remove it.';
}

export function buildCurrentProofRuntimeConfig() {
  try {
    const config = settingsToAutonomousConfig(getStoredAutonomousSettings());
    const rigor = roleFromAutonomousConfig(config, 'high_param');
    const validator = roleFromAutonomousConfig(config, 'validator');
    const assistant = roleWithDefaults(
      roleFromAutonomousConfig(config, 'assistant'),
      validator
    );
    return {
      brainstorm: rigor,
      paper: rigor,
      validator,
      assistant,
      proof_competition: competitionFromAutonomousConfig(config),
      // Saved model that selects proofs; blank lets Rigor & Proofs select them.
      ...(proofSelectionStartRole(config.proof_selection) ? {
        selection: proofSelectionStartRole(config.proof_selection),
      } : {}),
    };
  } catch (error) {
    console.warn('Failed to build current proof runtime config:', error);
    return null;
  }
}

export function buildManualAggregatorProofRuntimeConfig() {
  const settings = {
    ...(readStoredJson('aggregatorConfig') || {}),
    ...(readStoredJson('aggregator_settings') || {}),
  };
  const firstSubmitter = roleFromSubmitterConfig(settings.submitterConfigs?.[0]);
  const validator = roleFromAggregatorValidatorSettings(settings);
  const assistant = roleFromAggregatorAssistantSettings(settings, validator);
  return {
    brainstorm: firstSubmitter,
    paper: firstSubmitter,
    validator,
    assistant,
  };
}

export function buildManualCompilerProofRuntimeConfig() {
  const settings = readStoredJson('compiler_settings') || {};
  const rigor = roleFromCompilerSettings(settings, 'highParam');
  const validator = roleFromCompilerSettings(settings, 'validator');
  const assistant = roleWithDefaults(roleFromCompilerSettings(settings, 'assistant'), validator);
  return {
    brainstorm: rigor,
    paper: rigor,
    validator,
    assistant,
  };
}

export function buildProofRuntimeConfigForSource(sourceType, sourceId) {
  if (sourceType === 'brainstorm' && sourceId === MANUAL_AGGREGATOR_PROOF_SOURCE_ID) {
    return buildManualAggregatorProofRuntimeConfig();
  }
  if (sourceType === 'paper' && sourceId === MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID) {
    return buildManualCompilerProofRuntimeConfig();
  }
  return buildCurrentProofRuntimeConfig();
}

export function isProofRuntimeConfigComplete(config) {
  return Boolean(
    config?.brainstorm?.model_id &&
    config?.brainstorm?.context_window &&
    config?.brainstorm?.max_output_tokens &&
    config?.paper?.model_id &&
    config?.paper?.context_window &&
    config?.paper?.max_output_tokens &&
    config?.validator?.model_id &&
    config?.validator?.context_window &&
    config?.validator?.max_output_tokens &&
    (
      !config?.assistant?.model_id ||
      Boolean(config.assistant.context_window && config.assistant.max_output_tokens)
    )
  );
}

function hasProofRuntimeConfigForSource(sourceType, sourceId) {
  return isProofRuntimeConfigComplete(buildProofRuntimeConfigForSource(sourceType, sourceId));
}

function getLeanRuntimeUnavailableMessage(proofStatus) {
  if (!proofStatus?.lean4_enabled) {
    return 'Lean 4 proof checks are disabled.';
  }

  const version = (proofStatus.lean4_version || proofStatus.lean_version || '').trim().toLowerCase();
  const versionUnavailable = (
    version.includes('not found') ||
    version.includes('no such file') ||
    version.includes('not recognized')
  );
  if (versionUnavailable) {
    return 'Lean 4 executable is not available.';
  }
  // A retryable setup failure does not block checks: queuing one retries setup.
  if (proofStatus.workspace_state === 'failed' && !proofStatus.workspace_retry_available) {
    return proofStatus.workspace_error || 'Lean 4 workspace preparation failed.';
  }
  return '';
}

const LEAN_SETUP_RETRY_NOTICE = 'Starting a proof check retries Lean 4 setup first, so no restart is needed.';

/** Tooltip note when the last Lean setup failed but a new check will retry it. */
function getLeanSetupRetryNotice(proofStatus) {
  if (proofStatus?.workspace_state !== 'failed' || !proofStatus.workspace_retry_available) {
    return '';
  }
  const error = proofStatus.workspace_error || 'Lean 4 workspace preparation failed.';
  return `${error} ${LEAN_SETUP_RETRY_NOTICE}`;
}

function canUseLocalProofRuntimeConfig(proofStatus, sourceType, sourceId) {
  return (
    hasProofRuntimeConfigForSource(sourceType, sourceId) &&
    !getLeanRuntimeUnavailableMessage(proofStatus)
  );
}

export function useProofCheckRuntime() {
  const [proofStatus, setProofStatus] = useState(null);
  const [runtimeError, setRuntimeError] = useState('');
  const [activeChecks, setActiveChecks] = useState({});
  const [queuedChecks, setQueuedChecks] = useState({});
  const [proofRuns, setProofRuns] = useState({});
  const [runDiscoveryError, setRunDiscoveryError] = useState('');
  // The Autonomous session current cards belong to ('' when none).
  const [currentSession, setCurrentSession] = useState(() => ({
    id: sharedSession.id,
    known: sharedSession.known,
  }));
  const currentSessionRef = useRef(currentSession);
  currentSessionRef.current = currentSession;

  useEffect(() => {
    const listener = (next) => setCurrentSession(next);
    sharedSession.listeners.add(listener);
    setCurrentSession({ id: sharedSession.id, known: sharedSession.known });
    return () => {
      sharedSession.listeners.delete(listener);
    };
  }, []);

  const refreshCurrentSession = useCallback(
    (options) => refreshSharedSession(options),
    [],
  );

  useEffect(() => {
    const handleSessionChange = () => refreshSharedSession({ force: true });
    SESSION_CHANGE_EVENTS.forEach((eventName) => websocket.on(eventName, handleSessionChange));
    return () => {
      SESSION_CHANGE_EVENTS.forEach((eventName) => websocket.off(eventName, handleSessionChange));
    };
  }, []);

  const rememberRun = useCallback((runLike, fallback = {}) => {
    let incoming;
    try {
      incoming = normalizeProofRunSnapshot(runLike, fallback);
    } catch {
      return null;
    }
    setProofRuns((previous) => ({
      ...previous,
      [incoming.proof_run_id]: mergeProofRun(previous[incoming.proof_run_id], incoming),
    }));
    return incoming;
  }, []);

  const discoverProofRuns = useCallback(async () => {
    try {
      const response = await autonomousAPI.listProofRuns();
      setProofRuns((previous) => {
        const discovered = {};
        response.runs.forEach((run) => {
          discovered[run.proof_run_id] = mergeProofRun(previous[run.proof_run_id], run);
        });
        return discovered;
      });
      setRunDiscoveryError('');
      return response.runs;
    } catch (error) {
      const message = error.kind === API_ERROR_KINDS.OLD_CONTRACT
        ? 'Proof-run controls require a newer backend contract. Update MOTO, then reload.'
        : (error.message || 'Failed to discover proof runs');
      setRunDiscoveryError(message);
      return [];
    }
  }, []);

  const discoverSourceProofRuns = useCallback(async (sourceType, sourceId, scope = null) => {
    const resolvedScope = inferProofScope(sourceType, sourceId, scope);
    const response = await autonomousAPI.listProofRuns({
      scope: resolvedScope,
      sourceType,
      sourceId,
    });
    const remembered = response.runs.map((run) => rememberRun(run)).filter(Boolean);
    // A plain ID names a different source in each Autonomous session: only this
    // card's runs may be adopted.
    const session = currentSessionRef.current;
    const matches = proofRunSourceMatcher({
      scope: resolvedScope,
      sourceType,
      sourceId,
      currentSessionId: session.id,
      currentSessionKnown: session.known,
    });
    const ownRuns = remembered.filter((run) => matches(run));
    const preferredRun = response.preferred_proof_run_id
      ? ownRuns.find((run) => run.proof_run_id === response.preferred_proof_run_id)
      : null;
    if (!preferredRun && response.ambiguous && ownRuns.length > 1) {
      throw new Error(
        'Multiple proof runs match this source and no authoritative run could be selected. Refresh proof runs before starting another.',
      );
    }
    return preferredRun || selectSourceProofRun(
      Object.fromEntries(ownRuns.map((run) => [run.proof_run_id, run])),
      matches,
    );
  }, [rememberRun]);

  const refreshProofStatus = useCallback(async () => {
    try {
      const status = await autonomousAPI.getProofStatus();
      setProofStatus(status);
      setRuntimeError('');
      return status;
    } catch (err) {
      setRuntimeError(err.message || 'Failed to load proof status');
      return null;
    }
  }, []);

  useEffect(() => {
    refreshProofStatus();
    discoverProofRuns();
    refreshCurrentSession();
  }, [discoverProofRuns, refreshCurrentSession, refreshProofStatus]);

  useEffect(() => {
    const handleRefresh = () => {
      refreshProofStatus();
      discoverProofRuns();
      refreshCurrentSession();
    };
    const handleOnline = () => discoverProofRuns();

    window.addEventListener('focus', handleRefresh);
    window.addEventListener('online', handleOnline);
    document.addEventListener('visibilitychange', handleRefresh);

    return () => {
      window.removeEventListener('focus', handleRefresh);
      window.removeEventListener('online', handleOnline);
      document.removeEventListener('visibilitychange', handleRefresh);
    };
  }, [discoverProofRuns, refreshCurrentSession, refreshProofStatus]);

  useEffect(() => {
    const shouldPollProofStatus = (
      !proofStatus ||
      (proofStatus.lean4_enabled && Boolean(getLeanRuntimeUnavailableMessage(proofStatus)))
    );
    if (!shouldPollProofStatus) {
      return undefined;
    }

    const interval = setInterval(refreshProofStatus, PROOF_STATUS_STARTUP_POLL_MS);
    return () => clearInterval(interval);
  }, [proofStatus, refreshProofStatus]);

  useEffect(() => {
    const reconcileRunEvent = (data = {}) => {
      // Replayed history is feed-only; run state comes from fresh snapshots.
      if (isReplayedProofRunActivity(data)) return;
      const proofRunId = data.proof_run_id;
      if (!proofRunId) return;
      if (
        data.scope === 'autonomous'
        && data.run_id
        && data.run_id !== currentSessionRef.current.id
      ) {
        // A run of another session: the current session may have changed, so look
        // again (shared and throttled: old-episode runs keep sending events).
        refreshCurrentSession();
      }
      if (data.source_type && data.source_id) {
        const sourceKey = buildSourceKey(data.source_type, data.source_id, data.scope);
        if (data.status && data.status !== 'queued') {
          setQueuedChecks((previous) => {
            if (!previous[sourceKey]) return previous;
            const next = { ...previous };
            delete next[sourceKey];
            return next;
          });
        }
        if (NON_BUSY_PROOF_RUN_STATUSES.has(data.status)) {
          setActiveChecks((previous) => {
            if (!previous[sourceKey]) return previous;
            const next = { ...previous };
            delete next[sourceKey];
            return next;
          });
        }
      }
      setProofRuns((previous) => {
        const current = previous[proofRunId];
        const eventGeneration = Number(data.lifecycle_generation || 0);
        if (
          current
          && eventGeneration
          && eventGeneration < Number(current.lifecycle_generation || 0)
        ) {
          return previous;
        }
        const next = mergeProofRun(current, {
          ...(current || {}),
          ...data,
          // Proof-stage events name the source as stored in its session's proof
          // store (a plain topic ID); the run keeps the identity it was queued with.
          ...(current?.source_key ? {
            source_type: current.source_type,
            source_id: current.source_id,
            source_key: current.source_key,
          } : {}),
          proof_run_id: proofRunId,
          lifecycle_generation: eventGeneration || current?.lifecycle_generation || 1,
          status: data.status || current?.status || 'running',
        });
        return { ...previous, [proofRunId]: next };
      });
      autonomousAPI.getProofRun(proofRunId)
        .then((run) => rememberRun(run))
        .catch(() => {
          // The compact event remains useful if detail hydration races cleanup.
        });
    };
    PROOF_RUN_EVENTS.forEach((eventName) => websocket.on(eventName, reconcileRunEvent));
    return () => {
      PROOF_RUN_EVENTS.forEach((eventName) => websocket.off(eventName, reconcileRunEvent));
    };
  }, [refreshCurrentSession, rememberRun]);

  useEffect(() => {
    // Events of a registered proof run update that run (above), keyed by the source
    // it was queued with; these source-keyed states cover only unregistered checks.
    const isRegisteredRunEvent = (data) => Boolean(data?.proof_run_id);
    const unsubscribeStarted = websocket.on('proof_check_started', (data) => {
      if (isReplayedProofRunActivity(data) || isRegisteredRunEvent(data)) return;
      const sourceKey = buildSourceKey(data.source_type, data.source_id, data.scope);
      setActiveChecks((prev) => ({
        ...prev,
        [sourceKey]: {
          status: 'running',
          candidateCount: null,
        },
      }));
      setQueuedChecks((prev) => {
        if (!prev[sourceKey]) {
          return prev;
        }
        const next = { ...prev };
        delete next[sourceKey];
        return next;
      });
    });

    const unsubscribeCandidates = websocket.on('proof_check_candidates_found', (data) => {
      if (isReplayedProofRunActivity(data) || isRegisteredRunEvent(data)) return;
      const sourceKey = buildSourceKey(data.source_type, data.source_id, data.scope);
      setActiveChecks((prev) => ({
        ...prev,
        [sourceKey]: {
          status: 'running',
          candidateCount: data.count ?? null,
        },
      }));
    });

    const unsubscribeNoCandidates = websocket.on('proof_check_no_candidates', (data) => {
      if (isReplayedProofRunActivity(data) || isRegisteredRunEvent(data)) return;
      const sourceKey = buildSourceKey(data.source_type, data.source_id, data.scope);
      setActiveChecks((prev) => ({
        ...prev,
        [sourceKey]: {
          status: 'running',
          candidateCount: 0,
        },
      }));
    });

    const unsubscribeComplete = websocket.on('proof_check_complete', (data) => {
      if (isReplayedProofRunActivity(data)) return;
      const sourceKey = buildSourceKey(data.source_type, data.source_id, data.scope);
      if (data.run_mode === 'loop_with_pruning' && data.proof_run_id) {
        refreshProofStatus();
        return;
      }
      setActiveChecks((prev) => {
        if (!prev[sourceKey]) {
          return prev;
        }
        const next = { ...prev };
        delete next[sourceKey];
        return next;
      });
      setQueuedChecks((prev) => {
        if (!prev[sourceKey]) {
          return prev;
        }
        const next = { ...prev };
        delete next[sourceKey];
        return next;
      });
      refreshProofStatus();
    });

    return () => {
      unsubscribeStarted();
      unsubscribeCandidates();
      unsubscribeNoCandidates();
      unsubscribeComplete();
    };
  }, [refreshProofStatus]);

  const queueManualProofCheck = useCallback(async ({
    sourceType,
    sourceId,
    scope = null,
    runMode = 'one_round',
    proofModelOverride = null,
    selectionModelOverride = null,
    validatorModelOverride = null,
    restartMasterProofs = false,
    noDiscoveryRoundLimit = null,
    maxParallelCandidates = null,
  }) => {
    const resolvedScope = inferProofScope(sourceType, sourceId, scope);
    const sourceKey = buildSourceKey(sourceType, sourceId, resolvedScope);
    setQueuedChecks((prev) => ({
      ...prev,
      [sourceKey]: true,
    }));

    try {
      const proofRuntimeConfig = buildProofRuntimeConfigForSource(sourceType, sourceId);
      const competitionProblem = proofCompetitionConfigProblem(proofRuntimeConfig);
      if (competitionProblem) throw new Error(competitionProblem);
      const run = await autonomousAPI.runProofCheck({
        sourceType,
        sourceId,
        scope: resolvedScope,
        runMode,
        proofRuntimeConfig: isProofRuntimeConfigComplete(proofRuntimeConfig) ? proofRuntimeConfig : null,
        proofModelOverride,
        selectionModelOverride,
        validatorModelOverride,
        restartMasterProofs,
        noDiscoveryRoundLimit,
        maxParallelCandidates,
      });
      rememberRun(run);
      return run;
    } catch (err) {
      if (err?.kind === API_ERROR_KINDS.AMBIGUOUS_TRANSPORT) {
        const recovered = await discoverSourceProofRuns(sourceType, sourceId, resolvedScope);
        if (recovered) return recovered;
      }
      throw err;
    } finally {
      setQueuedChecks((prev) => {
        if (!prev[sourceKey]) {
          return prev;
        }
        const next = { ...prev };
        delete next[sourceKey];
        return next;
      });
    }
  }, [discoverSourceProofRuns, rememberRun]);

  const getSourceState = useCallback((sourceType, sourceId, scope = null) => {
    const sourceKey = buildSourceKey(sourceType, sourceId, scope);
    const run = selectSourceProofRun(proofRuns, proofRunSourceMatcher({
      scope,
      sourceType,
      sourceId,
      currentSessionId: currentSession.id,
      currentSessionKnown: currentSession.known,
    }));
    if (run) {
      return {
        ...run,
        candidateCount: run.candidateCount ?? null,
        statusLabel: proofRunStatusLabel(run),
      };
    }
    if (activeChecks[sourceKey]) {
      return activeChecks[sourceKey];
    }
    if (queuedChecks[sourceKey]) {
      return {
        status: 'queued',
        candidateCount: null,
      };
    }
    return null;
  }, [activeChecks, currentSession, proofRuns, queuedChecks]);

  const isSourceBusy = useCallback((sourceType, sourceId) => {
    const state = getSourceState(sourceType, sourceId);
    return isProofRunBusy(state);
  }, [getSourceState]);

  const controlProofRun = useCallback(async (action, runOrId, generation = null) => {
    const run = typeof runOrId === 'string' ? proofRuns[runOrId] : runOrId;
    const proofRunId = typeof runOrId === 'string' ? runOrId : runOrId?.proof_run_id;
    const expectedGeneration = generation ?? run?.lifecycle_generation;
    if (!proofRunId || !expectedGeneration) {
      throw new Error('Proof run identity or lifecycle generation is missing. Refresh and try again.');
    }
    try {
      if (action !== 'stop') throw new Error(`Unsupported proof run action: ${action}`);
      const next = await autonomousAPI.stopProofRun(proofRunId, expectedGeneration);
      rememberRun(next);
      return next;
    } catch (error) {
      if (error?.kind === API_ERROR_KINDS.CONFLICT || error?.status === 409) {
        try {
          const authoritative = await autonomousAPI.getProofRun(proofRunId);
          rememberRun(authoritative);
        } catch {
          await discoverProofRuns();
        }
      }
      throw error;
    }
  }, [discoverProofRuns, proofRuns, rememberRun]);

  const currentProofRuntimeConfig = buildCurrentProofRuntimeConfig();
  const hasCurrentProofRuntimeConfig = isProofRuntimeConfigComplete(currentProofRuntimeConfig);
  const currentLocalRuntimeReady = hasCurrentProofRuntimeConfig && !getLeanRuntimeUnavailableMessage(proofStatus);

  const canQueueManualProofCheck = useCallback((sourceType, sourceId) => Boolean(
    proofStatus?.lean4_enabled &&
    (proofStatus?.manual_check_ready || canUseLocalProofRuntimeConfig(proofStatus, sourceType, sourceId))
  ), [proofStatus]);

  const getManualCheckReason = useCallback((sourceType, sourceId) => {
    if (!proofStatus) {
      return 'Loading proof runtime status...';
    }
    if (!proofStatus.lean4_enabled) {
      return 'Lean 4 proof checks are disabled.';
    }
    if (!proofStatus.manual_check_ready) {
      const localRuntimeConfig = hasProofRuntimeConfigForSource(sourceType, sourceId);
      const runtimeMessage = getLeanRuntimeUnavailableMessage(proofStatus);
      if (localRuntimeConfig && runtimeMessage) {
        return runtimeMessage;
      }
      if (!localRuntimeConfig) {
        return proofStatus.manual_check_message || 'Manual proof checks are not ready yet.';
      }
    }
    return getLeanSetupRetryNotice(proofStatus);
  }, [proofStatus]);

  const manualCheckReason = useMemo(() => {
    if (!proofStatus) {
      return 'Loading proof runtime status...';
    }
    if (!proofStatus.lean4_enabled) {
      return 'Lean 4 proof checks are disabled.';
    }
    if (!proofStatus.manual_check_ready) {
      const runtimeMessage = getLeanRuntimeUnavailableMessage(proofStatus);
      if (hasCurrentProofRuntimeConfig && runtimeMessage) {
        return runtimeMessage;
      }
      if (!hasCurrentProofRuntimeConfig) {
        return proofStatus.manual_check_message || 'Manual proof checks are not ready yet.';
      }
    }
    return getLeanSetupRetryNotice(proofStatus);
  }, [proofStatus, hasCurrentProofRuntimeConfig]);

  return {
    proofStatus,
    runtimeError,
    runDiscoveryError,
    proofRuns: Object.values(proofRuns),
    refreshProofStatus,
    discoverProofRuns,
    discoverSourceProofRuns,
    queueManualProofCheck,
    controlProofRun,
    stopProofRun: (run, generation) => controlProofRun('stop', run, generation),
    getSourceState,
    isSourceBusy,
    canQueueManualProofCheck,
    getManualCheckReason,
    manualCheckEnabled: Boolean(
      proofStatus?.lean4_enabled &&
      (proofStatus?.manual_check_ready || currentLocalRuntimeReady)
    ),
    manualCheckReason,
  };
}
