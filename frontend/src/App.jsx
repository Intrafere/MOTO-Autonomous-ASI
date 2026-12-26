import ProofCompetitionBenchmarkReport from './components/autonomous/ProofCompetitionBenchmarkReport';
import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import AggregatorInterface from './components/aggregator/AggregatorInterface';
import AggregatorSettings from './components/aggregator/AggregatorSettings';
import AggregatorLogs from './components/aggregator/AggregatorLogs';
import LiveResults from './components/aggregator/LiveResults';
import CompilerInterface from './components/compiler/CompilerInterface';
import CompilerSettings from './components/compiler/CompilerSettings';
import CompilerLogs from './components/compiler/CompilerLogs';
import LivePaper from './components/compiler/LivePaper';
import {
  AutonomousResearchInterface,
  BrainstormList,
  PaperLibrary,
  Stage1BrainstormHistory,
  Stage2PaperHistory,
  AutonomousResearchSettings,
  AutonomousResearchLogs,
  FinalAnswerView,
  FinalAnswerLibrary,
  MathematicalProofs,
  ProofLibrary
} from './components/autonomous';
import {
  LeanOJBrainstorms,
  LeanOJInterface,
  LeanOJLogs,
  LeanOJMasterProof,
  LeanOJMathematicalProofs,
  LeanOJProofLibrary,
  LeanOJSettings,
} from './components/leanoj';
import WorkflowPanel from './components/WorkflowPanel';
import SolutionPathModal from './components/SolutionPathModal';
import { solutionPathEventMatches } from './utils/solutionPathPresentation';
import { reconcileAutonomousLifecycle } from './utils/workflowLifecycle';
import { getNoveltyGroupSize } from './utils/proofPresentation';
import { MANUAL_AGGREGATOR_PROOF_SOURCE_ID } from './utils/manualProofSources';
import { normalizeRoleTemperature } from './utils/roleTemperature';
import { normalizeRoleMaxCallSeconds } from './utils/roleMaxCallTime';
import {
  DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
  normalizeSuperchargeAcceptanceDepth,
} from './utils/superchargeDepth';
import BoostControlModal from './components/BoostControlModal';
import StartupProviderSetupModal from './components/StartupProviderSetupModal';
import StartupDisclaimerModal from './components/StartupDisclaimerModal';
import OpenRouterApiKeyModal from './components/OpenRouterApiKeyModal';
import ConnectivityPanel from './components/ConnectivityPanel';
import SyntheticLib4AccessModal from './components/SyntheticLib4AccessModal';
import SyntheticLib4DeveloperWorkspace from './components/SyntheticLib4DeveloperWorkspace';
import useSyntheticLibPrivateSurface from './hooks/useSyntheticLibPrivateSurface';
import useDeveloperModeShortcut from './hooks/useDeveloperModeShortcut';
import WolframAlphaAccessModal from './components/WolframAlphaAccessModal';
import LMStudioConnectivityModal from './components/LMStudioConnectivityModal';
import VllmConnectivityModal from './components/VllmConnectivityModal';
import OpenAICompatibleModal from './components/OpenAICompatibleModal';
import AgentConversationMemoryModal from './components/AgentConversationMemoryModal';
import AutoTranslateProvider from './components/translation/AutoTranslateProvider';
import AutoTranslateModal, { TranslationDeveloperModesGate } from './components/translation/AutoTranslateModal';
import { useAutoTranslate } from './hooks/useAutoTranslate';
import OpenRouterPrivacyWarningModal from './components/OpenRouterPrivacyWarningModal';
import CritiqueNotificationStack from './components/CritiqueNotificationStack';
import ProofNotificationStack from './components/autonomous/ProofNotificationStack';
import DirectorSolvedNotificationStack, { directorSolvedKey } from './components/autonomous/DirectorSolvedNotificationStack';
import DirectorEpisodeHistory, { earlierSessionOfSelection } from './components/autonomous/DirectorEpisodeHistory';
import DirectorSolutionModal from './components/autonomous/DirectorSolutionModal';
import CreditExhaustionNotificationStack from './components/CreditExhaustionNotificationStack';
import CodexOAuthNotificationStack from './components/CodexOAuthNotificationStack';
import ModelErrorNotificationStack from './components/ModelErrorNotificationStack';
import UpdateNotificationBanner from './components/UpdateNotificationBanner';
import WhatsNewModal from './components/WhatsNewModal';
import SaveRestartControl from './components/SaveRestartControl';
import useWhatsNew from './hooks/useWhatsNew';
import PaperCritiqueModal from './components/PaperCritiqueModal';
import intrafereLogoMark from './assets/brand/intrafere-logo-no-text.png';
import { websocket } from './services/websocket';
import { installProofRunActivityRecovery } from './utils/proofRunActivityRecovery';
import {
  API_ERROR_KINDS,
  api,
  autonomousAPI,
  cloudAccessAPI,
  compilerAPI,
  connectivityAPI,
  leanojAPI,
  openRouterAPI,
  translationAPI,
  vllmAPI,
} from './services/api';
import {
  LM_STUDIO_STARTUP_CHOICE,
  VLLM_STARTUP_CHOICE,
  STARTUP_PROVIDER_CHOICE_STORAGE_KEY,
  mergeAutonomousConfig,
  validateAutonomousConfig,
  getAutonomousConfigIssues,
  AUTONOMOUS_SETTINGS_INVALID,
  applyLmStudioStartupDefaults,
  applyVllmStartupDefaults,
  getStoredAutonomousSettings,
  settingsToAutonomousConfig,
  persistAutonomousSettings,
  enabledCompetitionSecondaries,
  buildDirectorStartFields,
} from './utils/autonomousProfiles';
import {
  getStoredLeanOJSettings,
  persistLeanOJSettings,
} from './utils/leanojProfiles';
import { normalizeProofSelection, proofSelectionStartRole } from './utils/proofRunOverrides';
import { normalizeFeaturesPayload } from './utils/featureCapabilities';
import {
  DEFAULT_CONTEXT_WINDOW,
  DEFAULT_MAX_OUTPUT_TOKENS,
} from './utils/openRouterSelection';
import {
  CLOUD_ACCESS_PROVIDERS,
  CLOUD_SUBSCRIPTION_PROVIDERS,
  VLLM_PROVIDER,
  getCloudAccessProvider,
  isCloudAccessProvider,
  isCustomEndpointProvider,
  isLocalServerProvider,
} from './utils/oauthProviders';
import { resolveOpenRouterKeyPresence } from './utils/credentialProviderRefresh';
import {
  formatContextOverflowActivityMessage,
  formatAssistantProofPackEventMessage,
  formatEmptyProofDiscoveryMessage,
  formatProofRunEventMessage,
  formatMasterProofMessage,
  formatProofAttemptStartedMessage,
  formatProofName,
  formatProviderUsageLimitActivityMessage,
  formatProviderUsageLimitResumedMessage,
  formatProviderRetryCooldownMessage,
  formatAutoResumeEventMessage,
  DIRECTOR_EVENTS,
  formatDirectorEventMessage,
  formatSolutionPathEventMessage,
  buildAutonomousProofProviderPauseActivity,
  buildRejectionFeedbackNoticeActivity,
  hasRecentAssistantProofPackDuplicate,
  hasRecentProofActivityDuplicate,
  isProviderUsageLimitActive,
  shouldShowProviderUsageLimitPopup,
  shouldAddRejectionFeedbackNotice,
  formatHungConnectionMessage,
  withRouteIdentity,
  masterProofCountNote,
  proofCandidatesFoundText,
  MASTER_PROOF_EXPANSION_EVENT,
  WOLFRAM_TOOL_USED_EVENT,
  formatWolframToolUsedMessage,
  formatMasterProofExpansionMessage,
  MODEL_OUTPUT_NORMALIZED_EVENT,
  formatModelOutputNormalizedMessage,
  MODEL_OUTPUT_CONTRACT_EVENTS,
  VALIDATOR_OUTPUT_CONTRACT_FAILED_EVENT,
  VALIDATOR_BATCH_INTERRUPTED_EVENT,
  formatModelOutputContractFailedMessage,
  formatValidatorBatchInterruptedMessage,
  formatProofFramingDecidedMessage,
  formatProofCheckCompleteText,
} from './utils/activityStyles';
import {
  compactLiveActivityEvent,
  isProviderNotificationDismissed,
  MAX_LIVE_ACTIVITY_EVENTS,
  persistDismissedProviderNotificationId,
  readPersistedLiveActivity,
  selectModelOutputNormalizedActivity,
  shouldRecordWorkflowStoppedActivity,
} from './utils/liveActivityPersistence';
import {
  appendUniqueActivityEvents,
  hasRecentActivityDuplicate,
  normalizeActivityEvent,
} from './utils/activityNormalization';
import {
  canStorePromptDraftInLocalStorage,
  readPromptDraftSync,
  removePromptDraft,
  savePromptDraft,
} from './utils/promptDraftStorage';
import {
  DEFAULT_EMPTY_PROOF_FEEDBACK,
  LEAN_WORKSPACE_REPAIR_REASON,
  buildLeanWorkspaceRepairNotification,
  formatLeanWorkspaceRepairActivity,
  formatProofLeanResponse,
} from './utils/proofLeanResponse';
import { readBooleanStorage } from './utils/safeStorage';
import {
  getSyntheticLibPresentation,
} from './utils/syntheticLibPresentation';

const DEVELOPER_MODE_STORAGE_KEY = 'developerModeSettingsEnabled';
const AGGREGATOR_PROMPT_STORAGE_KEY = 'aggregator_user_prompt';
const DEPRECATED_SCREEN_STATE_STORAGE_KEYS = [
  'appMode',
  'singlePaperWriterExpanded',
  'autonomousActiveTab',
  'completedWorksSubTab',
  'manualActiveTab',
  'leanojActiveTab',
];
const EMBEDDING_MODEL_HINTS = ['embed', 'embedding', 'nomic', 'bge', 'e5', 'gte'];
const AUTONOMOUS_ROLE_PREFIXES = ['validator', 'assistant', 'writer', 'high_param'];
const HIGH_SCORE_CRITIQUE_THRESHOLD = 6.25;
const SEEN_HIGH_SCORE_CRITIQUES_STORAGE_KEY = 'seenHighScoreCritiqueNotifications';
const DISMISSED_DIRECTOR_SOLVED_STORAGE_KEY = 'dismissedDirectorSolvedNotifications';
const MAX_DISMISSED_DIRECTOR_SOLVED = 50;
const MAX_SEEN_HIGH_SCORE_CRITIQUES = 500;
const AUTONOMOUS_LIVE_ACTIVITY_STORAGE_KEY = 'autonomous_live_activity_events';
const LEANOJ_LIVE_ACTIVITY_STORAGE_KEY = 'leanoj_live_activity_events';
// Aggregator and Compiler provider rows are recovered from durable backend
// notifications; only model-output normalization rows, which have no backend
// recovery, are kept in browser storage for those two feeds.
const AGGREGATOR_MODEL_OUTPUT_ACTIVITY_STORAGE_KEY = 'aggregator_model_output_activity_events';
const COMPILER_MODEL_OUTPUT_ACTIVITY_STORAGE_KEY = 'compiler_model_output_activity_events';
const MAX_PROOF_NOTIFICATIONS = 20;
const UPDATE_NOTICE_POLL_INTERVAL_MS = 4 * 60 * 60 * 1000;
const DEFAULT_CAPABILITIES = Object.freeze({
  genericMode: false,
  lmStudioEnabled: true,
  pdfDownloadAvailable: true,
  autonomousDirectorAvailable: true,
  saveRestartAvailable: false,
  ...Object.fromEntries(CLOUD_ACCESS_PROVIDERS.map((provider) => [provider.capabilityKey, true])),
  syntheticLibProductState: undefined,
  version: '',
  buildCommit: '',
  updateChannel: 'main',
  apiContractVersion: '',
});
const STARTUP_CLOUD_ACCESS_REASONS = new Set(['startup_setup', 'startup_codex_oauth', 'startup_oauth']);

// Hands App the provider's stable status refresh without subscribing App itself
// to translation status changes, which would re-render the whole shell.
function AutoTranslateRefreshBridge({ refreshRef }) {
  const { refreshStatus } = useAutoTranslate();
  useEffect(() => {
    refreshRef.current = refreshStatus;
    return () => {
      if (refreshRef.current === refreshStatus) {
        refreshRef.current = null;
      }
    };
  }, [refreshRef, refreshStatus]);
  return null;
}

function hasConfiguredCloudAccessProvider(cloudStatus = {}) {
  return CLOUD_SUBSCRIPTION_PROVIDERS.some((provider) => Boolean(cloudStatus.providers?.[provider.id]?.configured));
}

// vLLM can be the only startup provider when it serves both a chat model and an
// embedding model (RAG embeddings need no other provider then).
function isVllmStartupReady(vllmStatus) {
  return Boolean(
    vllmStatus?.configured
    && vllmStatus?.available
    && vllmStatus?.has_usable_chat_model
    && vllmStatus?.embedding_ready
  );
}

function describeVllmStartupGap(vllmStatus) {
  if (!vllmStatus?.configured) {
    return 'vLLM is not set up yet. Add your vLLM server address, then try again.';
  }
  if (!vllmStatus.available) {
    return `The saved vLLM servers are not answering${vllmStatus.error ? `: ${vllmStatus.error}` : '.'} Start them, then try again.`;
  }
  if (!vllmStatus.embedding_ready) {
    return 'vLLM is running, but no embedding model is set up. Start a vLLM server for an embedding model (for example nomic-ai/nomic-embed-text-v1.5), add it in the vLLM setup, then try again.';
  }
  return 'vLLM is running, but no chat model was detected. Start a vLLM server for a chat model, add it in the vLLM setup, then try again.';
}

function readDeveloperModeEnabled() {
  return localStorage.getItem(DEVELOPER_MODE_STORAGE_KEY) === 'true';
}

function getHighScoreCritiqueNotificationKey(paperId, averageRating, paperType = 'autonomous_paper') {
  const rating = Number(averageRating);
  if (!paperId || !Number.isFinite(rating)) {
    return null;
  }
  const baseKey = `${paperId}:${rating.toFixed(1)}`;
  return paperType && paperType !== 'autonomous_paper' ? `${paperType}:${baseKey}` : baseKey;
}

function getCritiquePaperType(data = {}) {
  const explicitType = String(data.paper_type || data.critique_type || '').toLowerCase();
  if (explicitType === 'compiler_paper' || explicitType === 'manual_paper') {
    return 'compiler_paper';
  }
  if (explicitType === 'autonomous_paper') {
    return 'autonomous_paper';
  }

  const scope = String(data.scope || data.source_scope || '').toLowerCase();
  const sourceId = String(data.source_id || '');
  if (
    scope === 'manual'
    || sourceId === 'manual_compiler_current'
    || sourceId.startsWith('manual_compiler')
  ) {
    return 'compiler_paper';
  }

  return 'autonomous_paper';
}

function readSeenHighScoreCritiques() {
  if (typeof window === 'undefined') {
    return new Set();
  }

  try {
    const raw = window.localStorage.getItem(SEEN_HIGH_SCORE_CRITIQUES_STORAGE_KEY);
    const values = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(values) ? values.filter(value => typeof value === 'string') : []);
  } catch (error) {
    console.warn('Could not read seen high-score critique notifications:', error);
    return new Set();
  }
}

function persistSeenHighScoreCritiques(seenSet) {
  if (typeof window === 'undefined') {
    return;
  }

  try {
    const values = Array.from(seenSet).slice(-MAX_SEEN_HIGH_SCORE_CRITIQUES);
    window.localStorage.setItem(SEEN_HIGH_SCORE_CRITIQUES_STORAGE_KEY, JSON.stringify(values));
  } catch (error) {
    console.warn('Could not save seen high-score critique notifications:', error);
  }
}

function readDismissedDirectorSolved() {
  if (typeof window === 'undefined') return new Set();
  try {
    const raw = window.localStorage.getItem(DISMISSED_DIRECTOR_SOLVED_STORAGE_KEY);
    const values = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(values) ? values.filter(value => typeof value === 'string') : []);
  } catch {
    return new Set();
  }
}

function persistDismissedDirectorSolved(dismissedSet) {
  if (typeof window === 'undefined') return;
  try {
    const values = Array.from(dismissedSet).slice(-MAX_DISMISSED_DIRECTOR_SOLVED);
    window.localStorage.setItem(DISMISSED_DIRECTOR_SOLVED_STORAGE_KEY, JSON.stringify(values));
  } catch (error) {
    console.warn('Could not save dismissed research goal notifications:', error);
  }
}

function getProviderNotificationKey(data = {}) {
  if (data.notification_key) {
    return String(data.notification_key);
  }
  const provider = data.provider || 'oauth';
  const roleId = data.role_id || provider;
  const reason = data.reason || 'provider_error';
  const model = data.model || '*';
  return [provider, roleId, reason, model]
    .map(value => String(value || '').replace(/:/g, '_'))
    .join(':');
}

function buildOAuthProviderNotification(data = {}, fallbackProvider = 'oauth') {
  const provider = data.provider || fallbackProvider;
  const roleId = data.role_id || provider;
  const reason = data.reason || 'unrecoverable_oauth_error';
  const notificationKey = getProviderNotificationKey({ ...data, provider, role_id: roleId, reason });
  return {
    id: `oauth_provider_${notificationKey}`,
    notification_key: notificationKey,
    provider,
    provider_label: data.provider_label || getCloudAccessProvider(provider)?.label || 'OAuth provider',
    role_id: roleId,
    model: data.model,
    reason,
    message: reason === 'usage_limit_reached'
      ? formatProviderUsageLimitActivityMessage(data, data.provider_label)
      : (
        data.message
        || `Check your ${provider === 'openai_codex_oauth' ? 'OpenAI Codex' : 'OAuth provider'} connection, sign in again, and retry.`
      ),
    timestamp: data.created_at || data._serverTimestamp || data.timestamp || new Date().toISOString(),
    cooldown_until: data.cooldown_until,
    resets_at: data.resets_at,
    fallback_model: data.fallback_model,
  };
}

async function addOAuthProviderNotification(setNotifications, data = {}, fallbackProvider = 'oauth') {
  if (data.reason === 'usage_limit_reached' && !shouldShowProviderUsageLimitPopup(data)) {
    return;
  }
  const notification = buildOAuthProviderNotification(data, fallbackProvider);
  if (await isProviderNotificationDismissed(notification.notification_key)) {
    return;
  }
  setNotifications(prev => {
    if (prev.some(item => item.notification_key === notification.notification_key)) {
      return prev;
    }
    return [...prev, notification].slice(-3);
  });
}

async function addModelErrorNotification(setNotifications, data = {}) {
  const notificationKey = getProviderNotificationKey(data);
  if (await isProviderNotificationDismissed(notificationKey)) return;
  const notification = {
    ...data,
    notification_key: notificationKey,
    title: data.title || 'Model configuration requires repair',
    message: data.message || 'The workflow stopped because its configured model route could not continue.',
  };
  setNotifications(prev => (
    prev.some(item => item.notification_key === notificationKey)
      ? prev
      : [...prev, notification].slice(-3)
  ));
}

export function buildTerminalModelErrorNotification(data = {}) {
  const isModelError = data.notification_kind === 'model_error'
    || data.reason === 'proof_output_truncation_recovery_exhausted'
    || (
      data.reason === 'context_overflow'
      && data.fatal === true
      && ['manual_proof_check', 'autonomous'].includes(data.workflow_mode)
    );
  if (!isModelError) return null;
  if (data.reason === LEAN_WORKSPACE_REPAIR_REASON) {
    return buildLeanWorkspaceRepairNotification(data);
  }
  const provider = data.effective_provider || data.configured_provider || 'model_provider';
  const model = data.effective_model || data.configured_model || '';
  const isProviderRepair = data.notification_kind === 'model_error'
    && !['proof_output_truncation_recovery_exhausted', 'context_overflow'].includes(data.reason);
  return {
    ...data,
    // The backend stores a provider-repair stop under this exact key (raw model ID,
    // colons kept), so a stop recovered from status matches the stored popup and
    // its dismissal instead of showing twice.
    ...(isProviderRepair && !data.notification_key ? {
      notification_key: `${provider}:${data.role_id || 'autonomous'}:${data.reason}:${model || '*'}`,
    } : {}),
    notification_kind: 'model_error',
    provider,
    model,
    title: data.reason === 'proof_output_truncation_recovery_exhausted'
      ? 'Proof model output repeatedly truncated'
      : (
        data.reason === 'context_overflow'
          ? 'Proof context limit reached'
          : (data.title || 'Model configuration requires repair')
      ),
  };
}

const SCOPED_PROVIDER_ACTIVITY_FEEDS = new Set(['autonomous', 'leanoj', 'aggregator', 'compiler']);

const MANUAL_COMPILER_PROOF_SOURCE_PREFIXES = ['manual_compiler_', 'compiler_manual_', 'compiler_aggregator_'];

// Manual proof checks route by the source the check runs on. The Aggregator and
// Compiler feeds already show a check's workflow-level waits as its proof_retry_*
// line, so only adapter-level rows are added there; checks on Autonomous sources
// have no such line, so every row is shown in the Autonomous feed.
const getManualProofProviderActivityFeed = (notification = {}) => {
  const sourceId = String(notification.source_id || '');
  if (!sourceId) return '';
  const manualFeed = sourceId === MANUAL_AGGREGATOR_PROOF_SOURCE_ID
    ? 'aggregator'
    : MANUAL_COMPILER_PROOF_SOURCE_PREFIXES.some((prefix) => sourceId.startsWith(prefix))
      ? 'compiler'
      : '';
  if (!manualFeed) return 'autonomous';
  return notification.retry_layer === 'workflow' ? '' : manualFeed;
};

// Operational model-role activity: contract failures, internal batch
// interruptions, and compiler warnings. None is a semantic rejection.
const OPERATIONAL_ACTIVITY_EVENTS = [
  ...MODEL_OUTPUT_CONTRACT_EVENTS,
  VALIDATOR_BATCH_INTERRUPTED_EVENT,
  'compiler_warning',
];

const SCOPED_ACTIVITY_EVENT_TYPES = new Set([
  'provider_retry_cooldown',
  MODEL_OUTPUT_NORMALIZED_EVENT,
  WOLFRAM_TOOL_USED_EVENT,
  ...OPERATIONAL_ACTIVITY_EVENTS,
]);

// The scoped Live Activity row for a model-output contract failure or an
// internal batch interruption, or null. The manual Aggregator already shows its
// validator requeues through its persisted event log, so only an Autonomous
// child aggregator's copy is routed.
// Compiler warnings are routed only from an Autonomous-owned compiler; the
// manual Compiler feed subscribes to them itself.
export function contractFailureActivityNotification(eventType, data = {}) {
  const workflowMode = String(data.workflow_mode || '').toLowerCase();
  const validatorRequeue = eventType === VALIDATOR_OUTPUT_CONTRACT_FAILED_EVENT
    || eventType === VALIDATOR_BATCH_INTERRUPTED_EVENT;
  if (validatorRequeue && workflowMode === 'aggregator') return null;
  if (eventType === 'compiler_warning') {
    if (workflowMode !== 'autonomous') return null;
    return { ...data, event_type: eventType, message: data.message || data.warning || '' };
  }
  return { ...data, event_type: eventType };
}

// Returns the Live Activity feed that owns a provider or model-output row, or
// '' to drop it.
export function getScopedProviderActivityFeed(notification = {}) {
  if (!notification.notification_key && !SCOPED_ACTIVITY_EVENT_TYPES.has(notification.event_type)) return '';
  const workflowMode = String(notification.workflow_mode || '').toLowerCase();
  if (workflowMode === 'manual_proof_check') return getManualProofProviderActivityFeed(notification);
  return SCOPED_PROVIDER_ACTIVITY_FEEDS.has(workflowMode) ? workflowMode : '';
}

// The owning feed and normalized Live Activity row for a provider or
// model-output notification, or null when no feed owns it.
export function buildScopedProviderActivity(notification = {}) {
  const feed = getScopedProviderActivityFeed(notification);
  if (!feed) return null;
  const event = normalizeActivityEvent({
    event: notification.event_type || 'oauth_provider_error',
    type: notification.event_type || 'oauth_provider_error',
    timestamp: notification.created_at || notification._serverTimestamp || new Date().toISOString(),
    message: ['provider_usage_limit_resumed', 'provider_cooldown_resumed'].includes(notification.event_type)
      ? formatProviderUsageLimitResumedMessage(notification, notification.provider_label)
      : notification.event_type === 'provider_retry_cooldown'
        ? formatProviderRetryCooldownMessage(notification)
      : notification.event_type === MODEL_OUTPUT_NORMALIZED_EVENT
        ? formatModelOutputNormalizedMessage(notification)
      : notification.event_type === WOLFRAM_TOOL_USED_EVENT
        ? formatWolframToolUsedMessage(notification)
      : notification.event_type === VALIDATOR_BATCH_INTERRUPTED_EVENT
        ? formatValidatorBatchInterruptedMessage(notification)
      : OPERATIONAL_ACTIVITY_EVENTS.includes(notification.event_type)
        ? formatModelOutputContractFailedMessage(notification)
      : (
        notification.reason === 'usage_limit_reached'
          ? buildOAuthUsageLimitActivityMessage(notification, notification.provider_label)
          : buildOAuthActivityMessage(notification, notification.provider_label)
      ),
    data: notification,
  });
  return { feed, event };
}

// The payload spreads before `message` so the route-identity-prefixed text wins.
export function buildSolutionPathActivityEvent(eventName, data = {}) {
  return {
    event: eventName,
    timestamp: new Date().toISOString(),
    ...data,
    message: formatSolutionPathEventMessage(eventName, data),
  };
}

function truncateOAuthActivityDetail(value, maxChars = 1800) {
  const text = String(value || '').replace(/\s+/g, ' ').trim();
  if (!text) return '';
  if (text.length <= maxChars) return text;
  if (maxChars <= 3) return text.slice(0, maxChars);
  return `${text.slice(0, maxChars - 3)}...`;
}

function buildOAuthActivityMessage(data = {}, fallbackProviderLabel = 'OAuth provider') {
  const providerLabel = data.provider_label || fallbackProviderLabel;
  const roleId = data.role_id || 'a role';
  const isOAuthProvider = providerLabel.toLowerCase().includes('oauth')
    || getCloudAccessProvider(data.provider)?.authKind === 'oauth_pkce';
  const providerKind = isOAuthProvider ? 'OAuth' : 'provider';
  const repairHint = isOAuthProvider
    ? 'check your OAuth connection and sign in again'
    : 'check your provider connection or key';
  if (data.reason === 'usage_limit_reached') {
    return buildOAuthUsageLimitActivityMessage(data, providerLabel);
  }
  const detail = truncateOAuthActivityDetail(
    data.oauth_error_message || data.error_message || data.error_summary,
  );
  return withRouteIdentity(
    detail
      ? `${providerLabel} ${providerKind} failed for ${roleId}: ${detail}`
      : `${providerLabel} ${providerKind} failed for ${roleId}; ${repairHint}.`,
    data,
  );
}

function buildOAuthUsageLimitActivityMessage(data = {}, fallbackProviderLabel = 'OAuth provider') {
  return formatProviderUsageLimitActivityMessage(data, fallbackProviderLabel);
}

const createDefaultAggregatorSubmitterConfigs = () => (
  [1, 2, 3].map((submitterId) => ({
    submitterId,
    provider: 'lm_studio',
    modelId: '',
    openrouterProvider: null,
    openrouterReasoningEffort: 'auto',
    lmStudioFallbackId: null,
    contextWindow: DEFAULT_CONTEXT_WINDOW,
    maxOutputTokens: DEFAULT_MAX_OUTPUT_TOKENS,
    superchargeEnabled: false,
    superchargeAcceptanceDepth: DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
    temperature: null,
    maxCallSeconds: null,
  }))
);

function readAggregatorStorage(key) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : null;
  } catch (error) {
    console.error(`Failed to parse ${key}:`, error);
    return null;
  }
}

export function buildAggregatorConfigFromStorage() {
  const settings = readAggregatorStorage('aggregator_settings') || {};
  const legacy = readAggregatorStorage('aggregatorConfig') || {};
  const promptDraft = readPromptDraftSync(AGGREGATOR_PROMPT_STORAGE_KEY);
  const promptSource = typeof settings.userPrompt === 'string' && settings.userPrompt.trim().length > 0
    ? settings
    : legacy;
  const storedSubmitters = settings.submitterConfigs || legacy.submitterConfigs || createDefaultAggregatorSubmitterConfigs();
  const submitterConfigs = storedSubmitters.map((role, index) => ({
    ...role,
    submitterId: index + 1,
  }));

  return {
    userPrompt: promptDraft || promptSource.userPrompt || '',
    submitterConfigs,
    validatorModel: settings.validatorModel || legacy.validatorModel || '',
    validatorProvider: settings.validatorProvider || legacy.validatorProvider || 'lm_studio',
    validatorOpenrouterProvider: settings.validatorOpenrouterProvider || legacy.validatorOpenrouterProvider || null,
    validatorOpenrouterReasoningEffort: settings.validatorOpenrouterReasoningEffort || legacy.validatorOpenrouterReasoningEffort || 'auto',
    validatorLmStudioFallback: settings.validatorLmStudioFallback || legacy.validatorLmStudioFallback || null,
    validatorContextSize: settings.validatorContextSize ?? legacy.validatorContextSize ?? DEFAULT_CONTEXT_WINDOW,
    validatorMaxOutput: settings.validatorMaxOutput ?? legacy.validatorMaxOutput ?? DEFAULT_MAX_OUTPUT_TOKENS,
    validatorSuperchargeEnabled: Boolean(settings.validatorSuperchargeEnabled ?? legacy.validatorSuperchargeEnabled),
    validatorSuperchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(settings.validatorSuperchargeAcceptanceDepth ?? legacy.validatorSuperchargeAcceptanceDepth),
    validatorTemperature: settings.validatorTemperature ?? legacy.validatorTemperature ?? null,
    validatorMaxCallSeconds: settings.validatorMaxCallSeconds ?? legacy.validatorMaxCallSeconds ?? null,
    assistantModel: settings.assistantModel ?? legacy.assistantModel ?? '',
    assistantProvider: settings.assistantProvider ?? legacy.assistantProvider ?? settings.validatorProvider ?? legacy.validatorProvider ?? 'lm_studio',
    assistantOpenrouterProvider: settings.assistantOpenrouterProvider ?? legacy.assistantOpenrouterProvider ?? null,
    assistantOpenrouterReasoningEffort: settings.assistantOpenrouterReasoningEffort ?? legacy.assistantOpenrouterReasoningEffort ?? settings.validatorOpenrouterReasoningEffort ?? legacy.validatorOpenrouterReasoningEffort ?? 'auto',
    assistantLmStudioFallback: settings.assistantLmStudioFallback ?? legacy.assistantLmStudioFallback ?? null,
    assistantContextSize: settings.assistantContextSize ?? legacy.assistantContextSize ?? settings.validatorContextSize ?? legacy.validatorContextSize ?? DEFAULT_CONTEXT_WINDOW,
    assistantMaxOutput: settings.assistantMaxOutput ?? legacy.assistantMaxOutput ?? settings.validatorMaxOutput ?? legacy.validatorMaxOutput ?? DEFAULT_MAX_OUTPUT_TOKENS,
    assistantSuperchargeEnabled: Boolean(settings.assistantSuperchargeEnabled ?? legacy.assistantSuperchargeEnabled),
    assistantSuperchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(settings.assistantSuperchargeAcceptanceDepth ?? legacy.assistantSuperchargeAcceptanceDepth ?? settings.validatorSuperchargeAcceptanceDepth ?? legacy.validatorSuperchargeAcceptanceDepth),
    assistantTemperature: settings.assistantTemperature ?? legacy.assistantTemperature ?? null,
    assistantMaxCallSeconds: settings.assistantMaxCallSeconds ?? legacy.assistantMaxCallSeconds ?? null,
    creativityEmphasisBoostEnabled: Boolean(settings.creativityEmphasisBoostEnabled ?? legacy.creativityEmphasisBoostEnabled),
    uploadedFiles: Array.isArray(settings.uploadedFiles)
      ? settings.uploadedFiles
      : (Array.isArray(legacy.uploadedFiles) ? legacy.uploadedFiles : []),
  };
}

function normalizeLoadedLmStudioModelId(modelId = '') {
  return String(modelId).replace(/:\d+$/, '');
}

function isLikelyEmbeddingModel(modelId = '') {
  const normalizedModelId = normalizeLoadedLmStudioModelId(modelId).toLowerCase();
  return EMBEDDING_MODEL_HINTS.some((hint) => normalizedModelId.includes(hint));
}

function getUsableLoadedLmStudioChatModelId(loadedModels = []) {
  for (const loadedModelId of loadedModels) {
    const normalizedModelId = normalizeLoadedLmStudioModelId(loadedModelId);
    if (!normalizedModelId || isLikelyEmbeddingModel(normalizedModelId)) {
      continue;
    }
    return normalizedModelId;
  }

  return '';
}

function isLmStudioStartupReady({
  capabilities,
  lmStudioAvailable,
  lmStudioStatus,
  startupChoice,
}) {
  return Boolean(
    capabilities?.lmStudioEnabled !== false
    && startupChoice === LM_STUDIO_STARTUP_CHOICE
    && lmStudioAvailable
    && lmStudioStatus?.has_usable_chat_model
    && lmStudioStatus?.has_embedding_model
  );
}

function normalizeRuntimeProvider(provider, lmStudioEnabled) {
  return lmStudioEnabled ? (provider || 'lm_studio') : 'openrouter';
}

function normalizeRuntimeModelConfig(config = {}, lmStudioEnabled) {
  const originalProvider = config.provider || 'lm_studio';
  const shouldResetLmState = !lmStudioEnabled && originalProvider !== 'openrouter';

  return {
    ...config,
    provider: normalizeRuntimeProvider(config.provider, lmStudioEnabled),
    modelId: shouldResetLmState ? '' : (config.modelId || ''),
    openrouterProvider: shouldResetLmState ? null : (config.openrouterProvider || null),
    openrouterReasoningEffort: config.openrouterReasoningEffort || 'auto',
    lmStudioFallbackId: lmStudioEnabled ? (config.lmStudioFallbackId || null) : null,
  };
}

function normalizeAggregatorConfigForCapabilities(config, lmStudioEnabled) {
  const originalValidatorProvider = config.validatorProvider || 'lm_studio';
  const shouldResetValidator = !lmStudioEnabled && originalValidatorProvider !== 'openrouter';
  const originalAssistantProvider = config.assistantProvider || config.validatorProvider || 'lm_studio';
  const shouldResetAssistant = !lmStudioEnabled && originalAssistantProvider !== 'openrouter';
  const hasAssistantModelField = Object.prototype.hasOwnProperty.call(config, 'assistantModel');

  return {
    ...config,
    submitterConfigs: (config.submitterConfigs || []).map((submitterConfig) =>
      normalizeRuntimeModelConfig(submitterConfig, lmStudioEnabled)
    ),
    validatorProvider: normalizeRuntimeProvider(config.validatorProvider, lmStudioEnabled),
    validatorModel: shouldResetValidator ? '' : (config.validatorModel || ''),
    validatorOpenrouterProvider: shouldResetValidator
      ? null
      : (config.validatorOpenrouterProvider || null),
    validatorOpenrouterReasoningEffort: config.validatorOpenrouterReasoningEffort || 'auto',
    validatorLmStudioFallback: lmStudioEnabled ? (config.validatorLmStudioFallback || null) : null,
    assistantProvider: normalizeRuntimeProvider(config.assistantProvider || config.validatorProvider, lmStudioEnabled),
    assistantModel: shouldResetAssistant
      ? ''
      : (hasAssistantModelField ? (config.assistantModel || '') : (config.validatorModel || '')),
    assistantOpenrouterProvider: shouldResetAssistant
      ? null
      : (config.assistantOpenrouterProvider || null),
    assistantOpenrouterReasoningEffort: config.assistantOpenrouterReasoningEffort || config.validatorOpenrouterReasoningEffort || 'auto',
    assistantLmStudioFallback: lmStudioEnabled ? (config.assistantLmStudioFallback || null) : null,
  };
}

function normalizeAutonomousConfigForCapabilities(config, lmStudioEnabled) {
  const nextConfig = {
    ...config,
    submitter_configs: (config.submitter_configs || []).map((submitterConfig) =>
      normalizeRuntimeModelConfig(submitterConfig, lmStudioEnabled)
    ),
  };

  AUTONOMOUS_ROLE_PREFIXES.forEach((rolePrefix) => {
    const providerKey = `${rolePrefix}_provider`;
    const modelKey = `${rolePrefix}_model`;
    const openRouterProviderKey = `${rolePrefix}_openrouter_provider`;
    const fallbackKey = `${rolePrefix}_lm_studio_fallback`;
    const originalProvider = nextConfig[providerKey] || 'lm_studio';
    const shouldResetRole = !lmStudioEnabled && originalProvider !== 'openrouter';

    nextConfig[providerKey] = normalizeRuntimeProvider(nextConfig[providerKey], lmStudioEnabled);
    nextConfig[modelKey] = shouldResetRole ? '' : (nextConfig[modelKey] || '');
    nextConfig[openRouterProviderKey] = shouldResetRole
      ? null
      : (nextConfig[openRouterProviderKey] || null);
    nextConfig[`${rolePrefix}_openrouter_reasoning_effort`] = nextConfig[`${rolePrefix}_openrouter_reasoning_effort`] || 'auto';
    nextConfig[fallbackKey] = lmStudioEnabled ? (nextConfig[fallbackKey] || null) : null;
  });

  return nextConfig;
}

function coercePositiveIntegerSetting(value, fallback) {
  const text = String(value ?? '').trim();
  if (!/^\d+$/.test(text)) {
    return fallback;
  }
  const parsed = Number(text);
  if (Number.isSafeInteger(parsed) && parsed > 0) {
    return parsed;
  }
  return fallback;
}

function persistLiveActivity(storageKey, events) {
  let lastError = null;
  try {
    const boundedEvents = Array.isArray(events)
      ? events
        .slice(-MAX_LIVE_ACTIVITY_EVENTS)
        .map(compactLiveActivityEvent)
        .filter(Boolean)
      : [];
    if (boundedEvents.length === 0) {
      localStorage.removeItem(storageKey);
      return;
    }

    for (let limit = boundedEvents.length; limit > 0; limit = Math.floor(limit / 2)) {
      try {
        localStorage.setItem(storageKey, JSON.stringify(boundedEvents.slice(-limit)));
        return;
      } catch (error) {
        lastError = error;
      }
    }

    localStorage.removeItem(storageKey);
  } catch (error) {
    lastError = error;
  }

  if (lastError) {
    console.error(`Failed to save ${storageKey}:`, lastError);
  }
}

function App() {
  const [appMode, setAppMode] = useState('autonomous');
  const [autonomousActiveTab, setAutonomousActiveTab] = useState('auto-interface');
  const [manualActiveTab, setManualActiveTab] = useState('aggregator-interface');
  const [leanojActiveTab, setLeanojActiveTab] = useState('leanoj-interface');
  const [completedWorksSubTab, setCompletedWorksSubTab] = useState('stage2-history');
  const activeTab = appMode === 'manual'
    ? manualActiveTab
    : appMode === 'leanoj'
      ? leanojActiveTab
      : autonomousActiveTab;
  const shimmerAccentsEnabled = readBooleanStorage('banner_shimmer_enabled', true);
  
  // Models list (fetched from API)
  const [models, setModels] = useState([]);
  
  // Boost modal state
  const [showBoostModal, setShowBoostModal] = useState(false);
  
  // OpenRouter API Key modal state
  const [showOpenRouterKeyModal, setShowOpenRouterKeyModal] = useState(false);
  const [openRouterKeyReason, setOpenRouterKeyReason] = useState('setup');
  const [showWolframModal, setShowWolframModal] = useState(false);
  const [showLmStudioModal, setShowLmStudioModal] = useState(false);
  const [showVllmModal, setShowVllmModal] = useState(false);
  const [showOpenAICompatibleModal, setShowOpenAICompatibleModal] = useState(false);
  const vllmStartupPendingRef = useRef(false);
  const [showAgentMemoryModal, setShowAgentMemoryModal] = useState(false);
  const [showAutoTranslateModal, setShowAutoTranslateModal] = useState(false);
  const autoTranslateRefreshRef = useRef(null);
  const [connectivityStatus, setConnectivityStatus] = useState(null);
  
  // LM Studio availability state (for determining default provider)
  const [lmStudioAvailable, setLmStudioAvailable] = useState(true);
  const [lmStudioStatus, setLmStudioStatus] = useState({
    available: true,
    has_models: false,
    model_count: 0,
    models: [],
    error: null,
    usable_chat_model_id: '',
    has_usable_chat_model: false,
    embedding_model_id: '',
    has_embedding_model: false,
  });
  // Tri-state: null = unknown (backend unreachable / cold-start in progress),
  // true = key stored in backend, false = confirmed no key. The UI treats
  // "unknown" neutrally (does NOT open the startup setup modal, does NOT flash
  // a red "Set OpenRouter Key" chip) so that a slow-to-boot backend can never
  // make a stored key look like it "disappeared".
  const [hasOpenRouterKey, setHasOpenRouterKey] = useState(null);
  const [hasCloudAccess, setHasCloudAccess] = useState(null);
  const [capabilities, setCapabilities] = useState(DEFAULT_CAPABILITIES);
  const [credentialStatusRefreshToken, setCredentialStatusRefreshToken] = useState(0);
  
  // Track if any workflow is running (for WorkflowPanel visibility)
  const [anyWorkflowRunning, setAnyWorkflowRunning] = useState(false);
  const [solutionPathSnapshot, setSolutionPathSnapshot] = useState(null);
  const solutionPathFenceRef = useRef(null);
  
  // Track WorkflowPanel collapse state for sliding boost buttons
  const [workflowPanelCollapsed, setWorkflowPanelCollapsed] = useState(() => {
    const savedState = localStorage.getItem('workflow_panel_collapsed');
    return savedState !== 'false';
  });
  const [developerModeEnabled, setDeveloperModeEnabled] = useState(() => {
    return readDeveloperModeEnabled();
  });

  // Update notice banner state (dismissible per session, re-appears on restart)
  const [updateNotice, setUpdateNotice] = useState(null);
  const [updateNoticeDismissed, setUpdateNoticeDismissed] = useState(false);

  useEffect(() => {
    DEPRECATED_SCREEN_STATE_STORAGE_KEYS.forEach((key) => {
      localStorage.removeItem(key);
    });
  }, []);

  useEffect(() => {
    if (!developerModeEnabled && appMode === 'leanoj') {
      setAppMode('autonomous');
    }
  }, [developerModeEnabled, appMode]);

  const syntheticLibPresentation = getSyntheticLibPresentation(
    capabilities.syntheticLibProductState,
    developerModeEnabled,
    capabilities.genericMode,
  );
  const syntheticLibSurface = useSyntheticLibPrivateSurface(
    syntheticLibPresentation.showDeveloperWorkspace,
  );

  useDeveloperModeShortcut(() => {
    setDeveloperModeEnabled((currentValue) => {
      const nextValue = !currentValue;
      localStorage.setItem(DEVELOPER_MODE_STORAGE_KEY, String(nextValue));
      return nextValue;
    });
  });
  
  // Initialize config from localStorage or use defaults
  // CRITICAL: Read from 'aggregator_settings' (used by AggregatorSettings component)
  const [config, setConfig] = useState(() => {
    return buildAggregatorConfigFromStorage();
  });
  const aggregatorPromptClearedRef = useRef(false);

  useEffect(() => {
    let cancelled = false;
    const hydrateAggregatorPrompt = async () => {
      try {
        const data = await api.getAggregatorPrompt();
        const persistedPrompt = data?.prompt || '';
        if (!persistedPrompt.trim() || cancelled || aggregatorPromptClearedRef.current) {
          return;
        }
        setConfig((prev) => (
          prev.userPrompt?.trim()
            ? prev
            : { ...prev, userPrompt: persistedPrompt }
        ));
      } catch (error) {
        console.debug('Could not hydrate manual Aggregator prompt:', error);
      }
    };

    hydrateAggregatorPrompt();
    return () => {
      cancelled = true;
    };
  }, []);

  // Save config to localStorage whenever it changes (excluding transient data)
  // CRITICAL: Save to BOTH keys to maintain backward compatibility
  useEffect(() => {
    savePromptDraft(AGGREGATOR_PROMPT_STORAGE_KEY, config.userPrompt);
    const localStoragePrompt = canStorePromptDraftInLocalStorage(config.userPrompt)
      ? config.userPrompt
      : '';
    const configToSave = {
      userPrompt: localStoragePrompt,
      submitterConfigs: config.submitterConfigs,
      validatorModel: config.validatorModel,
      validatorProvider: config.validatorProvider,
      validatorOpenrouterProvider: config.validatorOpenrouterProvider,
      validatorOpenrouterReasoningEffort: config.validatorOpenrouterReasoningEffort,
      validatorLmStudioFallback: config.validatorLmStudioFallback,
      validatorContextSize: config.validatorContextSize,
      validatorMaxOutput: config.validatorMaxOutput,
      validatorSuperchargeEnabled: config.validatorSuperchargeEnabled,
      validatorSuperchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(config.validatorSuperchargeAcceptanceDepth),
      validatorTemperature: config.validatorTemperature ?? null,
      validatorMaxCallSeconds: config.validatorMaxCallSeconds ?? null,
      assistantModel: config.assistantModel,
      assistantProvider: config.assistantProvider,
      assistantOpenrouterProvider: config.assistantOpenrouterProvider,
      assistantOpenrouterReasoningEffort: config.assistantOpenrouterReasoningEffort,
      assistantLmStudioFallback: config.assistantLmStudioFallback,
      assistantContextSize: config.assistantContextSize,
      assistantMaxOutput: config.assistantMaxOutput,
      assistantSuperchargeEnabled: config.assistantSuperchargeEnabled,
      assistantSuperchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(config.assistantSuperchargeAcceptanceDepth ?? config.validatorSuperchargeAcceptanceDepth),
      assistantTemperature: config.assistantTemperature ?? null,
      assistantMaxCallSeconds: config.assistantMaxCallSeconds ?? null,
      creativityEmphasisBoostEnabled: config.creativityEmphasisBoostEnabled,
      uploadedFiles: config.uploadedFiles || [],
    };
    try {
      // Save to both old and new keys.
      localStorage.setItem('aggregatorConfig', JSON.stringify(configToSave));
      localStorage.setItem('aggregator_settings', JSON.stringify(configToSave));
    } catch (error) {
      console.warn('Could not persist Aggregator settings to localStorage:', error);
    }
  }, [config.userPrompt, config.submitterConfigs, config.validatorModel, config.validatorProvider, config.validatorOpenrouterProvider, config.validatorOpenrouterReasoningEffort, config.validatorLmStudioFallback, config.validatorContextSize, config.validatorMaxOutput, config.validatorSuperchargeEnabled, config.validatorSuperchargeAcceptanceDepth, config.validatorTemperature, config.validatorMaxCallSeconds, config.assistantModel, config.assistantProvider, config.assistantOpenrouterProvider, config.assistantOpenrouterReasoningEffort, config.assistantLmStudioFallback, config.assistantContextSize, config.assistantMaxOutput, config.assistantSuperchargeEnabled, config.assistantSuperchargeAcceptanceDepth, config.assistantTemperature, config.assistantMaxCallSeconds, config.creativityEmphasisBoostEnabled, config.uploadedFiles]);

  // Autonomous mode state
  const [autonomousRunning, setAutonomousRunning] = useState(false);
  const [autonomousStarting, setAutonomousStarting] = useState(false);
  // Set when Start is refused for invalid role settings: Settings then marks
  // the roles to fix until every one of them is corrected.
  const [autonomousSettingsIssuesShown, setAutonomousSettingsIssuesShown] = useState(false);
  const [autonomousSettingsIssueRequest, setAutonomousSettingsIssueRequest] = useState(0);
  const [autonomousStopping, setAutonomousStopping] = useState(false);
  const [autonomousStatus, setAutonomousStatus] = useState(null);
  const [autonomousActivity, setAutonomousActivity] = useState(() => (
    readPersistedLiveActivity(AUTONOMOUS_LIVE_ACTIVITY_STORAGE_KEY)
  ));
  const [brainstorms, setBrainstorms] = useState([]);
  const [papers, setPapers] = useState([]);
  const [autonomousStats, setAutonomousStats] = useState(null);

  // LeanOJ mode state
  const [leanojRunning, setLeanojRunning] = useState(false);
  const [leanojStatus, setLeanojStatus] = useState(null);
  const [leanojActivity, setLeanojActivity] = useState(() => (
    readPersistedLiveActivity(LEANOJ_LIVE_ACTIVITY_STORAGE_KEY)
  ));
  const [aggregatorProviderActivity, setAggregatorProviderActivity] = useState(() => (
    readPersistedLiveActivity(AGGREGATOR_MODEL_OUTPUT_ACTIVITY_STORAGE_KEY)
  ));
  const [compilerProviderActivity, setCompilerProviderActivity] = useState(() => (
    readPersistedLiveActivity(COMPILER_MODEL_OUTPUT_ACTIVITY_STORAGE_KEY)
  ));
  const [leanojSettings, setLeanojSettings] = useState(() => getStoredLeanOJSettings());
  const [leanojProofRefreshToken, setLeanojProofRefreshToken] = useState(0);
  
  // Disclaimer modal state (shows on every app load)
  const [showDisclaimer, setShowDisclaimer] = useState(true);
  const { currentVersion, whatsNewVersion, closeWhatsNew, openWhatsNew, startupBlocked } = useWhatsNew({
    backendVersion: capabilities.version,
    showDisclaimer,
  });
  const [showStartupSetupModal, setShowStartupSetupModal] = useState(false);
  const [startupSetupMessage, setStartupSetupMessage] = useState('');
  const [checkingLmStudioStartupChoice, setCheckingLmStudioStartupChoice] = useState(false);
  const [checkingVllmStartupChoice, setCheckingVllmStartupChoice] = useState(false);
  
  // OpenRouter privacy warning modal state
  const [showPrivacyWarning, setShowPrivacyWarning] = useState(false);
  const [privacyWarningData, setPrivacyWarningData] = useState(null);
  
  // OpenRouter rate limit tracking
  const [rateLimitedModels, setRateLimitedModels] = useState(new Map());
  
  // Critique notification stack state
  const [critiqueNotifications, setCritiqueNotifications] = useState([]);
  const [directorSolvedNotifications, setDirectorSolvedNotifications] = useState([]);
  const [showDirectorSolution, setShowDirectorSolution] = useState(false);
  const dismissedDirectorSolvedRef = useRef(null);
  const [selectedCritiquePaper, setSelectedCritiquePaper] = useState(null);
  const [showCritiqueModal, setShowCritiqueModal] = useState(false);
  const [proofNotifications, setProofNotifications] = useState([]);
  const [selectedProofId, setSelectedProofId] = useState(null);
  const [selectedProofScope, setSelectedProofScope] = useState('autonomous');
  // The earlier Autonomous session (24/7 Director episode) a selected proof belongs
  // to; '' is the active session. Proof IDs restart per session.
  const [selectedProofSessionId, setSelectedProofSessionId] = useState('');
  const proofSelectionRequestRef = useRef(0);
  const [selectedHistoryProof, setSelectedHistoryProof] = useState(null);
  const [proofRefreshToken, setProofRefreshToken] = useState(0);
  const [latestProofDependencyEvent, setLatestProofDependencyEvent] = useState(null);

  // Credit exhaustion notification state (persistent until dismissed)
  const [creditExhaustionNotifications, setCreditExhaustionNotifications] = useState([]);
  const [codexOAuthNotifications, setCodexOAuthNotifications] = useState([]);
  const [modelErrorNotifications, setModelErrorNotifications] = useState([]);

  const providerActivitySetters = useMemo(() => ({
    autonomous: setAutonomousActivity,
    leanoj: setLeanojActivity,
    aggregator: setAggregatorProviderActivity,
    compiler: setCompilerProviderActivity,
  }), []);

  // Live provider events: dedupe against the recent window, as other live rows do.
  const addScopedProviderActivity = useCallback((notification = {}) => {
    const scoped = buildScopedProviderActivity(notification);
    if (!scoped) return;
    providerActivitySetters[scoped.feed](previous => (
      hasRecentActivityDuplicate(previous, scoped.event)
        ? previous
        : [...previous, scoped.event].slice(-MAX_LIVE_ACTIVITY_EVENTS)
    ));
  }, [providerActivitySetters]);

  // Recovery hydration replays stored rows that may be older than the recent
  // window, so each feed is deduped as a whole, once per hydration.
  const hydrateScopedProviderActivity = useCallback((notifications = []) => {
    const eventsByFeed = {};
    notifications.forEach((notification) => {
      const scoped = buildScopedProviderActivity(notification);
      if (!scoped) return;
      if (!eventsByFeed[scoped.feed]) eventsByFeed[scoped.feed] = [];
      eventsByFeed[scoped.feed].push(scoped.event);
    });
    Object.entries(eventsByFeed).forEach(([feed, events]) => {
      providerActivitySetters[feed](previous => (
        appendUniqueActivityEvents(previous, events, MAX_LIVE_ACTIVITY_EVENTS)
      ));
    });
  }, [providerActivitySetters]);

  useEffect(() => {
    persistLiveActivity(AUTONOMOUS_LIVE_ACTIVITY_STORAGE_KEY, autonomousActivity);
  }, [autonomousActivity]);

  useEffect(() => {
    persistLiveActivity(LEANOJ_LIVE_ACTIVITY_STORAGE_KEY, leanojActivity);
  }, [leanojActivity]);

  useEffect(() => {
    persistLiveActivity(
      AGGREGATOR_MODEL_OUTPUT_ACTIVITY_STORAGE_KEY,
      selectModelOutputNormalizedActivity(aggregatorProviderActivity),
    );
  }, [aggregatorProviderActivity]);

  useEffect(() => {
    persistLiveActivity(
      COMPILER_MODEL_OUTPUT_ACTIVITY_STORAGE_KEY,
      selectModelOutputNormalizedActivity(compilerProviderActivity),
    );
  }, [compilerProviderActivity]);

  // Live refs used by websocket listeners (which are registered once)
  const autonomousRunningRef = useRef(autonomousRunning);
  const autonomousTierRef = useRef(autonomousStatus?.current_tier || null);
  const autonomousLifecycleGenerationRef = useRef(0);
  const autonomousStatusRequestRef = useRef(0);
  const seenAutonomousTerminalEventsRef = useRef(new Set(
    autonomousActivity
      .map((event) => event?.data?.terminal_event_id)
      .filter(Boolean)
  ));
  const leanojLifecycleGenerationRef = useRef(0);
  const openRouterKeyJustSavedRef = useRef(false);
  const cloudAccessJustConfiguredRef = useRef(false);
  const seenHighScoreCritiquesRef = useRef(null);
  const shownHighScoreCritiquesRef = useRef(null);
  if (seenHighScoreCritiquesRef.current === null) {
    seenHighScoreCritiquesRef.current = readSeenHighScoreCritiques();
    shownHighScoreCritiquesRef.current = new Set(seenHighScoreCritiquesRef.current);
  }

  useEffect(() => {
    autonomousRunningRef.current = autonomousRunning;
  }, [autonomousRunning]);

  useEffect(() => {
    autonomousTierRef.current = autonomousStatus?.current_tier || null;
  }, [autonomousStatus]);

  const applyAutonomousStatus = useCallback((status, requestId = null) => {
    if (
      requestId !== null
      && requestId !== autonomousStatusRequestRef.current
    ) {
      return false;
    }
    const decision = reconcileAutonomousLifecycle({
      status,
      wasRunning: autonomousRunningRef.current,
      seenTerminalEventIds: seenAutonomousTerminalEventsRef.current,
    });
    if (!decision) {
      return false;
    }

    setAutonomousStatus(status);
    autonomousRunningRef.current = decision.isRunning;
    setAutonomousRunning(decision.isRunning);
    setAutonomousStarting(false);
    setAutonomousStopping(false);
    if (decision.isRunning) {
      setAnyWorkflowRunning(true);
    } else if (autonomousRunningRef.current === false) {
      // Top-level workflow starts are mutually exclusive. A stopped
      // authoritative Autonomous snapshot releases its stale global UI lock;
      // the global status poll will still assert another active mode if one
      // was started from a different client.
      setAnyWorkflowRunning(false);
    }
    if (
      decision.lifecycleGeneration
      > autonomousLifecycleGenerationRef.current
    ) {
      autonomousLifecycleGenerationRef.current = decision.lifecycleGeneration;
    }
    if (decision.shouldRecoverTerminalEvent) {
      seenAutonomousTerminalEventsRef.current.add(
        decision.terminalEvent.terminal_event_id
      );
      const data = decision.terminalEvent;
      setAutonomousActivity((previous) => [
        ...previous,
        {
          event: data.reason === 'context_overflow'
            ? 'context_overflow_error'
            : (data.event_type || 'auto_research_stopped'),
          timestamp: data.occurred_at || new Date().toISOString(),
          message: data.reason === 'context_overflow'
            ? formatContextOverflowActivityMessage(data)
            : (data.message || 'Autonomous research stopped'),
          data,
        },
      ].slice(-MAX_LIVE_ACTIVITY_EVENTS));
      const modelErrorNotification = buildTerminalModelErrorNotification(data);
      if (modelErrorNotification) {
        void addModelErrorNotification(setModelErrorNotifications, modelErrorNotification);
      }
    }
    return true;
  }, []);

  const markHighScoreCritiqueSeen = useCallback((seenKey) => {
    if (!seenKey) {
      return;
    }

    const seen = seenHighScoreCritiquesRef.current;
    if (seen.has(seenKey)) {
      return;
    }

    seen.add(seenKey);
    persistSeenHighScoreCritiques(seen);
  }, []);

  // Autonomous config with localStorage persistence
  // CRITICAL: Read from 'autonomous_research_settings' (used by AutonomousResearchSettings component)
  const [autonomousConfig, setAutonomousConfig] = useState(() => {
    return settingsToAutonomousConfig(getStoredAutonomousSettings());
  });

  const handleAutonomousConfigChange = useCallback((update) => {
    setAutonomousConfig(current => mergeAutonomousConfig(current, update));
  }, []);

  // Save autonomous config to localStorage
  useEffect(() => {
    const existingSettings = getStoredAutonomousSettings();
    persistAutonomousSettings({
      ...existingSettings,
      numSubmitters: Number.isInteger(autonomousConfig.num_submitters)
        ? autonomousConfig.num_submitters
        : (Array.isArray(autonomousConfig.submitter_configs)
          ? autonomousConfig.submitter_configs.length
          : existingSettings.numSubmitters),
      submitterConfigs: Array.isArray(autonomousConfig.submitter_configs)
        ? autonomousConfig.submitter_configs
        : existingSettings.submitterConfigs,
      localConfig: {
        ...existingSettings.localConfig,
        validator_provider: autonomousConfig.validator_provider,
        validator_model: autonomousConfig.validator_model,
        validator_openrouter_provider: autonomousConfig.validator_openrouter_provider,
        validator_openrouter_reasoning_effort: autonomousConfig.validator_openrouter_reasoning_effort,
        validator_lm_studio_fallback: autonomousConfig.validator_lm_studio_fallback,
        validator_context_window: autonomousConfig.validator_context_window,
        validator_max_tokens: autonomousConfig.validator_max_tokens,
        validator_supercharge_enabled: autonomousConfig.validator_supercharge_enabled,
        validator_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(autonomousConfig.validator_supercharge_acceptance_depth),
        validator_temperature: autonomousConfig.validator_temperature ?? null,
        validator_max_call_seconds: autonomousConfig.validator_max_call_seconds ?? null,
        assistant_provider: autonomousConfig.assistant_provider,
        assistant_model: autonomousConfig.assistant_model,
        assistant_openrouter_provider: autonomousConfig.assistant_openrouter_provider,
        assistant_openrouter_reasoning_effort: autonomousConfig.assistant_openrouter_reasoning_effort,
        assistant_lm_studio_fallback: autonomousConfig.assistant_lm_studio_fallback,
        assistant_context_window: autonomousConfig.assistant_context_window,
        assistant_max_tokens: autonomousConfig.assistant_max_tokens,
        assistant_supercharge_enabled: autonomousConfig.assistant_supercharge_enabled,
        assistant_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(autonomousConfig.assistant_supercharge_acceptance_depth),
        assistant_temperature: autonomousConfig.assistant_temperature ?? null,
        assistant_max_call_seconds: autonomousConfig.assistant_max_call_seconds ?? null,
        writer_provider: autonomousConfig.writer_provider,
        writer_model: autonomousConfig.writer_model,
        writer_openrouter_provider: autonomousConfig.writer_openrouter_provider,
        writer_openrouter_reasoning_effort: autonomousConfig.writer_openrouter_reasoning_effort,
        writer_lm_studio_fallback: autonomousConfig.writer_lm_studio_fallback,
        writer_context_window: autonomousConfig.writer_context_window,
        writer_max_tokens: autonomousConfig.writer_max_tokens,
        writer_supercharge_enabled: autonomousConfig.writer_supercharge_enabled,
        writer_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(autonomousConfig.writer_supercharge_acceptance_depth),
        writer_temperature: autonomousConfig.writer_temperature ?? null,
        writer_max_call_seconds: autonomousConfig.writer_max_call_seconds ?? null,
        high_param_provider: autonomousConfig.high_param_provider,
        high_param_model: autonomousConfig.high_param_model,
        high_param_openrouter_provider: autonomousConfig.high_param_openrouter_provider,
        high_param_openrouter_reasoning_effort: autonomousConfig.high_param_openrouter_reasoning_effort,
        high_param_lm_studio_fallback: autonomousConfig.high_param_lm_studio_fallback,
        high_param_context_window: autonomousConfig.high_param_context_window,
        high_param_max_tokens: autonomousConfig.high_param_max_tokens,
        high_param_supercharge_enabled: autonomousConfig.high_param_supercharge_enabled,
        high_param_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(autonomousConfig.high_param_supercharge_acceptance_depth),
        high_param_temperature: autonomousConfig.high_param_temperature ?? null,
        high_param_max_call_seconds: autonomousConfig.high_param_max_call_seconds ?? null,
        proof_competition: autonomousConfig.proof_competition || { enabled: false, secondaries: [] },
        proof_selection: normalizeProofSelection(autonomousConfig.proof_selection),
        critique_submitter_provider: autonomousConfig.high_param_provider,
        critique_submitter_model: autonomousConfig.high_param_model,
        critique_submitter_openrouter_provider: autonomousConfig.high_param_openrouter_provider,
        critique_submitter_openrouter_reasoning_effort: autonomousConfig.high_param_openrouter_reasoning_effort,
        critique_submitter_lm_studio_fallback: autonomousConfig.high_param_lm_studio_fallback,
        critique_submitter_context_window: autonomousConfig.high_param_context_window,
        critique_submitter_max_tokens: autonomousConfig.high_param_max_tokens,
        critique_submitter_supercharge_enabled: autonomousConfig.high_param_supercharge_enabled,
        critique_submitter_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(autonomousConfig.high_param_supercharge_acceptance_depth),
        critique_submitter_temperature: autonomousConfig.high_param_temperature ?? null,
        critique_submitter_max_call_seconds: autonomousConfig.high_param_max_call_seconds ?? null,
      },
      allowMathematicalProofs: autonomousConfig.allow_mathematical_proofs ?? existingSettings.allowMathematicalProofs ?? false,
      allowResearchPapers: autonomousConfig.allow_research_papers ?? existingSettings.allowResearchPapers ?? true,
      tier3Enabled: autonomousConfig.tier3_enabled ?? existingSettings.tier3Enabled ?? false,
      creativityEmphasisBoostEnabled: autonomousConfig.creativity_emphasis_boost_enabled ?? existingSettings.creativityEmphasisBoostEnabled ?? false,
      directorEnabled: autonomousConfig.autonomous_director_enabled ?? existingSettings.directorEnabled ?? false,
      directorNoProgressHours: autonomousConfig.director_no_progress_hours ?? existingSettings.directorNoProgressHours,
      directorResumeOnRestart: autonomousConfig.director_resume_on_restart ?? existingSettings.directorResumeOnRestart ?? false,
    });
  }, [autonomousConfig]);

  useEffect(() => {
    persistLeanOJSettings(leanojSettings);
  }, [leanojSettings]);

  const syncProviderAvailability = useCallback(async () => {
    let nextCapabilities = DEFAULT_CAPABILITIES;
    try {
      const featuresPayload = await api.getFeatures();
      nextCapabilities = normalizeFeaturesPayload(featuresPayload);
    } catch (err) {
      console.error('Failed to fetch runtime feature flags:', err);
    }

    setCapabilities(nextCapabilities);

    let lmResult = {
      available: false,
      has_models: false,
      model_count: 0,
      models: [],
      has_embedding_model: false,
      embedding_ready: false,
      embedding_message: nextCapabilities.genericMode
        ? 'LM Studio is intentionally disabled in this hosted deployment.'
        : null,
      error: nextCapabilities.lmStudioEnabled
        ? null
        : (nextCapabilities.genericMode
            ? 'LM Studio is intentionally disabled in this hosted deployment.'
            : null),
      generic_mode: nextCapabilities.genericMode,
    };

    if (nextCapabilities.lmStudioEnabled) {
      try {
        lmResult = await openRouterAPI.checkLMStudioAvailability();
      } catch (err) {
        console.error('Failed to check LM Studio availability:', err);
        lmResult = {
          available: false,
          has_models: false,
          model_count: 0,
          models: [],
          has_embedding_model: false,
          embedding_ready: false,
          embedding_message: err.message || 'Failed to check LM Studio embedding availability.',
          error: err.message || 'Failed to check LM Studio availability.',
          generic_mode: nextCapabilities.genericMode,
        };
      }
    }

    const loadedLmStudioModels = lmResult.models || [];
    const usableLmStudioChatModelId = getUsableLoadedLmStudioChatModelId(loadedLmStudioModels);
    const hasUsableLmStudioChatModel = Boolean(usableLmStudioChatModelId);
    const hasLmStudioEmbeddingModel = Boolean(lmResult.has_embedding_model || lmResult.embedding_ready);
    const nextLmStudioStatus = {
      ...lmResult,
      usable_chat_model_id: usableLmStudioChatModelId,
      has_usable_chat_model: hasUsableLmStudioChatModel,
      has_embedding_model: hasLmStudioEmbeddingModel,
    };
    const lmAvailable = nextCapabilities.lmStudioEnabled && Boolean(lmResult.available && lmResult.has_models);
    setLmStudioStatus(nextLmStudioStatus);
    setLmStudioAvailable(lmAvailable);

    let keyStatus = { has_key: false };
    let keyStatusOk = false;
    // Retry aggressively (up to ~20s) to cover backend cold-start. The
    // `/api/openrouter/api-key-status` endpoint is trivial (memory lookup),
    // so any failure here means the backend literally is not yet accepting
    // HTTP — we must NOT declare "no key" to the UI on that basis, because
    // the real state is "unknown" and declaring it false would incorrectly
    // open the startup provider setup modal over a stored key.
    const delays = [200, 400, 800, 1200, 1500, 2000, 2000, 2500, 2500, 3000, 3000];
    for (let attempt = 0; attempt < delays.length; attempt += 1) {
      try {
        keyStatus = await openRouterAPI.getApiKeyStatus();
        if (keyStatus.has_key && keyStatus.validation_state !== 'valid') {
          keyStatus = await openRouterAPI.validateCurrentApiKey();
        }
        keyStatusOk = true;
        break;
      } catch (err) {
        if (attempt === delays.length - 1) {
          console.warn('OpenRouter key-status probe still unreachable after initial cold-start window; background poller will retry.', err);
        }
        await new Promise((resolve) => setTimeout(resolve, delays[attempt]));
      }
    }

    let oauthConfigured = false;
    try {
      const cloudStatus = await cloudAccessAPI.getStatus();
      oauthConfigured = hasConfiguredCloudAccessProvider(cloudStatus);
    } catch {
      oauthConfigured = false;
    }

    let vllmStatus = { configured: false, available: false };
    if (nextCapabilities.vllmAvailable && !nextCapabilities.genericMode) {
      try {
        vllmStatus = await vllmAPI.getAvailability();
      } catch (err) {
        console.debug('Failed to check vLLM availability:', err);
      }
    }

    const keyPresence = resolveOpenRouterKeyPresence(keyStatus);
    const finalHasOpenRouterKey = keyPresence.hasKey;
    if (keyPresence.unreachable) {
      console.warn('OpenRouter could not be reached to verify the stored API key; keeping it until the connection returns.');
    }
    if (keyStatusOk) {
      setHasOpenRouterKey(finalHasOpenRouterKey);
      setHasCloudAccess(finalHasOpenRouterKey || oauthConfigured);
    }

    let availableModels = [];
    if (nextCapabilities.lmStudioEnabled && lmAvailable) {
      try {
        const data = await api.getModels();
        availableModels = data.models || data || [];
        setModels(availableModels);
      } catch (err) {
        console.error('Failed to fetch LM Studio models:', err);
        setModels([]);
      }
    } else {
      setModels([]);
    }

    return {
      capabilities: nextCapabilities,
      lmAvailable,
      hasOpenRouterKey: finalHasOpenRouterKey,
      hasCloudAccess: finalHasOpenRouterKey || oauthConfigured,
      keyStatusReachable: keyStatusOk,
      hasUsableLmStudioChatModel,
      hasLmStudioEmbeddingModel,
      lmStudioStatus: nextLmStudioStatus,
      defaultLmStudioModelId: usableLmStudioChatModelId,
      vllmStatus,
    };
  }, []);

  const refreshConnectivityStatus = useCallback(async () => {
    try {
      const status = await connectivityAPI.getStatus();
      setConnectivityStatus(status);
      return status;
    } catch (error) {
      console.debug('Failed to fetch connectivity status:', error);
      return null;
    }
  }, []);

  useEffect(() => {
    syncProviderAvailability();
    refreshConnectivityStatus();
  }, [syncProviderAvailability, refreshConnectivityStatus]);

  useEffect(() => {
    const interval = setInterval(() => {
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
        return;
      }
      refreshConnectivityStatus();
    }, 15000);
    return () => clearInterval(interval);
  }, [refreshConnectivityStatus]);

  // Fetch update notices on mount, then every 4 hours until one is shown or dismissed.
  useEffect(() => {
    if (updateNoticeDismissed || updateNotice?.update_available) {
      return undefined;
    }

    let cancelled = false;
    const fetchUpdateNotice = async () => {
      try {
        const notice = await api.getUpdateNotice();
        if (!cancelled && notice && notice.update_available) {
          setUpdateNotice(notice);
        }
      } catch {
        // Backend unreachable, skip this cycle.
      }
    };

    fetchUpdateNotice();
    const intervalId = window.setInterval(fetchUpdateNotice, UPDATE_NOTICE_POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [updateNoticeDismissed, updateNotice]);

  useEffect(() => {
    if (capabilities.lmStudioEnabled) {
      return;
    }

    setConfig((prev) => {
      const next = normalizeAggregatorConfigForCapabilities(prev, false);
      return JSON.stringify(next) === JSON.stringify(prev) ? prev : next;
    });

    setAutonomousConfig((prev) => {
      const next = normalizeAutonomousConfigForCapabilities(prev, false);
      return JSON.stringify(next) === JSON.stringify(prev) ? prev : next;
    });

    const startupChoice = localStorage.getItem(STARTUP_PROVIDER_CHOICE_STORAGE_KEY);
    if (startupChoice === LM_STUDIO_STARTUP_CHOICE || startupChoice === VLLM_STARTUP_CHOICE) {
      localStorage.removeItem(STARTUP_PROVIDER_CHOICE_STORAGE_KEY);
    }
  }, [capabilities.lmStudioEnabled]);

  // Periodically re-check cloud access status to keep indicator in sync.
  // We poll aggressively (5s) because the state mostly flips from "unknown"
  // to "known" shortly after backend startup, and users notice any delay as
  // "my key didn't save."
  useEffect(() => {
    const interval = setInterval(async () => {
      try {
        let keyStatus = await openRouterAPI.getApiKeyStatus();
        if (
          keyStatus.has_key
          && !['valid', 'invalid'].includes(keyStatus.validation_state)
        ) {
          keyStatus = await openRouterAPI.validateCurrentApiKey();
        }
        const { hasKey } = resolveOpenRouterKeyPresence(keyStatus);
        setHasOpenRouterKey(hasKey);
        try {
          const cloudStatus = await cloudAccessAPI.getStatus();
          setHasCloudAccess(hasKey || hasConfiguredCloudAccessProvider(cloudStatus));
        } catch {
          setHasCloudAccess(hasKey);
        }
      } catch {
        // Backend unreachable, skip this cycle
      }
    }, 5000);

    return () => clearInterval(interval);
  }, []);

  // Periodically re-check LM Studio availability so the header indicator
  // recovers when LM Studio finishes starting after the initial page load
  // (e.g. MOTO launches the browser before LM Studio's local server is
  // ready to serve /v1/models). Without this, the first check returns
  // unavailable and the "LM Studio Offline" badge sticks for the entire
  // session even while nomic embedding calls are succeeding.
  useEffect(() => {
    if (!capabilities.lmStudioEnabled) {
      return undefined;
    }

    const interval = setInterval(() => {
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
        return;
      }
      syncProviderAvailability().catch(() => {
        // Backend unreachable or transient failure, skip this cycle
      });
    }, 15000);

    return () => clearInterval(interval);
  }, [capabilities.lmStudioEnabled, syncProviderAvailability]);

  // Re-sync provider availability immediately when the tab becomes visible
  // again. Users often switch to LM Studio to load a model and then return;
  // waiting up to 15s for the next interval tick feels broken.
  useEffect(() => {
    if (!capabilities.lmStudioEnabled) {
      return undefined;
    }
    if (typeof document === 'undefined') {
      return undefined;
    }

    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible') {
        syncProviderAvailability().catch(() => {});
      }
    };

    document.addEventListener('visibilitychange', handleVisibilityChange);
    return () => {
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    };
  }, [capabilities.lmStudioEnabled, syncProviderAvailability]);

  // Check autonomous research status on mount (handles page refresh while running)
  // CRITICAL: Always load all data (brainstorms, papers, stats) on startup,
  // even when not running. This ensures users see existing data immediately
  // without having to click Start first.
  useEffect(() => {
    const checkInitialStatus = async () => {
      const requestId = ++autonomousStatusRequestRef.current;
      try {
        const [status, brainstormsData, papersData, stats] = await Promise.all([
          autonomousAPI.getStatus(),
          autonomousAPI.getBrainstorms(),
          autonomousAPI.getPapers(),
          autonomousAPI.getStats()
        ]);
        
        // ALWAYS load brainstorms, papers, and stats regardless of running state
        // This ensures data is visible on app startup without needing to click Start
        setBrainstorms(brainstormsData.brainstorms || []);
        setPapers(papersData.papers || []);
        setAutonomousStats(stats);
        applyAutonomousStatus(status, requestId);
      } catch (error) {
        console.error('Failed to check initial autonomous status:', error);
      }
    };
    
    checkInitialStatus();
  }, [applyAutonomousStatus]);

  useEffect(() => {
    const reconcileFromStatus = async () => {
      const requestId = ++autonomousStatusRequestRef.current;
      try {
        const status = await autonomousAPI.getStatus();
        applyAutonomousStatus(status, requestId);
      } catch (error) {
        console.debug('Could not reconcile autonomous lifecycle:', error);
      }
    };
    const unsubscribe = websocket.on('connected', reconcileFromStatus);
    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible') {
        void reconcileFromStatus();
      }
    };
    document.addEventListener('visibilitychange', handleVisibilityChange);
    return () => {
      unsubscribe();
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    };
  }, [applyAutonomousStatus]);

  // Recover high-score critique popups from persisted paper metadata. WebSocket
  // events are best-effort, so a sleeping/closed browser can miss the live event.
  useEffect(() => {
    if (!papers || papers.length === 0) {
      return;
    }

    const recoveredNotifications = [];
    for (const paper of papers) {
      const averageRating = Number(paper.critique_avg);
      if (!Number.isFinite(averageRating) || averageRating < HIGH_SCORE_CRITIQUE_THRESHOLD) {
        continue;
      }

      const seenKey = getHighScoreCritiqueNotificationKey(paper.paper_id, averageRating, 'autonomous_paper');
      if (!seenKey || shownHighScoreCritiquesRef.current.has(seenKey)) {
        continue;
      }

      shownHighScoreCritiquesRef.current.add(seenKey);
      recoveredNotifications.push({
        id: `critique_recovered_${seenKey}_${Date.now()}`,
        paper_id: paper.paper_id,
        paper_title: paper.title || paper.paper_title || paper.paper_id,
        paper_type: 'autonomous_paper',
        average_rating: averageRating,
        timestamp: paper.created_at || new Date().toISOString(),
        seenKey,
        recovered: true,
      });
    }

    if (recoveredNotifications.length === 0) {
      return;
    }

    setCritiqueNotifications(prev => {
      const existingSeenKeys = new Set(prev.map(notification => notification.seenKey).filter(Boolean));
      const newNotifications = recoveredNotifications.filter(notification => !existingSeenKeys.has(notification.seenKey));
      if (newNotifications.length === 0) {
        return prev;
      }

      const newStack = [...prev, ...newNotifications];
      return newStack.length > 3 ? newStack.slice(-3) : newStack;
    });
  }, [papers]);

  useEffect(() => {
    const checkLeanOJStatus = async () => {
      try {
        const status = await leanojAPI.getStatus();
        setLeanojStatus(status);
        if (status.is_running) {
          setLeanojRunning(true);
          setAnyWorkflowRunning(true);
        }
      } catch (error) {
        console.error('Failed to check initial Proof Solver status:', error);
      }
    };
    checkLeanOJStatus();
  }, []);

  // WebSocket connection
  useEffect(() => {
    // Connect to WebSocket
    websocket.connect();

    return () => {
      websocket.disconnect();
    };
  }, []);

  // Replay proof-run activity a frozen, discarded, or reloaded tab never processed.
  useEffect(() => installProofRunActivityRecovery({ websocket, api: autonomousAPI }), []);

  useEffect(() => {
    let cancelled = false;

    const hydrateProviderNotifications = async () => {
      try {
        let payload;
        try {
          payload = await cloudAccessAPI.getProviderRecoveryEvents();
        } catch (recoveryError) {
          // Compatibility with backends from before the provider-neutral route.
          payload = await cloudAccessAPI.getProviderNotifications();
        }
        if (cancelled) {
          return;
        }
        const activityNotifications = [];
        (payload.notifications || []).forEach((notification) => {
          if (
            notification.reason === 'usage_limit_reached'
            && !isProviderUsageLimitActive(notification)
          ) {
            return;
          }
          if (notification.notification_kind === 'model_error') {
            addModelErrorNotification(setModelErrorNotifications, notification);
            return;
          }
          activityNotifications.push(notification);
          if (['provider_usage_limit_resumed', 'provider_cooldown_resumed'].includes(notification.event_type)) {
            return;
          }
          if (notification.event_type === 'provider_retry_cooldown') {
            return;
          }
          addOAuthProviderNotification(
            setCodexOAuthNotifications,
            notification,
            notification.provider || 'oauth',
          );
        });
        hydrateScopedProviderActivity(activityNotifications);
      } catch (error) {
        console.warn('Failed to hydrate provider notifications:', error);
      }
    };

    hydrateProviderNotifications();
    const unsubscribe = websocket.on('connected', hydrateProviderNotifications);
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, [hydrateScopedProviderActivity]);

  // Autonomous WebSocket event listeners
  // The 24/7 Director's solved popup stays until dismissed, also across reloads.
  const directorStatusForPopup = autonomousStatus?.director;
  useEffect(() => {
    const key = directorSolvedKey(directorStatusForPopup);
    if (!key) return;
    if (!dismissedDirectorSolvedRef.current) {
      dismissedDirectorSolvedRef.current = readDismissedDirectorSolved();
    }
    if (dismissedDirectorSolvedRef.current.has(key)) return;
    setDirectorSolvedNotifications(prev => (
      prev.some(item => item.key === key)
        ? prev
        : [...prev, {
          key,
          goal: directorStatusForPopup.goal || '',
          solved_at: directorStatusForPopup.solved_at,
        }]
    ));
  }, [directorStatusForPopup]);

  useEffect(() => {
    const unsubscribers = [];
    
    // Helper to add activity with limit (prevents unbounded array growth causing UI freeze)
    // Helper to get timestamp from server or fallback to client time
    const getTimestamp = (data) => data?._serverTimestamp || new Date().toISOString();
    const isSameAssistantRecallTarget = (left = {}, right = {}) => (
      (left.workflow_mode || '') === (right.workflow_mode || '') &&
      (left.target_kind || '') === (right.target_kind || '') &&
      (left.workflow_phase || '') === (right.workflow_phase || '') &&
      (left.source_type || '') === (right.source_type || '') &&
      (left.source_id || '') === (right.source_id || '')
    );
    const addActivity = (event) => {
      const normalizedEvent = normalizeActivityEvent(event);
      setAutonomousActivity(prev => {
        if (hasRecentProofActivityDuplicate(prev, normalizedEvent.event, normalizedEvent.data || {})) {
          return prev;
        }
        if (hasRecentAssistantProofPackDuplicate(prev, normalizedEvent.event, normalizedEvent.data || {}, normalizedEvent.timestamp)) {
          return prev;
        }
        if (hasRecentActivityDuplicate(prev, normalizedEvent)) {
          return prev;
        }
        if (normalizedEvent.event === 'assistant_proof_pack_updated') {
          const withoutPriorRecall = prev.filter((existing) => (
            existing.event !== 'assistant_proof_pack_updated' ||
            !isSameAssistantRecallTarget(existing.data || {}, normalizedEvent.data || {})
          ));
          return [...withoutPriorRecall, normalizedEvent].slice(-MAX_LIVE_ACTIVITY_EVENTS);
        }
        return [...prev, normalizedEvent].slice(-MAX_LIVE_ACTIVITY_EVENTS);
      });
    };
    const countTrailingRejections = (events) => {
      let count = 0;
      for (let index = events.length - 1; index >= 0; index -= 1) {
        const eventName = events[index]?.event || events[index]?.type || '';
        if (eventName === 'rejection_feedback_notice') {
          continue;
        }
        if (eventName.includes('rejected') || eventName === 'submission_rejected') {
          count += 1;
          continue;
        }
        break;
      }
      return count;
    };
    const addActivityWithRejectionFeedbackNotice = (event) => {
      setAutonomousActivity(prev => {
        const observedConsecutiveRejections = countTrailingRejections(prev) + 1;
        const nextEvents = [event];
        const shown = { first: false, tenth: false };
        for (let index = prev.length - 1; index >= 0; index -= 1) {
          const eventName = prev[index]?.event || prev[index]?.type || '';
          if (eventName === 'auto_research_started' || eventName === 'auto_research_resumed') {
            break;
          }
          if (eventName !== 'rejection_feedback_notice') {
            continue;
          }
          if (Number(prev[index]?.data?.consecutive_rejections) >= 10) {
            shown.tenth = true;
          } else {
            shown.first = true;
          }
        }
        if (shouldAddRejectionFeedbackNotice(event.data || {}, observedConsecutiveRejections, shown)) {
          nextEvents.push(buildRejectionFeedbackNoticeActivity(event.timestamp, {
            ...(event.data || {}),
            consecutive_rejections: observedConsecutiveRejections,
          }));
        }
        return [...prev, ...nextEvents].slice(-MAX_LIVE_ACTIVITY_EVENTS);
      });
    };
    const addLeanOJActivityFromGlobalAlert = (event) => {
      const normalizedEvent = normalizeActivityEvent(event);
      setLeanojActivity(prev => (
        hasRecentActivityDuplicate(prev, normalizedEvent)
          ? prev
          : [...prev, normalizedEvent].slice(-MAX_LIVE_ACTIVITY_EVENTS)
      ));
    };
    const shouldAddHungAlertToAutonomousFeed = (data = {}) => {
      const roleId = String(data.role_id || '').toLowerCase();
      if (roleId.startsWith('leanoj_')) {
        return false;
      }
      if (roleId.startsWith('autonomous_') || roleId.startsWith('proof_')) {
        return true;
      }
      if (autonomousRunningRef.current && (
        roleId.startsWith('aggregator_') ||
        roleId.startsWith('compiler_')
      )) {
        return true;
      }
      return false;
    };
    const isAutonomousTier2Active = () =>
      autonomousRunningRef.current && autonomousTierRef.current === 'tier2_paper_writing';
    const formatCompilerMode = (mode) => {
      switch (mode) {
        case 'outline_create':
          return 'Outline creation';
        case 'construction':
          return 'Construction';
        case 'outline_update':
          return 'Outline update';
        case 'review':
          return 'Review';
        case 'rigor':
          return 'Rigor';
        default:
          return mode || 'Compiler';
      }
    };
    const formatReason = (reasoning, maxLen = 140) => {
      if (!reasoning) return '';
      const cleaned = String(reasoning).replace(/\s+/g, ' ').trim();
      if (!cleaned) return '';
      return cleaned.length > maxLen ? `${cleaned.slice(0, maxLen)}...` : cleaned;
    };
    const proofName = formatProofName;
    const proofTarget = (data = {}) => data.theorem_statement || data.theorem_id || '';
    const proofRoundLabel = (data = {}) => {
      const round = Number(data.proof_round_index || 0);
      const maxRounds = Number(data.proof_max_rounds || 0);
      if (round <= 0) return '';
      if (
        data.run_mode === 'loop_with_pruning'
        || data.proof_run_unbounded === true
        || maxRounds === 0
      ) {
        return `Proof round ${round}`;
      }
      if (maxRounds <= 1) return '';
      return `Proof round ${round}/${maxRounds}`;
    };
    const formatProofCandidatesFoundMessage = (data = {}) => {
      const roundLabel = proofRoundLabel(data);
      const prefix = roundLabel ? `${roundLabel} discovery` : 'Proof discovery';
      return proofCandidatesFoundText(data, prefix);
    };
    const proofLeanResponse = (data = {}) => formatProofLeanResponse(data, {
      formatError: (text) => formatReason(text, 960),
      emptyFallback: DEFAULT_EMPTY_PROOF_FEEDBACK,
    });
    const formatProofNoveltyTier = (tier) => {
      switch (tier) {
        case 'major_mathematical_discovery':
          return 'Major mathematical discovery';
        case 'mathematical_discovery':
          return 'Mathematical discovery';
        case 'novel_variant':
          return 'Novel variant';
        case 'novel_formulation':
          return 'Novel formulation';
        case 'not_novel':
          return 'Not novel';
        case 'novel':
          return 'Novel';
        default:
          return tier ? String(tier).replace(/_/g, ' ') : 'Not rated';
      }
    };
    const proofNoveltyMessage = (data = {}) => {
      const tierLabel = formatProofNoveltyTier(data.novelty_tier || (data.is_novel ? 'novel' : 'not_novel'));
      const duplicateNote = data.duplicate ? ' (duplicate proof reused)' : '';
      const reason = formatReason(data.novelty_reasoning || data.reasoning || '', 240);
      const target = proofTarget(data);
      const isGroup = data.novelty_scope === 'group';
      const groupSize = getNoveltyGroupSize(data);
      const scopeLabel = isGroup
        ? `finite verified group${groupSize ? ` of ${groupSize} proofs` : ''}`
        : 'accepted Lean statement alone';
      const groupClaim = isGroup ? formatReason(data.novelty_group_claim || '', 240) : '';
      return `${proofName(data)} Lean 4 novelty validator rating (${scopeLabel}): ${tierLabel}${duplicateNote}${reason ? ` - ${reason}` : ''}${groupClaim ? ` Combined claim: ${groupClaim}` : ''}${target ? ` (${target})` : ''}`;
    };
    const proofNoveltyAssessmentStartedMessage = (data = {}) => {
      const target = proofTarget(data);
      const groupNote = data.verified_group_candidates_available
        ? ' Verified same-run group evidence is available if it establishes a stronger combined claim.'
        : '';
      return `${proofName(data)} novelty assessment started: ranking the mathematical result actually established by Lean-verified code.${groupNote}${target ? ` (${target})` : ''}`;
    };
    const isLeanOJProofEvent = (data = {}) => {
      const sourceType = String(data.source_type || '');
      const sourceId = String(data.source_id || '');
      const trigger = String(data.trigger || '');
      return sourceType === 'leanoj_final'
        || sourceType === 'leanoj_subproof'
        || sourceId.startsWith('leanoj_')
        || trigger.startsWith('leanoj');
    };
    const isManualProofEvent = (data = {}) => {
      const sourceId = String(data.source_id || '');
      const trigger = String(data.trigger || '');
      return sourceId === 'manual_aggregator'
        || sourceId === 'manual_compiler_current'
        || sourceId.startsWith('manual_compiler_')
        || sourceId.startsWith('compiler_manual_')
        || sourceId.startsWith('compiler_aggregator_')
        || trigger.startsWith('manual_compiler');
    };
    const isManualButtonProofEvent = (data = {}) => {
      const sourceId = String(data.source_id || '');
      return sourceId === 'manual_aggregator'
        || sourceId === 'manual_compiler_current';
    };
    const shouldShowAutonomousProofNovelty = (data = {}) => {
      if (isLeanOJProofEvent(data)) return false;
      if (isManualProofEvent(data)) return false;
      if (data.source_type === 'compiler_rigor' && !isAutonomousTier2Active()) return false;
      return true;
    };
    const shouldShowProofNoveltyNotification = (data = {}) => {
      if (isLeanOJProofEvent(data)) return false;
      if (data.source_type === 'compiler_rigor' && !isAutonomousTier2Active()) return false;
      return shouldShowAutonomousProofNovelty(data) || isManualButtonProofEvent(data);
    };
    const formatProofCheckCompleteMessage = (data = {}) => formatProofCheckCompleteText(data, {
      label: proofRoundLabel(data) || 'Proof check',
      detail: formatReason(data.message, 1800),
      includeTotal: true,
    });
    
    // Topic exploration events (pre-brainstorm candidate collection)
    unsubscribers.push(websocket.on('topic_exploration_started', (data) => {
      addActivity({
        event: 'topic_exploration_started',
        timestamp: getTimestamp(data),
        message: `Topic exploration started (target: ${data.target || 5} candidates${data.resumed_count ? `, resuming with ${data.resumed_count}` : ''})`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('topic_exploration_progress', (data) => {
      addActivity({
        event: 'topic_exploration_progress',
        timestamp: getTimestamp(data),
        message: `Exploration candidate ${data.accepted}/${data.target} accepted: ${data.latest_question ? data.latest_question.substring(0, 100) + '...' : ''}`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('topic_exploration_complete', (data) => {
      addActivity({
        event: 'topic_exploration_complete',
        timestamp: getTimestamp(data),
        message: `Topic exploration complete: ${data.accepted_count} candidates collected from ${data.total_attempts} attempts`,
        data
      });
    }));
    
    // Paper title exploration events (pre-title-selection candidate collection)
    unsubscribers.push(websocket.on('paper_title_exploration_started', (data) => {
      addActivity({
        event: 'paper_title_exploration_started',
        timestamp: getTimestamp(data),
        message: `Title exploration started (target: ${data.target || 5} candidate titles)`,
        data
      });
    }));

    [
      'solution_path_proposal_queued',
      'solution_path_proposal_reviewing',
      'solution_path_updated',
      'solution_path_proposal_rejected',
      'solution_path_proposal_retry_queued',
      'solution_path_proposal_user_repair_required',
      'solution_path_proposal_resumed',
    ].forEach((eventName) => {
      unsubscribers.push(websocket.on(eventName, (data = {}) => {
        const expectedMode = String(data.workflow_mode || data.mode || '');
        if (
          solutionPathFenceRef.current
          && !solutionPathEventMatches(data, solutionPathFenceRef.current, expectedMode)
        ) return;
        const activityEvent = buildSolutionPathActivityEvent(eventName, data);
        if (data.workflow_mode === 'leanoj') {
          setLeanojActivity((prev) => [...prev, activityEvent].slice(-MAX_LIVE_ACTIVITY_EVENTS));
        } else if (data.workflow_mode === 'autonomous') {
          setAutonomousActivity((prev) => [...prev, activityEvent].slice(-MAX_LIVE_ACTIVITY_EVENTS));
        }
      }));
    });
    
    unsubscribers.push(websocket.on('paper_title_exploration_progress', (data) => {
      addActivity({
        event: 'paper_title_exploration_progress',
        timestamp: getTimestamp(data),
        message: `Title candidate ${data.accepted}/${data.target} accepted`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('paper_title_exploration_complete', (data) => {
      addActivity({
        event: 'paper_title_exploration_complete',
        timestamp: getTimestamp(data),
        message: `Title exploration complete: ${data.accepted_count} candidates collected from ${data.total_attempts} attempts`,
        data
      });
    }));
    
    // Topic selection events
    unsubscribers.push(websocket.on('topic_selected', (data) => {
      addActivity({
        event: 'topic_selected',
        timestamp: getTimestamp(data),
        message: `Topic selected: ${data.topic_prompt}`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('topic_selection_rejected', (data) => {
      addActivityWithRejectionFeedbackNotice({
        event: 'topic_selection_rejected',
        timestamp: getTimestamp(data),
        message: `Topic selection rejected with feedback`,
        data
      });
    }));
    
    // Aggregator's direct submission events (per-submission with individual submitter_id)
    unsubscribers.push(websocket.on('submission_accepted', (data) => {
      if (!autonomousRunningRef.current) return;
      const modelName = data.submitter_model ? (data.submitter_model.split('/')[1] || data.submitter_model.substring(0, 15)) : 'N/A';
      const creativityPrefix = data.creativity_emphasized ? '(Creativity Emphasized) ' : '';
      addActivity({
        event: 'submission_accepted',
        timestamp: getTimestamp(data),
        message: `${creativityPrefix}Submitter ${data.submitter_id} [${modelName}]: ✓ ACCEPTED (total: ${data.total_acceptances})`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('submission_rejected', (data) => {
      if (!autonomousRunningRef.current) return;
      const modelName = data.submitter_model ? (data.submitter_model.split('/')[1] || data.submitter_model.substring(0, 15)) : 'N/A';
      const creativityPrefix = data.creativity_emphasized ? '(Creativity Emphasized) ' : '';
      addActivityWithRejectionFeedbackNotice({
        event: 'submission_rejected',
        timestamp: getTimestamp(data),
        message: `${creativityPrefix}Submitter ${data.submitter_id} [${modelName}]: ✗ REJECTED WITH FEEDBACK (total: ${data.total_rejections})`,
        data
      });
    }));
    
    // Completion review events
    unsubscribers.push(websocket.on('completion_review_started', (data) => {
      addActivity({
        event: 'completion_review_started',
        timestamp: getTimestamp(data),
        message: `Completion review started`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('completion_review_result', (data) => {
      addActivity({
        event: 'completion_review_result',
        timestamp: getTimestamp(data),
        message: `Decision: ${data.decision}`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('manual_paper_writing_triggered', (data) => {
      addActivity({
        event: 'manual_paper_writing_triggered',
        timestamp: getTimestamp(data),
        message: `Manual override: Forcing paper writing for ${data.topic_id} (${data.submission_count} submissions)`,
        data
      });
    }));
    
    // Paper events
    unsubscribers.push(websocket.on('paper_writing_started', (data) => {
      autonomousTierRef.current = 'tier2_paper_writing';
      addActivity({
        event: 'paper_writing_started',
        timestamp: getTimestamp(data),
        message: `Paper writing started: ${data.title}`,
        data
      });
    }));

    // Compiler writing activity events (Tier 2 paper writing internals)
    unsubscribers.push(websocket.on('compiler_acceptance', (data) => {
      if (!isAutonomousTier2Active()) return;
      const modeLabel = formatCompilerMode(data.mode);
      const iterationSuffix = data.iteration ? ` (iteration ${data.iteration})` : '';
      addActivity({
        event: 'compiler_acceptance',
        timestamp: getTimestamp(data),
        message: `${modeLabel}: ✓ ACCEPTED${iterationSuffix}`,
        data
      });
    }));

    unsubscribers.push(websocket.on('compiler_rejection', (data) => {
      if (!isAutonomousTier2Active()) return;
      const modeLabel = formatCompilerMode(data.mode);
      const iterationSuffix = data.iteration ? ` (iteration ${data.iteration})` : '';
      const reason = formatReason(data.reasoning);
      addActivity({
        event: 'compiler_rejection',
        timestamp: getTimestamp(data),
        message: `${modeLabel}: ✗ REJECTED${iterationSuffix}${reason ? ` - ${reason}` : ''}`,
        data
      });
    }));

    unsubscribers.push(websocket.on('compiler_decline', (data) => {
      if (!isAutonomousTier2Active()) return;
      const modeLabel = formatCompilerMode(data.mode);
      const reason = formatReason(data.reasoning, 100);
      addActivity({
        event: 'compiler_decline',
        timestamp: getTimestamp(data),
        message: `${modeLabel}: ↷ DECLINED${reason ? ` - ${reason}` : ''}`,
        data
      });
    }));

    unsubscribers.push(websocket.on('outline_locked', (data) => {
      if (!isAutonomousTier2Active()) return;
      addActivity({
        event: 'outline_locked',
        timestamp: getTimestamp(data),
        message: `Outline locked after ${data.total_iterations || data.iteration || '?'} iteration(s)`,
        data
      });
    }));
    
    // Critique phase events (paper writing substages)
    unsubscribers.push(websocket.on('critique_phase_started', (data) => {
      addActivity({
        event: 'critique_phase_started',
        timestamp: getTimestamp(data),
        message: `Critique phase started (Paper v${data.paper_version || '?'}, target: ${data.target_critiques || 3} attempts)`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('critique_progress', (data) => {
      // Only log every few updates to avoid spam
      if (data.total_attempts % 2 === 0 || data.total_attempts >= data.target) {
        addActivity({
          event: 'critique_progress',
          timestamp: getTimestamp(data),
          message: `Critique progress: ${data.acceptances} accepted, ${data.rejections} rejected (${data.total_attempts}/${data.target} attempts)`,
          data
        });
      }
    }));
    
    unsubscribers.push(websocket.on('self_review_appended', (data) => {
      addActivity({
        event: 'self_review_appended',
        timestamp: getTimestamp(data),
        message: `AI self-review appended (${data.critique_count || 0} accepted critique${data.critique_count === 1 ? '' : 's'})`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('critique_phase_ended', (data) => {
      addActivity({
        event: 'critique_phase_ended',
        timestamp: getTimestamp(data),
        message: `Critique phase complete (self-review appended: ${data.self_review_appended ? 'yes' : 'no'})`,
        data
      });
    }));
    
    // Phase transitions during paper writing
    unsubscribers.push(websocket.on('phase_transition', (data) => {
      const fromPhase = data.from_phase || '?';
      const toPhase = data.to_phase || '?';
      const trigger = data.trigger || 'complete';
      addActivity({
        event: 'phase_transition',
        timestamp: getTimestamp(data),
        message: `Phase transition: ${fromPhase} → ${toPhase} (${trigger})`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('paper_completed', (data) => {
      addActivity({
        event: 'paper_completed',
        timestamp: getTimestamp(data),
        message: `Paper completed: ${data.title}`,
        data
      });
      // Refresh papers list
      autonomousAPI.getPapers().then(res => setPapers(res.papers || [])).catch(console.error);
    }));
    
    unsubscribers.push(websocket.on('paper_redundancy_review', (data) => {
      addActivity({
        event: 'paper_redundancy_review',
        timestamp: getTimestamp(data),
        message: `Redundancy review: ${data.should_remove ? 'Removing paper' : 'No removal'}`,
        data
      });
    }));

    unsubscribers.push(websocket.on('proof_framing_decided', (data) => {
      addActivity({
        event: 'proof_framing_decided',
        timestamp: getTimestamp(data),
        message: formatProofFramingDecidedMessage(data),
        data
      });
    }));

    const handleAutonomousAssistantEvent = (eventName, data) => {
      const workflowMode = String(data.workflow_mode || '');
      if (workflowMode !== 'autonomous') {
        return;
      }
      if (!autonomousRunningRef.current) {
        return;
      }
      addActivity({
        event: eventName,
        timestamp: getTimestamp(data),
        message: formatAssistantProofPackEventMessage(eventName, data),
        data
      });
    };
    unsubscribers.push(websocket.on('assistant_proof_pack_updated', (data) => {
      handleAutonomousAssistantEvent('assistant_proof_pack_updated', data);
    }));
    unsubscribers.push(websocket.on('assistant_proof_pack_failed', (data) => {
      handleAutonomousAssistantEvent('assistant_proof_pack_failed', data);
    }));

    unsubscribers.push(websocket.on('proof_check_started', (data) => {
      setProofRefreshToken((prev) => prev + 1);
    }));

    [
      'proof_run_started',
      'proof_run_queued',
      'proof_run_round_started',
      'proof_run_round_complete',
      'proof_run_stopping',
      'proof_run_stopped',
      'proof_run_provider_paused',
      'proof_run_repair_required',
      'proof_run_terminal',
      'proof_run_failed',
      'proof_pruning_queued',
      'proof_pruning_started',
      'proof_pruning_provider_paused',
      'proof_pruning_repair_required',
      'proof_pruning_applied',
      'proof_pruning_no_prune',
      'proof_pruning_rejected',
      'proof_pruning_error',
    ].forEach((eventName) => {
      unsubscribers.push(websocket.on(eventName, (data = {}) => {
        setProofRefreshToken((prev) => prev + 1);
        if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
        addActivity({
          event: eventName,
          timestamp: getTimestamp(data),
          message: formatProofRunEventMessage(eventName, data),
          data,
        });
      }));
    });

    unsubscribers.push(websocket.on('proof_retry_scheduled', (data) => {
      setProofRefreshToken((prev) => prev + 1);
    }));

    unsubscribers.push(websocket.on('proof_retry_started', (data) => {
      setProofRefreshToken((prev) => prev + 1);
    }));

    unsubscribers.push(websocket.on('proof_check_no_candidates', (data) => {
      setProofRefreshToken((prev) => prev + 1);
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      const roundLabel = proofRoundLabel(data);
      addActivity({
        event: 'proof_check_no_candidates',
        timestamp: getTimestamp(data),
        message: formatEmptyProofDiscoveryMessage(
          roundLabel ? `${roundLabel} discovery` : 'Proof discovery',
        ),
        data
      });
    }));

    unsubscribers.push(websocket.on('proof_check_candidates_found', (data) => {
      setProofRefreshToken((prev) => prev + 1);
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      if (data.source_type === 'compiler_rigor' && !isAutonomousTier2Active()) return;
      addActivity({
        event: 'proof_check_candidates_found',
        timestamp: getTimestamp(data),
        message: formatProofCandidatesFoundMessage(data),
        data
      });
    }));

    [
      'proof_candidate_list_review_started',
      'proof_candidate_list_review_accepted',
      'proof_candidate_list_review_rejected',
      'proof_candidate_list_review_interrupted',
      'proof_candidate_list_regeneration_started',
    ].forEach((eventName) => {
      unsubscribers.push(websocket.on(eventName, (data = {}) => {
        setProofRefreshToken((prev) => prev + 1);
        if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
        const messages = {
          proof_candidate_list_review_started:
            `Validator review started for proof-list attempt ${data.list_attempt || 1} (${data.proposed_count || 0} proposed${masterProofCountNote(data, 'proposed')})`,
          proof_candidate_list_review_accepted:
            `Validator accepted proof-list attempt ${data.list_attempt || 1}: ${data.approved_count || 0}/${data.proposed_count || 0} novel candidates approved for Lean`,
          proof_candidate_list_review_rejected:
            `Validator rejected proof-list attempt ${data.list_attempt || 1}: ${data.approved_count || 0}/${data.proposed_count || 0} novel (at least one novel candidate required). Feedback: ${data.feedback || 'Regenerate more novel proof targets.'}`,
          proof_candidate_list_review_interrupted:
            data.message || `Validator proof-list review attempt ${data.list_attempt || 1} was interrupted without a semantic decision.`,
          proof_candidate_list_regeneration_started:
            `Regenerating proof candidates after Validator rejection (attempt ${data.list_attempt || 1})`,
        };
        addActivity({
          event: eventName,
          timestamp: getTimestamp(data),
          message: messages[eventName],
          data,
        });
      }));
    });

    ['proof_competitor_unavailable', 'proof_competition_unavailable'].forEach((event) => {
      unsubscribers.push(websocket.on(event, (data) => {
        if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
        addActivity({
          event,
          timestamp: getTimestamp(data),
          ...data,
          message: withRouteIdentity(
            data.message || 'Secondary proof model unavailable; research continues.',
            data,
          ),
        });
      }));
    });

    unsubscribers.push(websocket.on('proof_attempt_started', (data) => {
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      addActivity({
        event: 'proof_attempt_started',
        timestamp: getTimestamp(data),
        message: formatProofAttemptStartedMessage(data),
        data
      });
    }));

    unsubscribers.push(websocket.on('smt_check_error', (data) => {
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      addActivity({
        event: 'smt_check_error',
        timestamp: getTimestamp(data),
        message: `${proofName(data)} SMT error: ${formatReason(data.error_summary, 960) || proofTarget(data)}`,
        data
      });
    }));

    unsubscribers.push(websocket.on('proof_attempt_failed', (data) => {
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      addActivity({
        event: 'proof_attempt_failed',
        timestamp: getTimestamp(data),
        message: data.failure_kind === 'output_truncated' || data.lean_was_run === false
          ? `${proofName(data)}, Attempt ${data.attempt || '?'} final: ${data.message || 'Model output truncated before usable Lean code was returned; Lean 4 was not run.'}`
          : `${proofName(data)}, Attempt ${data.attempt || '?'} result: ${proofLeanResponse(data)}`,
        data
      });
    }));

    unsubscribers.push(websocket.on('proof_verified', (data) => {
      setProofRefreshToken((prev) => prev + 1);
    }));

    unsubscribers.push(websocket.on('proof_context_overflow', (data) => {
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      addActivity({
        event: 'proof_context_overflow',
        timestamp: getTimestamp(data),
        message: formatContextOverflowActivityMessage(data),
        data
      });
    }));

    const proofPruneEvents = [
      'proof_prune_review_queued',
      'proof_prune_review_started',
      'proof_prune_proposed',
      'proof_prune_no_change',
      'proof_prune_validation_started',
      'proof_prune_rejected',
      'proof_prune_stale',
      'proof_prune_applied',
      'proof_prune_provider_paused',
      'proof_prune_repair_required',
      'proof_prune_error'
    ];
    proofPruneEvents.forEach((eventName) => {
      unsubscribers.push(websocket.on(eventName, (data) => {
        if (eventName === 'proof_prune_applied') {
          setProofRefreshToken((prev) => prev + 1);
        }
        if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
        addActivity({
          event: eventName,
          timestamp: getTimestamp(data),
          message: withRouteIdentity(
            data.message || data.reason || eventName.replaceAll('_', ' '),
            data,
          ),
          data
        });
      }));
    });

    unsubscribers.push(websocket.on('proof_lean_accepted', (data) => {
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      addActivity({
        event: 'proof_lean_accepted',
        timestamp: getTimestamp(data),
        message: `${proofName(data)}, Attempt ${data.attempt || '?'} final: ${proofLeanResponse(data)}`,
        data
      });
    }));

    unsubscribers.push(websocket.on('proof_integrity_rejected', (data) => {
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      addActivity({
        event: 'proof_integrity_rejected',
        timestamp: getTimestamp(data),
        message: `${proofName(data)} proof feedback: integrity check rejected this attempt — ${formatReason(data.reason, 960) || proofTarget(data)}`,
        data
      });
    }));

    unsubscribers.push(websocket.on('proof_attempts_exhausted', (data) => {
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      addActivity({
        event: 'proof_attempts_exhausted',
        timestamp: getTimestamp(data),
        message: `${proofName(data)} terminated: proof attempts exhausted for ${proofTarget(data)}`,
        data
      });
    }));

    unsubscribers.push(websocket.on('master_proof_progress', (data) => {
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      addActivity({
        event: 'master_proof_progress',
        timestamp: getTimestamp(data),
        message: formatMasterProofMessage(data),
        data
      });
    }));

    unsubscribers.push(websocket.on('proof_truncation_recovery_exhausted', (data) => {
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      addActivity({
        event: 'proof_truncation_recovery_exhausted',
        timestamp: getTimestamp(data),
        message: data.message || `${proofName(data)} exhausted output-truncation recovery.`,
        data
      });
    }));

    unsubscribers.push(websocket.on('proof_novelty_assessment_started', (data) => {
      if (!shouldShowAutonomousProofNovelty(data)) return;
      addActivity({
        event: 'proof_novelty_assessment_started',
        timestamp: getTimestamp(data),
        message: proofNoveltyAssessmentStartedMessage(data),
        data
      });
    }));

    unsubscribers.push(websocket.on('novel_proof_discovered', (data) => {
      setProofRefreshToken((prev) => prev + 1);
      const showAutonomousProofNovelty = shouldShowAutonomousProofNovelty(data);
      const showProofNoveltyNotification = shouldShowProofNoveltyNotification(data);
      if (showAutonomousProofNovelty) {
        addActivity({
          event: 'novel_proof_discovered',
          timestamp: getTimestamp(data),
          message: proofNoveltyMessage(data),
          data
        });
      }
      if (!showProofNoveltyNotification) {
        return;
      }
      setProofNotifications((prev) => {
        const proofScope = data.proof_scope || data.scope || (isManualProofEvent(data) ? 'manual' : 'autonomous');
        const next = [
          ...prev,
          {
            id: `proof_${data.proof_id}_${Date.now()}`,
            proof_id: data.proof_id,
            proof_scope: proofScope,
            session_id: data.session_id || '',
            theorem_statement: data.theorem_statement,
            source_type: data.source_type,
            source_id: data.source_id,
            novelty_tier: data.novelty_tier || 'mathematical_discovery',
            novelty_scope: data.novelty_scope || 'standalone',
            novelty_group_claim: data.novelty_group_claim || '',
            novelty_group_proof_ids: Array.isArray(data.novelty_group_proof_ids)
              ? data.novelty_group_proof_ids
              : [],
            timestamp: getTimestamp(data),
          }
        ];
        return next.length > MAX_PROOF_NOTIFICATIONS
          ? next.slice(-MAX_PROOF_NOTIFICATIONS)
          : next;
      });
    }));

    unsubscribers.push(websocket.on('known_proof_verified', (data) => {
      setProofRefreshToken((prev) => prev + 1);
      if (shouldShowAutonomousProofNovelty(data)) {
        addActivity({
          event: 'known_proof_verified',
          timestamp: getTimestamp(data),
          message: proofNoveltyMessage(data),
          data
        });
      }
    }));

    unsubscribers.push(websocket.on('proof_registration_duplicate', (data) => {
      setProofRefreshToken((prev) => prev + 1);
      if (shouldShowAutonomousProofNovelty(data)) {
        addActivity({
          event: 'proof_registration_duplicate',
          timestamp: getTimestamp(data),
          message: proofNoveltyMessage({ ...data, duplicate: true }),
          data: { ...data, duplicate: true }
        });
      }
    }));

    unsubscribers.push(websocket.on('proof_dependency_added', (data) => {
      if (isLeanOJProofEvent(data) || isManualProofEvent(data)) return;
      setLatestProofDependencyEvent(data);
      setProofRefreshToken((prev) => prev + 1);
    }));

    unsubscribers.push(websocket.on('proof_check_complete', (data) => {
      if (isLeanOJProofEvent(data)) return;
      if (isManualProofEvent(data)) {
        setProofRefreshToken((prev) => prev + 1);
        return;
      }
      if (data.source_type === 'compiler_rigor' && !isAutonomousTier2Active()) return;

      setProofRefreshToken((prev) => prev + 1);
      const message = formatProofCheckCompleteMessage(data);

      addActivity({
        event: 'proof_check_complete',
        timestamp: getTimestamp(data),
        message,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('auto_research_started', (data = {}) => {
      setAutonomousStarting(false);
      setAutonomousRunning(true);
      setAnyWorkflowRunning(true);
      setAutonomousStopping(false);
      addActivity({
        event: 'auto_research_started',
        timestamp: getTimestamp(data),
        message: 'Autonomous research started',
        data
      });
    }));
    
    unsubscribers.push(websocket.on('auto_research_resumed', (data) => {
      // Handle resume after crash/restart - sync running state
      console.log('Autonomous research resumed:', data);
      setAutonomousStarting(false);
      setAutonomousRunning(true);
      setAnyWorkflowRunning(true);
      setAutonomousStopping(false);
      if (data?.tier) {
        autonomousTierRef.current = data.tier;
      }
      addActivity({
        event: 'auto_research_resumed',
        timestamp: getTimestamp(data),
        message: `Research resumed (${data?.tier || 'unknown tier'})`,
        data
      });
      // Fetch latest status
      autonomousAPI.getStatus().then(status => {
        setAutonomousStatus(status);
      }).catch(console.error);
    }));
    
    DIRECTOR_EVENTS.forEach((eventName) => {
      unsubscribers.push(websocket.on(eventName, (data = {}) => {
        addActivity({
          event: eventName,
          timestamp: getTimestamp(data),
          message: formatDirectorEventMessage(eventName, data),
          data
        });
        // Refresh status so the Director card (and the solved popup) update; the
        // request fence keeps an older reply from overwriting a newer one.
        const requestId = ++autonomousStatusRequestRef.current;
        autonomousAPI.getStatus()
          .then((status) => applyAutonomousStatus(status, requestId))
          .catch(console.error);
      }));
    });

    ['autonomous_auto_resume_scheduled', 'autonomous_auto_resume_started', 'autonomous_auto_resume_failed']
      .forEach((eventName) => {
        unsubscribers.push(websocket.on(eventName, (data = {}) => {
          addActivity({
            event: eventName,
            timestamp: getTimestamp(data),
            message: formatAutoResumeEventMessage(eventName, data),
            data
          });
        }));
      });

    unsubscribers.push(websocket.on('auto_research_stopped', (data = {}) => {
      autonomousLifecycleGenerationRef.current += 1;
      if (data.terminal_event_id) {
        seenAutonomousTerminalEventsRef.current.add(data.terminal_event_id);
      }
      setAutonomousStarting(false);
      setAutonomousRunning(false);
      setAutonomousStopping(false);
      setAnyWorkflowRunning(false);
      autonomousTierRef.current = null;
      if (shouldRecordWorkflowStoppedActivity('auto_research_stopped', data)) {
        addActivity({
          event: 'auto_research_stopped',
          timestamp: getTimestamp(data),
          message: data.message || `Research stopped. Total: ${data.final_stats?.total_papers_completed || 0} papers`,
          data
        });
      }
      if (data.notification_kind === 'model_error') {
        if (data.notification_key) {
          setCodexOAuthNotifications(previous => previous.filter(
            notification => notification.notification_key !== data.notification_key
          ));
        }
        void addModelErrorNotification(
          setModelErrorNotifications,
          buildTerminalModelErrorNotification(data) || data,
        );
      }
    }));

    // Tier 3 events
    unsubscribers.push(websocket.on('tier3_started', (data) => {
      autonomousTierRef.current = 'tier3_final_answer';
      addActivity({
        event: 'tier3_started',
        timestamp: getTimestamp(data),
        message: `Tier 3 Final Answer generation started`,
        data
      });
      // Refresh status to update tier3 info
      autonomousAPI.getStatus().then(setAutonomousStatus).catch(console.error);
    }));
    
    // tier3_result - Backend sends this for certainty assessment result
    unsubscribers.push(websocket.on('tier3_result', (data) => {
      let message;
      if (data.result === 'continue_research') {
        // AI determined that existing papers don't provide a definitive answer yet
        message = 'AI assessment: No definitive answer can be derived from current research. Resuming autonomous research to generate more papers before attempting final answer again.';
      } else {
        message = `Certainty assessment: ${data.certainty_level || 'complete'} - Proceeding to generate final answer`;
      }
      addActivity({
        event: 'tier3_result',
        timestamp: getTimestamp(data),
        message,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('tier3_format_selected', (data) => {
      addActivity({
        event: 'tier3_format_selected',
        timestamp: getTimestamp(data),
        message: `Answer format: ${data.format === 'short_form' ? 'Short Form (Single Paper)' : 'Long Form (Volume)'}`,
        data
      });
    }));
    
    // tier3_volume_organized - Backend sends this event name (not tier3_volume_organization_complete)
    unsubscribers.push(websocket.on('tier3_volume_organized', (data) => {
      addActivity({
        event: 'tier3_volume_organized',
        timestamp: getTimestamp(data),
        message: `Volume organized: "${data.title}" (${data.chapters?.length || 0} chapters)`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('tier3_chapter_started', (data) => {
      addActivity({
        event: 'tier3_chapter_started',
        timestamp: getTimestamp(data),
        message: `Writing chapter ${data.chapter_order}: ${data.title}`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('tier3_chapter_complete', (data) => {
      addActivity({
        event: 'tier3_chapter_complete',
        timestamp: getTimestamp(data),
        message: `Chapter ${data.chapter_order} complete: ${data.title}`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('tier3_rejection', (data) => {
      addActivity({
        event: 'tier3_rejection',
        timestamp: getTimestamp(data),
        message: `Tier 3 submission rejected: ${data.phase || 'unknown phase'}`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('tier3_complete', (data) => {
      addActivity({
        event: 'tier3_complete',
        timestamp: getTimestamp(data),
        message: `🏆 FINAL ANSWER COMPLETE! ${data.format === 'short_form' ? 'Paper' : 'Volume'}: "${data.title}"`,
        data
      });
      // Refresh status to update tier3 info
      autonomousAPI.getStatus().then(setAutonomousStatus).catch(console.error);
    }));
    
    // Reference selection events
    unsubscribers.push(websocket.on('reference_selection_started', (data) => {
      addActivity({
        event: 'reference_selection_started',
        timestamp: getTimestamp(data),
        message: `Reference selection started (${data.mode})`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('reference_selection_complete', (data) => {
      addActivity({
        event: 'reference_selection_complete',
        timestamp: getTimestamp(data),
        message: `Reference selection complete: ${data.selected_count} papers selected`,
        data
      });
    }));
    
    // Paper writing resumed (after crash recovery)
    unsubscribers.push(websocket.on('paper_writing_resumed', (data) => {
      autonomousTierRef.current = 'tier2_paper_writing';
      addActivity({
        event: 'paper_writing_resumed',
        timestamp: getTimestamp(data),
        message: `Paper writing resumed: ${data.title}`,
        data
      });
    }));
    
    // Tier 3 additional events
    unsubscribers.push(websocket.on('tier3_forced', (data) => {
      addActivity({
        event: 'tier3_forced',
        timestamp: getTimestamp(data),
        message: `Tier 3 forced with mode: ${data.mode} (${data.completed_papers} papers available)`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('tier3_phase_changed', (data) => {
      addActivity({
        event: 'tier3_phase_changed',
        timestamp: getTimestamp(data),
        message: `Tier 3 phase: ${data.description || data.phase}`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('tier3_paper_started', (data) => {
      addActivity({
        event: 'tier3_paper_started',
        timestamp: getTimestamp(data),
        message: `Writing final answer paper: ${data.title}`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('tier3_short_form_complete', (data) => {
      addActivity({
        event: 'tier3_short_form_complete',
        timestamp: getTimestamp(data),
        message: `Short form paper complete: ${data.title}`,
        data
      });
    }));
    
    unsubscribers.push(websocket.on('tier3_long_form_complete', (data) => {
      addActivity({
        event: 'tier3_long_form_complete',
        timestamp: getTimestamp(data),
        message: `Long form volume complete: ${data.title} (${data.total_chapters} chapters)`,
        data
      });
    }));
    
    // OpenRouter privacy error event
    unsubscribers.push(websocket.on('openrouter_privacy_error', (data) => {
      console.error('OpenRouter privacy policy error:', data);
      setPrivacyWarningData(data);
      setShowPrivacyWarning(true);
      
      // Also add to activity log
      addActivity({
        event: 'openrouter_privacy_error',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message, data),
      });
    }));
    
    // OpenRouter rate limit event
    unsubscribers.push(websocket.on('openrouter_rate_limit', (data) => {
      console.warn('OpenRouter rate limit hit:', data);
      
      // Add to rate-limited models tracking
      setRateLimitedModels(prev => {
        const newMap = new Map(prev);
        newMap.set(data.model, new Date(data.retry_after));
        return newMap;
      });
      
      // Also add to activity log
      addActivity({
        event: 'openrouter_rate_limit',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || `⏳ Rate limit: ${data.model} (retry in 1 hour)`, data),
      });
    }));

    unsubscribers.push(websocket.on('free_model_rotated', (data) => {
      console.info('Free model rotated:', data);
      addActivity({
        event: 'free_model_rotated',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || `🔄 Model rotated: ${data.from_model} → ${data.to_model} (${data.role_id})`, data),
      });
    }));

    unsubscribers.push(websocket.on('free_model_auto_selector_used', (data) => {
      console.info('Free model auto-selector used:', data);
      addActivity({
        event: 'free_model_auto_selector_used',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || `🔄 Auto-selector backup: openrouter/free used for ${data.role_id}`, data),
      });
    }));

    unsubscribers.push(websocket.on('free_models_exhausted', (data) => {
      console.error('All free models exhausted:', data);
      addActivity({
        event: 'free_models_exhausted',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || `❌ All free models exhausted: ${data.message}`, data),
      });
    }));

    unsubscribers.push(websocket.on('context_overflow_error', (data) => {
      console.error('Context overflow:', data);
      const message = formatContextOverflowActivityMessage(data);
      const roleId = String(data?.role_id || '').toLowerCase();
      const workflowMode = String(data?.workflow_mode || '').toLowerCase();
      const event = {
        event: 'context_overflow_error',
        timestamp: getTimestamp(data),
        message,
        data
      };
      if (workflowMode === 'leanoj' || roleId.startsWith('leanoj_')) {
        addLeanOJActivityFromGlobalAlert(event);
      } else if (workflowMode === 'autonomous' || shouldAddHungAlertToAutonomousFeed(data)) {
        addActivity(event);
      }
      const modelErrorNotification = buildTerminalModelErrorNotification(data);
      if (modelErrorNotification) {
        void addModelErrorNotification(setModelErrorNotifications, modelErrorNotification);
      }
    }));

    unsubscribers.push(websocket.on(LEAN_WORKSPACE_REPAIR_REASON, (data = {}) => {
      const event = {
        event: LEAN_WORKSPACE_REPAIR_REASON,
        timestamp: getTimestamp(data),
        message: formatLeanWorkspaceRepairActivity(data),
        data,
      };
      const workflowMode = String(data.workflow_mode || '').toLowerCase();
      if (workflowMode === 'leanoj') {
        addLeanOJActivityFromGlobalAlert(event);
      } else if (workflowMode === 'autonomous') {
        // A child Aggregator/Compiler stop; the Autonomous terminal stop that
        // follows carries the durable repair popup.
        addActivity(event);
        return;
      } else if (workflowMode === 'aggregator' || workflowMode === 'compiler') {
        const setFeed = workflowMode === 'aggregator'
          ? setAggregatorProviderActivity
          : setCompilerProviderActivity;
        const feedEvent = normalizeActivityEvent({ ...event, type: LEAN_WORKSPACE_REPAIR_REASON });
        setFeed(previous => (
          hasRecentActivityDuplicate(previous, feedEvent)
            ? previous
            : [...previous, feedEvent].slice(-MAX_LIVE_ACTIVITY_EVENTS)
        ));
      }
      void addModelErrorNotification(
        setModelErrorNotifications,
        buildLeanWorkspaceRepairNotification(data),
      );
    }));

    unsubscribers.push(websocket.on('account_credits_exhausted', (data) => {
      console.error('Account credits exhausted:', data);
      addActivity({
        event: 'account_credits_exhausted',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || `❌ Account free credits depleted: ${data.message}`, data),
      });
      setCreditExhaustionNotifications(prev => {
        // Account credit exhaustion is account-wide: one popup, whichever role hit it.
        const roleId = 'Account';
        if (prev.some(n => n.role_id === roleId && n.reason === 'account_credits_exhausted')) return prev;
        return [...prev, {
          id: `account_exhausted_${Date.now()}`,
          role_id: roleId,
          reason: 'account_credits_exhausted',
          message: data.message || 'Account free credits depleted.',
          timestamp: getTimestamp(data)
        }];
      });
    }));

    // OpenRouter fallback event (credit exhaustion moved the role to its local fallback)
    unsubscribers.push(websocket.on('openrouter_fallback', (data) => {
      console.warn('OpenRouter fallback triggered:', data);
      addActivity({
        event: 'openrouter_fallback',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || `⚠️ OpenRouter credits exhausted for ${data.role_id} — fell back to ${data.fallback_model || 'its local fallback'}`, data),
      });
      setCreditExhaustionNotifications(prev => {
        const reason = data.reason || 'credit_exhaustion';
        if (prev.some(n => n.role_id === data.role_id && n.reason === reason)) return prev;
        return [...prev, {
          id: `fallback_${data.role_id}_${Date.now()}`,
          role_id: data.role_id,
          reason,
          message: data.message,
          fallback_model: data.fallback_model,
          fallback_provider: data.fallback_provider,
          timestamp: getTimestamp(data)
        }];
      });
    }));

    // OpenRouter fallback failed (no fallback configured — role stopped)
    unsubscribers.push(websocket.on('openrouter_fallback_failed', (data) => {
      console.error('OpenRouter fallback failed:', data);
      addActivity({
        event: 'openrouter_fallback_failed',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || `🛑 OpenRouter credits exhausted for ${data.role_id} — NO FALLBACK configured!`, data),
      });
      setCreditExhaustionNotifications(prev => {
        if (prev.some(n => n.role_id === data.role_id && n.reason === 'no_fallback_configured')) return prev;
        return [...prev, {
          id: `fallback_failed_${data.role_id}_${Date.now()}`,
          role_id: data.role_id,
          reason: 'no_fallback_configured',
          message: data.message,
          timestamp: getTimestamp(data)
        }];
      });
    }));

    unsubscribers.push(websocket.on('openai_codex_oauth_error', (data) => {
      console.error('OpenAI Codex OAuth error:', data);
      addScopedProviderActivity(data);
      addOAuthProviderNotification(setCodexOAuthNotifications, data, 'openai_codex_oauth');
    }));

    unsubscribers.push(websocket.on('oauth_provider_error', (data) => {
      console.error('OAuth provider error:', data);
      addScopedProviderActivity(data);
      addOAuthProviderNotification(setCodexOAuthNotifications, data, data.provider || 'oauth');
    }));

    unsubscribers.push(websocket.on('subscription_provider_error', (data) => {
      console.error('Subscription provider error:', data);
      addScopedProviderActivity(data);
      addOAuthProviderNotification(setCodexOAuthNotifications, data, data.provider || 'subscription_provider');
    }));

    unsubscribers.push(websocket.on('oauth_provider_usage_limited', (data) => {
      console.warn('OAuth provider usage limit:', data);
      addScopedProviderActivity(data);
      addOAuthProviderNotification(setCodexOAuthNotifications, data, data.provider || 'openai_codex_oauth');
    }));

    unsubscribers.push(websocket.on('provider_usage_limit_resumed', (data) => {
      console.info('Provider usage-limit cooldown ended:', data);
      addScopedProviderActivity({
        ...data,
        event_type: 'provider_usage_limit_resumed',
      });
      const provider = data.provider;
      setCodexOAuthNotifications(previous => previous.filter(notification => (
        notification.provider !== provider || notification.reason !== 'usage_limit_reached'
      )));
    }));

    unsubscribers.push(websocket.on('provider_cooldowns_cleared', (data) => {
      // A user's Start, Stop or Clear forgets every provider limit: the next
      // call tries the provider again, so no usage-limit popup stays up.
      console.info('Provider cooldowns cleared:', data);
      setCodexOAuthNotifications(previous => previous.filter(notification => (
        notification.reason !== 'usage_limit_reached'
      )));
    }));

    unsubscribers.push(websocket.on('provider_retry_cooldown', (data) => {
      console.info('Provider API retry cooldown:', data);
      addScopedProviderActivity({
        ...data,
        event_type: 'provider_retry_cooldown',
      });
    }));

    [MODEL_OUTPUT_NORMALIZED_EVENT, WOLFRAM_TOOL_USED_EVENT].forEach((eventType) => {
      unsubscribers.push(websocket.on(eventType, (data) => {
        addScopedProviderActivity({ ...data, event_type: eventType });
      }));
    });

    OPERATIONAL_ACTIVITY_EVENTS.forEach((eventType) => {
      unsubscribers.push(websocket.on(eventType, (data) => {
        const notification = contractFailureActivityNotification(eventType, data);
        if (notification) addScopedProviderActivity(notification);
      }));
    });

    unsubscribers.push(websocket.on('leanoj_provider_paused', (data) => {
      console.warn('Proof Solver paused for provider credits:', data);
      addActivity({
        event: 'leanoj_provider_paused',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || `Proof Solver paused until OpenRouter credits are reset: ${data.message || data.role_id || 'provider credits exhausted'}`, data),
      });
      setCreditExhaustionNotifications(prev => {
        const roleId = data.role_id || 'Proof Solver';
        if (prev.some(n => n.role_id === roleId && n.reason === 'provider_paused')) return prev;
        return [...prev, {
          id: `leanoj_provider_paused_${roleId}_${Date.now()}`,
          role_id: roleId,
          reason: 'provider_paused',
          message: data.message || 'Proof Solver is paused until OpenRouter credits are reset.',
          timestamp: getTimestamp(data)
        }];
      });
    }));

    unsubscribers.push(websocket.on('leanoj_provider_resumed', (data) => {
      console.info('Proof Solver provider pause resumed:', data);
      addActivity({
        event: 'leanoj_provider_resumed',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || 'Proof Solver resumed after OpenRouter reset.', data),
      });
    }));

    unsubscribers.push(websocket.on('autonomous_proof_provider_paused', (data) => {
      const { isCreditPause, message } = buildAutonomousProofProviderPauseActivity(data);
      console.warn('Autonomous proof verification paused for provider retry:', data);
      addActivity({
        event: 'autonomous_proof_provider_paused',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || message, data),
      });
      if (!isCreditPause) {
        return;
      }
      setCreditExhaustionNotifications(prev => {
        const roleId = `Autonomous Proof (${data.source_id || data.source_type || 'checkpoint'})`;
        if (prev.some(n => n.role_id === roleId && n.reason === 'provider_paused')) return prev;
        return [...prev, {
          id: `auto_proof_provider_paused_${Date.now()}`,
          role_id: roleId,
          reason: 'provider_paused',
          message: data.message || 'Autonomous proof verification is paused until OpenRouter credits are reset.',
          timestamp: getTimestamp(data)
        }];
      });
    }));

    unsubscribers.push(websocket.on('autonomous_proof_provider_resumed', (data) => {
      console.info('Autonomous proof verification resumed:', data);
      addActivity({
        event: 'autonomous_proof_provider_resumed',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || 'Autonomous proof verification resumed after OpenRouter reset.', data),
      });
    }));

    // Boost credits exhausted
    unsubscribers.push(websocket.on('boost_credits_exhausted', (data) => {
      console.warn('Boost credits exhausted:', data);
      addActivity({
        event: 'boost_credits_exhausted',
        timestamp: getTimestamp(data),
        ...data,
        message: withRouteIdentity(data.message || `⚠️ Boost credits exhausted for task ${data.task_id}`, data),
      });
      setCreditExhaustionNotifications(prev => {
        if (prev.some(n => n.reason === 'boost_credits_exhausted')) return prev;
        return [...prev, {
          id: `boost_exhausted_${Date.now()}`,
          role_id: `Boost (${data.task_id || 'unknown'})`,
          reason: 'boost_credits_exhausted',
          message: data.message || 'Boost API credits exhausted. Falling back to primary model.',
          timestamp: getTimestamp(data)
        }];
      });
    }));

    unsubscribers.push(websocket.on('openrouter_fallbacks_reset', (data) => {
      console.info('OpenRouter fallbacks reset:', data);
      addActivity({
        event: 'openrouter_fallbacks_reset',
        timestamp: getTimestamp(data),
        message: `OpenRouter reset: ${data.message}`,
        ...data
      });
      setCreditExhaustionNotifications([]);
    }));

    unsubscribers.push(websocket.on('hung_connection_alert', (data) => {
      console.warn('Hung connection alert:', data);
      const event = {
        event: 'hung_connection_alert',
        timestamp: getTimestamp(data),
        message: formatHungConnectionMessage(data),
        data
      };
      if (String(data.role_id || '').toLowerCase().startsWith('leanoj_')) {
        addLeanOJActivityFromGlobalAlert(event);
      } else if (shouldAddHungAlertToAutonomousFeed(data)) {
        addActivity(event);
      }
    }));

    unsubscribers.push(websocket.on(MASTER_PROOF_EXPANSION_EVENT, (data = {}) => {
      const event = {
        event: MASTER_PROOF_EXPANSION_EVENT,
        timestamp: getTimestamp(data),
        message: formatMasterProofExpansionMessage(data),
        data
      };
      if (String(data.role_id || '').toLowerCase().startsWith('leanoj_')) {
        addLeanOJActivityFromGlobalAlert(event);
      } else if (String(data.workflow_mode || '').toLowerCase() === 'manual_proof_check') {
        // A manual check's row belongs to the feed that owns its source.
        if (getManualProofProviderActivityFeed(data) === 'autonomous') addActivity(event);
      } else if (shouldAddHungAlertToAutonomousFeed(data)) {
        addActivity(event);
      }
    }));

    unsubscribers.push(websocket.on('final_answer_complete', (data) => {
      addActivity({
        event: 'final_answer_complete',
        timestamp: getTimestamp(data),
        message: `Final answer complete! Format: ${data.format}`,
        data
      });
      // Refresh status
      autonomousAPI.getStatus().then(setAutonomousStatus).catch(console.error);
    }));
    
    // Paper critique completed event (always fires, updates badge)
    unsubscribers.push(websocket.on('paper_critique_completed', (data) => {
      console.log('Paper critique completed:', data);
      // Refresh papers list to show updated critique rating badge on tile
      autonomousAPI.getPapers().then(res => setPapers(res.papers || [])).catch(console.error);
    }));
    
    // High-score critique notification event (only fires for ratings >= 6.25, shows popup)
    unsubscribers.push(websocket.on('high_score_critique', (data) => {
      console.log('High-score critique received:', data);
      const paperType = getCritiquePaperType(data);
      
      // Add to notification stack (max 3, FIFO)
      setCritiqueNotifications(prev => {
        const seenKey = getHighScoreCritiqueNotificationKey(data.paper_id, data.average_rating, paperType);
        if (seenKey && (seenHighScoreCritiquesRef.current.has(seenKey) || prev.some(notification => notification.seenKey === seenKey))) {
          return prev;
        }
        if (seenKey) {
          shownHighScoreCritiquesRef.current.add(seenKey);
        }

        const newNotification = {
          id: `critique_${data.paper_id}_${Date.now()}`,
          paper_id: data.paper_id,
          paper_title: data.paper_title,
          paper_type: paperType,
          average_rating: data.average_rating,
          novelty_rating: data.novelty_rating,
          correctness_rating: data.correctness_rating,
          impact_rating: data.impact_rating,
          timestamp: data.timestamp,
          seenKey
        };
        
        // Add to stack, keep max 3 (remove oldest if full)
        const newStack = [...prev, newNotification];
        if (newStack.length > 3) {
          return newStack.slice(-3); // Keep last 3
        }
        return newStack;
      });
      
      // Also add to activity log
      addActivity({
        event: 'high_score_critique',
        timestamp: getTimestamp(data),
        message: `⭐ High-score critique: ${data.paper_title} (avg: ${data.average_rating})`,
        data
      });
    }));
    
    return () => {
      unsubscribers.forEach(unsub => unsub());
    };
  }, []);

  useEffect(() => {
    const getTimestamp = (data = {}) => data?._serverTimestamp || data?.timestamp || new Date().toISOString();
    const shouldTrackLeanOJModelCall = (data = {}) => {
      const taskId = String(data.task_id || '');
      const roleId = String(data.role_id || '');
      const summary = String(data.result_summary || data.message || '').toLowerCase();
      return !(
        taskId === 'leanoj_sufficiency' ||
        taskId === 'leanoj_path' ||
        taskId === 'leanoj_path_val' ||
        summary.startsWith('sufficiency result:') ||
        summary.startsWith('path result:') ||
        (
          roleId === 'leanoj_path_validator' &&
          (summary.startsWith('decision: accept') || summary.startsWith('decision: reject'))
        )
      );
    };
    const addLeanOJActivity = (event, data = {}, message = '') => {
      const nextEvent = normalizeActivityEvent({
        event,
        timestamp: getTimestamp(data),
        message: message || data.message || data.reasoning || data.decision || data.phase || 'Proof Solver update',
        data,
      });
      setLeanojActivity(prev => {
        if (hasRecentAssistantProofPackDuplicate(prev, event, data, nextEvent.timestamp)) {
          return prev;
        }
        if (hasRecentActivityDuplicate(prev, nextEvent)) {
          return prev;
        }
        return [...prev, nextEvent].slice(-MAX_LIVE_ACTIVITY_EVENTS);
      });
    };
    const summarizeLeanOJText = (text = '', limit = 220) => {
      const cleaned = String(text || '').replace(/\s+/g, ' ').trim();
      return cleaned.length > limit ? `${cleaned.slice(0, limit)}...` : cleaned;
    };
    const formatModelName = (modelId = '') => {
      const cleaned = String(modelId || '').trim();
      if (!cleaned) return '';
      const displayName = cleaned.split('/').pop() || cleaned;
      return displayName.length > 32 ? `${displayName.slice(0, 32)}...` : displayName;
    };
    const formatLeanOJRole = (roleId = '') => {
      const cleaned = String(roleId || '').replace(/^leanoj_/, '').replace(/_/g, ' ').trim();
      return cleaned ? cleaned.replace(/\b\w/g, (char) => char.toUpperCase()) : 'Proof Solver Model';
    };
    const formatLeanOJDuration = (durationMs) => {
      if (durationMs === null || durationMs === undefined || Number.isNaN(Number(durationMs))) return '';
      const seconds = Number(durationMs) / 1000;
      return seconds >= 60 ? `${(seconds / 60).toFixed(1)}m` : `${seconds.toFixed(1)}s`;
    };
    const formatLeanOJCallResult = (data = {}) => {
      const role = formatLeanOJRole(data.role_id);
      const modelName = formatModelName(data.model) || 'model';
      const summary = summarizeLeanOJText(data.result_summary || data.message || '', 220);
      const attemptSuffix = Number(data.attempt || 1) > 1 ? `, attempt ${data.attempt}` : '';
      const duration = formatLeanOJDuration(data.duration_ms);
      const durationSuffix = duration ? `, ${duration}` : '';
      return `${role} [${modelName}]: ✓ RESULT${attemptSuffix}${durationSuffix}${summary ? ` - ${summary}` : ''}`;
    };
    const formatLeanOJBrainstormMessage = (data = {}, accepted = true) => {
      const submitterId = data.submitter_id ?? data.submitter ?? '?';
      const modelName = formatModelName(data.submitter_model || data.model) || 'N/A';
      const creativityPrefix = data.creativity_emphasized ? '(Creativity Emphasized) ' : '';
      const totalValue = accepted ? data.total_acceptances : data.total_rejections;
      const total = totalValue !== undefined ? ` (total: ${totalValue})` : '';
      const detail = accepted
        ? summarizeLeanOJText(data.submission_preview || data.submission, 160)
        : summarizeLeanOJText(
          data.rejection_reason
            || data.validator_summary
            || data.validator_reasoning
            || data.submission_preview
            || data.submission,
          160
        );
      return `${creativityPrefix}Brainstorm Submitter ${submitterId} [${modelName}]: ${accepted ? '✓ ACCEPTED' : '✗ REJECTED'}${total}${detail ? ` - ${detail}` : ''}`;
    };
    const formatLeanOJTopicValidationMessage = (data = {}, accepted = true) => {
      const submitterId = data.submitter_id ?? data.submitter ?? '?';
      const modelName = formatModelName(data.submitter_model || data.model) || 'N/A';
      const creativityPrefix = data.creativity_emphasized ? '(Creativity Emphasized) ' : '';
      const count = data.accepted_topics !== undefined && data.target_topics !== undefined
        ? ` (${data.accepted_topics}/${data.target_topics})`
        : '';
      const detail = summarizeLeanOJText(data.topic, 160);
      return `${creativityPrefix}Topic Submitter ${submitterId} [${modelName}]: ${accepted ? '✓ ACCEPTED' : '✗ REJECTED'}${count}${detail ? ` - ${detail}` : ''}`;
    };
    const leanOJProofName = (data = {}) => {
      const attempt = data.attempt || {};
      if (data.proof_label) return `Proof ${data.proof_label}`;
      if (data.source_type === 'leanoj_final' || attempt.target === 'final') return 'Final proof';
      if (data.source_type === 'leanoj_subproof' || data.subproof_id || data.subproof || attempt.target === 'subproof') return 'Proof fragment';
      return 'Proof';
    };
    const leanOJProofTarget = (data = {}) => {
      const attempt = data.attempt || {};
      const subproof = data.subproof || {};
      return data.theorem_statement
        || data.theorem_id
        || subproof.theorem_or_lemma
        || subproof.request
        || attempt.request
        || data.subproof_id
        || '';
    };
    const leanOJLeanResponse = (data = {}) => {
      const attempt = data.attempt || {};
      if (data.lean_response) {
        let response = data.lean_response;
        if (/timed out after/i.test(response) && !/Advanced Settings/.test(response)) {
          response = `${response} You can change this timeout in Advanced Settings.`;
        }
        return response;
      }
      if (data.proof_verified === true || attempt.success === true) return 'Lean 4 response: proof verified.';
      let error = summarizeLeanOJText(
        attempt.error_output || data.error_summary || data.error_output || data.reason || data.message || '',
        960
      );
      if (/timed out after/i.test(error) && !/Advanced Settings/.test(error)) {
        error = `${error} You can change this timeout in Advanced Settings.`;
      }
      return error ? `Lean 4 response: ${error} - proof not verified.` : 'Lean 4 response: proof not verified.';
    };
    const formatLeanOJNoveltyTier = (tier) => {
      switch (tier) {
        case 'major_mathematical_discovery':
          return 'Major mathematical discovery';
        case 'mathematical_discovery':
          return 'Mathematical discovery';
        case 'novel_variant':
          return 'Novel variant';
        case 'novel_formulation':
          return 'Novel formulation';
        case 'not_novel':
          return 'Not novel';
        case 'novel':
          return 'Novel';
        default:
          return tier ? String(tier).replace(/_/g, ' ') : 'Not rated';
      }
    };
    const leanOJNoveltyMessage = (data = {}) => {
      const tierLabel = formatLeanOJNoveltyTier(data.novelty_tier || (data.is_novel ? 'novel' : 'not_novel'));
      const duplicateNote = data.duplicate ? ' (duplicate proof reused)' : '';
      const reason = summarizeLeanOJText(data.novelty_reasoning || data.reasoning || '', 240);
      const target = leanOJProofTarget(data);
      const isGroup = data.novelty_scope === 'group';
      const groupSize = getNoveltyGroupSize(data);
      const scopeLabel = isGroup
        ? `finite verified group${groupSize ? ` of ${groupSize} proofs` : ''}`
        : 'accepted Lean statement alone';
      const groupClaim = isGroup
        ? summarizeLeanOJText(data.novelty_group_claim || '', 240)
        : '';
      return `${leanOJProofName(data)} Lean 4 novelty validator rating (${scopeLabel}): ${tierLabel}${duplicateNote}${reason ? ` - ${reason}` : ''}${groupClaim ? ` Combined claim: ${groupClaim}` : ''}${target ? ` (${target})` : ''}`;
    };
    const leanOJAttemptStartedMessage = (data = {}) => {
      const attemptNumber = data.attempt?.attempt || data.attempt || 1;
      const target = leanOJProofTarget(data);
      return `${leanOJProofName(data)}, Attempt ${attemptNumber} started${target ? `: ${target}` : ''}`;
    };
    const leanOJAttemptFinalMessage = (data = {}) => {
      const attemptNumber = data.attempt?.attempt || data.attempt || '?';
      return `${leanOJProofName(data)}, Attempt ${attemptNumber} final: ${leanOJLeanResponse(data)}`;
    };
    const isLeanOJProofEvent = (data = {}) => {
      const sourceType = String(data.source_type || '');
      const sourceId = String(data.source_id || '');
      const trigger = String(data.trigger || '');
      return sourceType === 'leanoj_final'
        || sourceType === 'leanoj_subproof'
        || sourceId.startsWith('leanoj_')
        || trigger.startsWith('leanoj');
    };
    const addLeanOJSharedProofActivity = (event, data = {}, messageFactory) => {
      if (!isLeanOJProofEvent(data)) return;
      setLeanojProofRefreshToken((prev) => prev + 1);
      addLeanOJActivity(event, data, messageFactory(data));
    };

    const handlers = [
      ['leanoj_started', (data) => {
        setLeanojRunning(true);
        addLeanOJActivity('leanoj_started', data, 'Proof Solver started');
      }],
      ['assistant_proof_pack_updated', (data) => {
        if (data.workflow_mode !== 'leanoj') return;
        addLeanOJActivity('assistant_proof_pack_updated', data, formatAssistantProofPackEventMessage('assistant_proof_pack_updated', data));
      }],
      ['assistant_proof_pack_failed', (data) => {
        if (data.workflow_mode !== 'leanoj') return;
        addLeanOJActivity('assistant_proof_pack_failed', data, formatAssistantProofPackEventMessage('assistant_proof_pack_failed', data));
      }],
      ['leanoj_stopped', (data) => {
        leanojLifecycleGenerationRef.current += 1;
        setLeanojRunning(false);
        setAnyWorkflowRunning(false);
        if (shouldRecordWorkflowStoppedActivity('leanoj_stopped', data)) {
          addLeanOJActivity(
            'leanoj_stopped',
            data,
            data?.message || 'Proof Solver stopped'
          );
        }
        leanojAPI.getStatus().then(setLeanojStatus).catch(console.error);
      }],
      ['leanoj_status_updated', (data) => setLeanojStatus(data)],
      ['leanoj_phase_changed', (data) => addLeanOJActivity('leanoj_phase_changed', data, `Proof Solver phase: ${data.phase || 'unknown'}`)],
      ['leanoj_model_call_completed', (data) => {
        if (shouldTrackLeanOJModelCall(data)) {
          addLeanOJActivity('leanoj_model_call_completed', data, formatLeanOJCallResult(data));
        }
      }],
      ['leanoj_model_call_failed', (data) => addLeanOJActivity('leanoj_model_call_failed', data, withRouteIdentity(`${formatLeanOJRole(data.role_id)} call failed${data.retryable ? '; retrying' : ''}: ${summarizeLeanOJText(data.message, 160)}`, data))],
      ['leanoj_role_json_retrying', (data) => addLeanOJActivity('leanoj_role_json_retrying', data, `Proof Solver role ${data.role_id || 'model'} returned invalid JSON; retrying attempt ${data.attempt || '?'}`)],
      ['leanoj_skip_brainstorm_requested', (data) => addLeanOJActivity('leanoj_skip_brainstorm_requested', data, 'Skip brainstorm requested')],
      ['leanoj_brainstorm_skip_deferred', (data) => addLeanOJActivity('leanoj_brainstorm_skip_deferred', data, 'Brainstorm skip queued after topic setup')],
      ['leanoj_brainstorm_skipped', (data) => addLeanOJActivity('leanoj_brainstorm_skipped', data, 'Brainstorm skipped; proceeding directly to proof solving')],
      ['leanoj_force_brainstorm_requested', (data) => addLeanOJActivity('leanoj_force_brainstorm_requested', data, 'Force recursive brainstorm requested')],
      ['leanoj_brainstorm_forced', (data) => addLeanOJActivity('leanoj_brainstorm_forced', data, 'Returning to recursive brainstorm with the current proof preserved')],
      ['leanoj_topic_submitters_started', (data) => addLeanOJActivity('leanoj_topic_submitters_started', data, `Topic submitters started (${data.submitter_count || 0} parallel submitters)`)],
      ['leanoj_topic_generation_started', (data) => addLeanOJActivity('leanoj_topic_generation_started', data, `Submitter ${data.submitter_id ?? data.submitter ?? '?'} generating topic ${data.topic_index || '?'}/${data.target_topics || 5}`)],
      ['leanoj_topic_empty', (data) => addLeanOJActivity('leanoj_topic_empty', data, `Topic submitter ${data.submitter_id ?? data.submitter ?? '?'} returned empty output on attempt ${data.attempt || '?'}`)],
      ['leanoj_topic_candidate_queued', (data) => addLeanOJActivity('leanoj_topic_candidate_queued', data, `Submitter ${data.submitter_id ?? data.submitter ?? '?'} queued topic for validation: ${summarizeLeanOJText(data.topic_preview, 140)}`)],
      ['leanoj_topic_batch_validation_started', (data) => addLeanOJActivity('leanoj_topic_batch_validation_started', data, `Topic validator reviewing batch of ${data.batch_size || 0} topic(s)`)],
      ['leanoj_topic_validated', (data) => addLeanOJActivity('leanoj_topic_validated', data, formatLeanOJTopicValidationMessage(data, true))],
      ['leanoj_topic_rejected', (data) => addLeanOJActivity('leanoj_topic_rejected', data, formatLeanOJTopicValidationMessage(data, false))],
      ['leanoj_recursive_brainstorm_started', (data) => addLeanOJActivity('leanoj_recursive_brainstorm_started', data, `Recursive brainstorm cycle ${data.cycle || '?'} ${data.resumed ? 'resumed' : 'started'}; targeting the current proof attempt`)],
      ['leanoj_topic_submitter_failed', (data) => addLeanOJActivity('leanoj_topic_submitter_failed', data, withRouteIdentity(`Topic submitter ${data.submitter || '?'} failed: ${summarizeLeanOJText(data.message, 160)}`, data))],
      ['leanoj_recursive_brainstorm_completed', (data) => addLeanOJActivity('leanoj_recursive_brainstorm_completed', data, `Recursive brainstorm cycle ${data.cycle || '?'} completed with ${data.accepted_delta || 0} new accepted ideas`)],
      ['leanoj_initial_topic_selected', (data) => addLeanOJActivity('leanoj_initial_topic_selected', data, `Initial topic: ${summarizeLeanOJText(data.topic, 140)}`)],
      ['leanoj_brainstorm_submitters_started', (data) => addLeanOJActivity('leanoj_brainstorm_submitters_started', data, `Brainstorm submitters started for ${data.phase || 'brainstorm'} (${data.submitter_count || 0} parallel submitters)`)],
      ['leanoj_brainstorm_submission_queued', (data) => addLeanOJActivity('leanoj_brainstorm_submission_queued', data, `Submitter ${data.submitter_id ?? data.submitter ?? '?'} queued brainstorm idea for validation: ${summarizeLeanOJText(data.submission_preview, 140)}`)],
      ['leanoj_brainstorm_submitter_failed', (data) => addLeanOJActivity('leanoj_brainstorm_submitter_failed', data, withRouteIdentity(`Brainstorm submitter ${data.submitter || '?'} failed: ${summarizeLeanOJText(data.message, 160)}`, data))],
      ['leanoj_brainstorm_batch_validation_started', (data) => addLeanOJActivity('leanoj_brainstorm_batch_validation_started', data, `Brainstorm validator reviewing batch of ${data.batch_size || 0} submission(s)`)],
      ['leanoj_brainstorm_accepted', (data) => addLeanOJActivity('leanoj_brainstorm_accepted', data, formatLeanOJBrainstormMessage(data, true))],
      ['leanoj_brainstorm_rejected', (data) => addLeanOJActivity('leanoj_brainstorm_rejected', data, formatLeanOJBrainstormMessage(data, false))],
      ['leanoj_brainstorm_phase_limit_reached', (data) => addLeanOJActivity('leanoj_brainstorm_phase_limit_reached', data, `Brainstorm phase limit reached for ${data.phase || 'brainstorm'} (${data.accepted_delta || 0}/${data.max_accepts || '?'})`)],
      ['leanoj_brainstorm_prune_review_complete', (data) => addLeanOJActivity('leanoj_brainstorm_prune_review_complete', data, 'Brainstorm prune review complete: no removal needed')],
      ['leanoj_brainstorm_prune_rejected', (data) => addLeanOJActivity('leanoj_brainstorm_prune_rejected', data, `Brainstorm prune rejected: ${summarizeLeanOJText(data.reasoning || data.reason, 140)}`)],
      ['leanoj_brainstorm_prune_applied', (data) => addLeanOJActivity('leanoj_brainstorm_prune_applied', data, `Brainstorm prune applied: ${summarizeLeanOJText(data.reasoning || data.reason, 140)}`)],
      ['leanoj_brainstorm_prune_apply_failed', (data) => addLeanOJActivity('leanoj_brainstorm_prune_apply_failed', data, 'Brainstorm prune apply failed')],
      ['leanoj_brainstorm_prune_error', (data) => addLeanOJActivity('leanoj_brainstorm_prune_error', data, data.message || 'Brainstorm prune review error')],
      ['leanoj_brainstorm_proof_failed', (data) => addLeanOJActivity('leanoj_brainstorm_proof_failed', data, `Brainstorm proof failed Lean gate: ${summarizeLeanOJText(data.feedback?.error_summary, 180)}`)],
      ['leanoj_brainstorm_proof_registration_failed', (data) => addLeanOJActivity('leanoj_brainstorm_proof_registration_failed', data, `Brainstorm proof registration failed: ${summarizeLeanOJText(data.error, 180)}`)],
      ['leanoj_brainstorm_proof_verified', (data) => {
        setLeanojProofRefreshToken((prev) => prev + 1);
        addLeanOJActivity('leanoj_brainstorm_proof_verified', data, `Brainstorm proof verified and accepted: ${leanOJProofTarget(data)}`);
      }],
      ['leanoj_path_decided', (data) => addLeanOJActivity('leanoj_path_decided', data, `Path decision: ${data.decision || ''}`)],
      ['leanoj_partial_proof_saved', (data) => addLeanOJActivity('leanoj_partial_proof_saved', data, `Partial proof saved: ${data.partial_proof?.request || data.partial_proof?.target || ''}`)],
      ['leanoj_master_proof_initialized', (data) => addLeanOJActivity('leanoj_master_proof_initialized', data, 'Proof Solver master proof initialized')],
      ['leanoj_master_proof_edit_started', (data) => addLeanOJActivity('leanoj_master_proof_edit_started', data, `Master proof edit started for final attempt ${data.next_verification_attempt || '?'}`)],
      ['leanoj_master_proof_edit_validation_started', (data) => addLeanOJActivity('leanoj_master_proof_edit_validation_started', data, `Master proof shortening validation started (${data.line_delta_removed || 0} line(s), ${data.char_delta_removed || 0} char(s) removed)`)],
      ['leanoj_master_proof_edit_applied', (data) => addLeanOJActivity('leanoj_master_proof_edit_applied', data, `Master proof edit accepted (version ${data.master_proof_version || '?'})`)],
      ['leanoj_master_proof_edit_rejected', (data) => addLeanOJActivity('leanoj_master_proof_edit_rejected', data, `Master proof edit rejected: ${summarizeLeanOJText(data.validator_feedback || data.error_summary || data.message, 180)}`)],
      ['leanoj_master_proof_stuck', (data) => addLeanOJActivity('leanoj_master_proof_stuck', data, data.continuing_final_cycle ? `Master proof stuck; continuing final cycle (${data.attempts_in_cycle || '?'} / ${data.max_attempts || '?'})` : `Master proof stuck; path requested: ${data.requested_path || 'unknown'}`)],
      ['leanoj_master_proof_progress_watchdog', (data) => addLeanOJActivity('leanoj_master_proof_progress_watchdog', data, data.continuing_final_cycle ? `Master proof watchdog fired; continuing final cycle (${data.attempts_in_cycle || '?'} / ${data.max_attempts || '?'})` : `Master proof watchdog returned to ${data.requested_path || 'path planning'}`)],
      ['leanoj_final_attempt_started', (data) => addLeanOJActivity('leanoj_final_attempt_started', data, leanOJAttemptStartedMessage(data))],
      ['leanoj_final_attempt_failed', (data) => addLeanOJActivity('leanoj_final_attempt_failed', data, leanOJAttemptFinalMessage(data))],
      ['leanoj_final_attempt_cycle_exhausted', (data) => addLeanOJActivity('leanoj_final_attempt_cycle_exhausted', data, data.message || 'Final attempt cycle exhausted; returning to path planning')],
      ['leanoj_final_verified', (data) => {
        setLeanojRunning(false);
        setAnyWorkflowRunning(false);
        setLeanojProofRefreshToken((prev) => prev + 1);
        addLeanOJActivity('leanoj_final_verified', data, `${leanOJProofName(data)} verified and accepted: ${leanOJProofTarget(data) || 'final Proof Solver submission'}`);
        leanojAPI.getStatus().then(setLeanojStatus).catch(console.error);
      }],
      ['proof_check_started', (data) => addLeanOJSharedProofActivity('proof_check_started', data, (eventData) => `Proof check started for ${eventData.source_type} ${eventData.source_id}`)],
      ['proof_check_no_candidates', (data) => addLeanOJSharedProofActivity(
        'proof_check_no_candidates',
        data,
        (eventData) => formatEmptyProofDiscoveryMessage(
          `Proof discovery for ${eventData.source_type} ${eventData.source_id}`,
        ),
      )],
      ['proof_check_candidates_found', (data) => addLeanOJSharedProofActivity('proof_check_candidates_found', data, (eventData) => `Proof candidates found: ${eventData.count || 0}`)],
      ['proof_attempt_started', (data) => addLeanOJSharedProofActivity('proof_attempt_started', data, leanOJAttemptStartedMessage)],
      ['proof_attempt_failed', (data) => addLeanOJSharedProofActivity('proof_attempt_failed', data, leanOJAttemptFinalMessage)],
      ['proof_lean_accepted', (data) => addLeanOJSharedProofActivity('proof_lean_accepted', data, leanOJAttemptFinalMessage)],
      ['proof_integrity_rejected', (data) => addLeanOJSharedProofActivity('proof_integrity_rejected', data, (eventData) => `${leanOJProofName(eventData)} error: integrity rejected - ${summarizeLeanOJText(eventData.reason || leanOJProofTarget(eventData), 960)}`)],
      ['proof_novelty_assessment_started', (data) => addLeanOJSharedProofActivity('proof_novelty_assessment_started', data, (eventData) => `${leanOJProofName(eventData)} novelty assessment started: ranking the result actually established by Lean-verified code${eventData.verified_group_candidates_available ? ' with verified same-run group evidence available' : ''}: ${leanOJProofTarget(eventData)}`)],
      ['proof_verified', (data) => addLeanOJSharedProofActivity('proof_verified', data, (eventData) => `${leanOJProofName(eventData)} verified and accepted: ${leanOJProofTarget(eventData)}`)],
      ['proof_attempts_exhausted', (data) => addLeanOJSharedProofActivity('proof_attempts_exhausted', data, (eventData) => `${leanOJProofName(eventData)} terminated: proof attempts exhausted for ${leanOJProofTarget(eventData)}`)],
      ['novel_proof_discovered', (data) => addLeanOJSharedProofActivity('novel_proof_discovered', data, leanOJNoveltyMessage)],
      ['known_proof_verified', (data) => addLeanOJSharedProofActivity('known_proof_verified', data, leanOJNoveltyMessage)],
      ['proof_registration_duplicate', (data) => addLeanOJSharedProofActivity('proof_registration_duplicate', data, (eventData) => leanOJNoveltyMessage({ ...eventData, duplicate: true }))],
      ['proof_dependency_added', (data) => addLeanOJSharedProofActivity('proof_dependency_added', data, () => 'Proof Solver proof dependency added')],
      ['proof_check_complete', (data) => addLeanOJSharedProofActivity('proof_check_complete', data, (eventData) => formatProofCheckCompleteText(eventData, { detail: String(eventData.message || '').replace(/\s+/g, ' ').trim() }))],
      ['leanoj_error', (data) => addLeanOJActivity('leanoj_error', data, data.message || 'Proof Solver error')],
      ['leanoj_cleared', (data) => {
        setLeanojRunning(false);
        setAnyWorkflowRunning(false);
        setLeanojActivity([]);
        setLeanojStatus(data);
        setLeanojProofRefreshToken((prev) => prev + 1);
      }],
    ];

    handlers.forEach(([event, handler]) => websocket.on(event, handler));
    return () => handlers.forEach(([event, handler]) => websocket.off(event, handler));
  }, []);

  // Poll for autonomous data while running
  useEffect(() => {
    if (!autonomousRunning) return;
    
    const interval = setInterval(async () => {
      const requestId = ++autonomousStatusRequestRef.current;
      try {
        const [status, brainstormsData, papersData, stats] = await Promise.all([
          autonomousAPI.getStatus(),
          autonomousAPI.getBrainstorms(),
          autonomousAPI.getPapers(),
          autonomousAPI.getStats()
        ]);
        
        applyAutonomousStatus(status, requestId);
        setBrainstorms(brainstormsData.brainstorms || []);
        setPapers(papersData.papers || []);
        setAutonomousStats(stats);
      } catch (error) {
        console.error('Failed to poll autonomous data:', error);
      }
    }, 3000);
    
    return () => clearInterval(interval);
  }, [autonomousRunning, applyAutonomousStatus]);

  useEffect(() => {
    if (!leanojRunning) return;

    const interval = setInterval(async () => {
      try {
        const status = await leanojAPI.getStatus();
        setLeanojStatus(status);
        if (!status.is_running) {
          setLeanojRunning(false);
        }
      } catch (error) {
        console.error('Failed to poll Proof Solver status:', error);
      }
    }, 3000);

    return () => clearInterval(interval);
  }, [leanojRunning]);
  
  // Clean up expired rate limits every minute
  useEffect(() => {
    const interval = setInterval(() => {
      setRateLimitedModels(prev => {
        const now = new Date();
        const newMap = new Map();
        
        for (const [model, retryAfter] of prev.entries()) {
          if (retryAfter > now) {
            newMap.set(model, retryAfter);
          }
        }
        
        return newMap;
      });
    }, 60000); // Check every minute
    
    return () => clearInterval(interval);
  }, []);

  // Autonomous handlers
  const autonomousAssistantValidated = connectivityStatus?.skills?.agent_conversation_memory?.enabled !== false
    && autonomousConfig.allow_mathematical_proofs !== false;
  const autonomousValidationOptions = { assistantEnabled: autonomousAssistantValidated };
  const autonomousSettingsIssues = useMemo(() => (
    autonomousSettingsIssuesShown
      ? getAutonomousConfigIssues(autonomousConfig, { assistantEnabled: autonomousAssistantValidated })
      : null
  ), [autonomousSettingsIssuesShown, autonomousConfig, autonomousAssistantValidated]);

  useEffect(() => {
    if (autonomousSettingsIssues && autonomousSettingsIssues.errors.length === 0) {
      setAutonomousSettingsIssuesShown(false);
    }
  }, [autonomousSettingsIssues]);

  const handleAutonomousStart = async (researchPrompt) => {
    const startGeneration = autonomousLifecycleGenerationRef.current;
    const assistantMemoryEnabled = connectivityStatus?.skills?.agent_conversation_memory?.enabled !== false;
    try {
      validateAutonomousConfig(autonomousConfig, autonomousValidationOptions);
      setAutonomousSettingsIssuesShown(false);
      const lmStudioEnabled = capabilities.lmStudioEnabled;

      // Convert frontend camelCase to backend snake_case for submitter_configs (includes OpenRouter fields)
      const submitterConfigs = autonomousConfig.submitter_configs?.map(cfg => ({
        submitter_id: cfg.submitterId,
        provider: normalizeRuntimeProvider(cfg.provider, lmStudioEnabled),
        model_id: cfg.modelId,
        openrouter_provider: cfg.openrouterProvider || null,
        openrouter_reasoning_effort: cfg.openrouterReasoningEffort || 'auto',
        lm_studio_fallback_id: lmStudioEnabled ? (cfg.lmStudioFallbackId || null) : null,
        context_window: coercePositiveIntegerSetting(cfg.contextWindow, DEFAULT_CONTEXT_WINDOW),
        max_output_tokens: coercePositiveIntegerSetting(cfg.maxOutputTokens, DEFAULT_MAX_OUTPUT_TOKENS),
        supercharge_enabled: Boolean(cfg.superchargeEnabled || cfg.supercharge_enabled),
        supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(cfg.superchargeAcceptanceDepth ?? cfg.supercharge_acceptance_depth),
        temperature: normalizeRoleTemperature(cfg.temperature),
        max_call_seconds: normalizeRoleMaxCallSeconds(cfg.maxCallSeconds),
      })) || [];

      await autonomousAPI.start({
        user_research_prompt: researchPrompt,
        submitter_configs: submitterConfigs,
        creativity_emphasis_boost_enabled: developerModeEnabled && Boolean(autonomousConfig.creativity_emphasis_boost_enabled),
        // Validator config with OpenRouter support
        validator_provider: normalizeRuntimeProvider(
          autonomousConfig.validator_provider,
          lmStudioEnabled
        ),
        validator_model: autonomousConfig.validator_model,
        validator_openrouter_provider: autonomousConfig.validator_openrouter_provider,
        validator_openrouter_reasoning_effort: autonomousConfig.validator_openrouter_reasoning_effort || 'auto',
        validator_lm_studio_fallback: lmStudioEnabled
          ? autonomousConfig.validator_lm_studio_fallback
          : null,
        validator_context_window: coercePositiveIntegerSetting(autonomousConfig.validator_context_window, DEFAULT_CONTEXT_WINDOW),
        validator_max_tokens: coercePositiveIntegerSetting(autonomousConfig.validator_max_tokens, DEFAULT_MAX_OUTPUT_TOKENS),
        validator_supercharge_enabled: Boolean(autonomousConfig.validator_supercharge_enabled),
        validator_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(autonomousConfig.validator_supercharge_acceptance_depth),
        validator_temperature: normalizeRoleTemperature(autonomousConfig.validator_temperature),
        validator_max_call_seconds: normalizeRoleMaxCallSeconds(autonomousConfig.validator_max_call_seconds),
        // Writing submitter config with OpenRouter support
        writer_provider: normalizeRuntimeProvider(
          autonomousConfig.writer_provider,
          lmStudioEnabled
        ),
        writer_model: autonomousConfig.writer_model,
        writer_openrouter_provider: autonomousConfig.writer_openrouter_provider,
        writer_openrouter_reasoning_effort: autonomousConfig.writer_openrouter_reasoning_effort || 'auto',
        writer_lm_studio_fallback: lmStudioEnabled
          ? autonomousConfig.writer_lm_studio_fallback
          : null,
        writer_context_window: coercePositiveIntegerSetting(autonomousConfig.writer_context_window, DEFAULT_CONTEXT_WINDOW),
        writer_max_tokens: coercePositiveIntegerSetting(autonomousConfig.writer_max_tokens, DEFAULT_MAX_OUTPUT_TOKENS),
        writer_supercharge_enabled: Boolean(autonomousConfig.writer_supercharge_enabled),
        writer_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(autonomousConfig.writer_supercharge_acceptance_depth),
        writer_temperature: normalizeRoleTemperature(autonomousConfig.writer_temperature),
        writer_max_call_seconds: normalizeRoleMaxCallSeconds(autonomousConfig.writer_max_call_seconds),
        // Rigor & Proofs Submitter config with OpenRouter support
        high_param_provider: normalizeRuntimeProvider(
          autonomousConfig.high_param_provider,
          lmStudioEnabled
        ),
        high_param_model: autonomousConfig.high_param_model,
        high_param_openrouter_provider: autonomousConfig.high_param_openrouter_provider,
        high_param_openrouter_reasoning_effort: autonomousConfig.high_param_openrouter_reasoning_effort || 'auto',
        high_param_lm_studio_fallback: lmStudioEnabled
          ? autonomousConfig.high_param_lm_studio_fallback
          : null,
        high_param_context_window: coercePositiveIntegerSetting(autonomousConfig.high_param_context_window, DEFAULT_CONTEXT_WINDOW),
        high_param_max_tokens: coercePositiveIntegerSetting(autonomousConfig.high_param_max_tokens, DEFAULT_MAX_OUTPUT_TOKENS),
        high_param_supercharge_enabled: Boolean(autonomousConfig.high_param_supercharge_enabled),
        high_param_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(autonomousConfig.high_param_supercharge_acceptance_depth),
        high_param_temperature: normalizeRoleTemperature(autonomousConfig.high_param_temperature),
        high_param_max_call_seconds: normalizeRoleMaxCallSeconds(autonomousConfig.high_param_max_call_seconds),
        proof_competition: {
          enabled: Boolean(autonomousConfig.proof_competition?.enabled),
          secondaries: enabledCompetitionSecondaries(autonomousConfig.proof_competition).map(({ max_tokens, ...route }) => ({
            ...route,
            max_output_tokens: route.max_output_tokens ?? max_tokens,
            provider: normalizeRuntimeProvider(route.provider, lmStudioEnabled),
            lm_studio_fallback_id: lmStudioEnabled ? route.lm_studio_fallback_id || null : null,
            supercharge_enabled: Boolean(route.supercharge_enabled),
            supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(route.supercharge_acceptance_depth),
            temperature: normalizeRoleTemperature(route.temperature),
            max_call_seconds: normalizeRoleMaxCallSeconds(route.max_call_seconds),
          })),
        },
        proof_selection: proofSelectionStartRole(autonomousConfig.proof_selection, { lmStudioEnabled }),
        // Deprecated critique fields mirror Rigor & Proofs for compatibility.
        critique_submitter_provider: normalizeRuntimeProvider(
          autonomousConfig.high_param_provider,
          lmStudioEnabled
        ),
        critique_submitter_model: autonomousConfig.high_param_model,
        critique_submitter_openrouter_provider: autonomousConfig.high_param_openrouter_provider,
        critique_submitter_openrouter_reasoning_effort: autonomousConfig.high_param_openrouter_reasoning_effort || 'auto',
        critique_submitter_lm_studio_fallback: lmStudioEnabled
          ? autonomousConfig.high_param_lm_studio_fallback
          : null,
        critique_submitter_context_window: coercePositiveIntegerSetting(autonomousConfig.high_param_context_window, DEFAULT_CONTEXT_WINDOW),
        critique_submitter_max_tokens: coercePositiveIntegerSetting(autonomousConfig.high_param_max_tokens, DEFAULT_MAX_OUTPUT_TOKENS),
        critique_submitter_supercharge_enabled: Boolean(autonomousConfig.high_param_supercharge_enabled),
        critique_submitter_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(autonomousConfig.high_param_supercharge_acceptance_depth),
        critique_submitter_temperature: normalizeRoleTemperature(autonomousConfig.high_param_temperature),
        critique_submitter_max_call_seconds: normalizeRoleMaxCallSeconds(autonomousConfig.high_param_max_call_seconds),
        assistant_provider: assistantMemoryEnabled
          ? normalizeRuntimeProvider(
              autonomousConfig.assistant_provider,
              lmStudioEnabled
            )
          : normalizeRuntimeProvider(autonomousConfig.validator_provider, lmStudioEnabled),
        assistant_model: assistantMemoryEnabled ? (autonomousConfig.assistant_model || '') : '',
        assistant_openrouter_provider: assistantMemoryEnabled
          ? (autonomousConfig.assistant_openrouter_provider ?? null)
          : null,
        assistant_openrouter_reasoning_effort: assistantMemoryEnabled
          ? (autonomousConfig.assistant_openrouter_reasoning_effort || 'auto')
          : 'auto',
        assistant_lm_studio_fallback: assistantMemoryEnabled && lmStudioEnabled
          ? (autonomousConfig.assistant_lm_studio_fallback ?? null)
          : null,
        assistant_context_window: assistantMemoryEnabled
          ? coercePositiveIntegerSetting(
              autonomousConfig.assistant_context_window,
              DEFAULT_CONTEXT_WINDOW
            )
          : 0,
        assistant_max_tokens: assistantMemoryEnabled
          ? coercePositiveIntegerSetting(
              autonomousConfig.assistant_max_tokens,
              DEFAULT_MAX_OUTPUT_TOKENS
            )
          : 0,
        assistant_supercharge_enabled: assistantMemoryEnabled && Boolean(autonomousConfig.assistant_supercharge_enabled),
        assistant_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(autonomousConfig.assistant_supercharge_acceptance_depth ?? autonomousConfig.validator_supercharge_acceptance_depth),
        assistant_temperature: assistantMemoryEnabled ? normalizeRoleTemperature(autonomousConfig.assistant_temperature) : null,
        assistant_max_call_seconds: assistantMemoryEnabled ? normalizeRoleMaxCallSeconds(autonomousConfig.assistant_max_call_seconds) : null,
        allow_mathematical_proofs: !capabilities.genericMode && (autonomousConfig.allow_mathematical_proofs ?? false),
        allow_research_papers: autonomousConfig.allow_research_papers ?? true,
        tier3_enabled: autonomousConfig.tier3_enabled ?? false,
        ...buildDirectorStartFields(autonomousConfig, {
          genericMode: capabilities.genericMode,
          directorAvailable: capabilities.autonomousDirectorAvailable,
        })
      });
      if (startGeneration !== autonomousLifecycleGenerationRef.current) {
        return false;
      }
      setAutonomousRunning(true);
      setAutonomousStarting(false);
      setAutonomousStopping(false);
      setAnyWorkflowRunning(true);
      return true;
    } catch (error) {
      setAutonomousStarting(false);
      if (error.code === AUTONOMOUS_SETTINGS_INVALID) {
        setAutonomousSettingsIssuesShown(true);
        setAutonomousSettingsIssueRequest((request) => request + 1);
        setAutonomousActiveTab('auto-settings');
        return false;
      }
      alert(`Failed to start autonomous research: ${error.details || error.message}`);
      return false;
    }
  };

  const handleAutonomousStop = async () => {
    if (autonomousStopping) {
      return;
    }

    setAutonomousStopping(true);
    try {
      await autonomousAPI.stop();
      autonomousLifecycleGenerationRef.current += 1;
      setAutonomousRunning(false);
      setAnyWorkflowRunning(false);
      const requestId = ++autonomousStatusRequestRef.current;
      autonomousAPI.getStatus().then((status) => {
        applyAutonomousStatus(status, requestId);
      }).catch((error) => {
        console.warn('Autonomous research stopped, but status refresh failed:', error);
      });
    } catch (error) {
      if (error.kind === API_ERROR_KINDS.AMBIGUOUS_TRANSPORT) {
        try {
          const status = await autonomousAPI.getStatus();
          applyAutonomousStatus(status);
          if (!status.is_running) {
            autonomousLifecycleGenerationRef.current += 1;
            return;
          }
        } catch (statusError) {
          console.error('Could not reconcile indeterminate autonomous stop:', statusError);
        }
      }
      alert(`Failed to stop autonomous research: ${error.message}`);
    } finally {
      setAutonomousStopping(false);
    }
  };

  const handleAutonomousClear = async () => {
    if (!window.confirm('Clear all autonomous research data? This cannot be undone.')) {
      return false;
    }
    try {
      const result = await autonomousAPI.clear();
      
      // Success - clear frontend state
      setBrainstorms([]);
      setPapers([]);
      setAutonomousActivity([]);
      setAutonomousStats(null);
      
      // Show success message
      if (result.warnings) {
        alert(`Data cleared successfully.\n\nNote: ${result.warnings}`);
      } else {
        alert('All autonomous research data cleared successfully.');
      }
      return true;
    } catch (error) {
      // Show detailed error message
      const errorMsg = error.details || error.message || 'Unknown error';
      alert(`Failed to clear data:\n\n${errorMsg}\n\nThis may be due to Windows file locking. Try closing file explorer and any programs that may have files open, then try again.`);
      return false;
    }
  };

  const normalizeLeanOJRoleForCapabilities = (roleConfig = {}) => {
    const lmStudioEnabled = capabilities.lmStudioEnabled;
    const provider = normalizeRuntimeProvider(roleConfig.provider, lmStudioEnabled);
    const shouldResetLmState = !lmStudioEnabled && roleConfig.provider !== 'openrouter';
    return {
      ...roleConfig,
      provider,
      model_id: shouldResetLmState ? '' : (roleConfig.model_id || ''),
      openrouter_provider: shouldResetLmState ? null : (roleConfig.openrouter_provider || null),
      lm_studio_fallback_id: lmStudioEnabled ? (roleConfig.lm_studio_fallback_id || null) : null,
      supercharge_enabled: Boolean(roleConfig.supercharge_enabled),
      supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(roleConfig.supercharge_acceptance_depth),
      temperature: normalizeRoleTemperature(roleConfig.temperature),
      max_call_seconds: normalizeRoleMaxCallSeconds(roleConfig.max_call_seconds),
    };
  };

  const normalizeLeanOJRequestForCapabilities = (request) => ({
    ...request,
    creativity_emphasis_boost_enabled: developerModeEnabled && Boolean(request.creativity_emphasis_boost_enabled),
    topic_generator: normalizeLeanOJRoleForCapabilities(request.topic_generator),
    topic_validator: normalizeLeanOJRoleForCapabilities(request.topic_validator),
    brainstorm_submitters: (request.brainstorm_submitters || []).map(normalizeLeanOJRoleForCapabilities),
    brainstorm_validator: normalizeLeanOJRoleForCapabilities(request.brainstorm_validator),
    path_decider: normalizeLeanOJRoleForCapabilities(request.path_decider || request.final_solver),
    final_solver: normalizeLeanOJRoleForCapabilities(request.final_solver),
    assistant: connectivityStatus?.skills?.agent_conversation_memory?.enabled === false
      ? {
          ...normalizeLeanOJRoleForCapabilities(request.topic_validator),
          model_id: '',
          openrouter_provider: null,
          lm_studio_fallback_id: null,
        }
      : normalizeLeanOJRoleForCapabilities(request.assistant || request.topic_validator),
  });

  const handleLeanOJStart = async (request) => {
    const startGeneration = leanojLifecycleGenerationRef.current;
    try {
      await leanojAPI.start(normalizeLeanOJRequestForCapabilities(request));
      if (startGeneration !== leanojLifecycleGenerationRef.current) {
        return;
      }
      setLeanojRunning(true);
      leanojAPI.getStatus().then(setLeanojStatus).catch((error) => {
        console.warn('Proof Solver started, but status refresh failed:', error);
      });
      setLeanojProofRefreshToken((prev) => prev + 1);
      setAnyWorkflowRunning(true);
    } catch (error) {
      alert(`Failed to start Proof Solver: ${error.details || error.message}`);
    }
  };

  const handleLeanOJStop = async () => {
    try {
      await leanojAPI.stop();
      leanojLifecycleGenerationRef.current += 1;
      setLeanojRunning(false);
      setAnyWorkflowRunning(false);
      leanojAPI.getStatus().then(setLeanojStatus).catch((error) => {
        console.warn('Proof Solver stopped, but status refresh failed:', error);
      });
    } catch (error) {
      if (error.kind === API_ERROR_KINDS.AMBIGUOUS_TRANSPORT) {
        try {
          const status = await leanojAPI.getStatus();
          setLeanojStatus(status);
          setLeanojRunning(Boolean(status.is_running));
          setAnyWorkflowRunning(Boolean(status.is_running));
          if (!status.is_running) {
            leanojLifecycleGenerationRef.current += 1;
            return;
          }
        } catch (statusError) {
          console.error('Could not reconcile indeterminate Proof Solver stop:', statusError);
        }
      }
      alert(`Failed to stop Proof Solver: ${error.message}`);
    }
  };

  const handleLeanOJClear = async () => {
    if (!window.confirm('Clear all saved Proof Solver progress?')) {
      return;
    }
    try {
      const result = await leanojAPI.clear();
      const nextSettings = persistLeanOJSettings({
        ...leanojSettings,
        prompt: '',
        leanTemplate: '',
      });
      setLeanojRunning(false);
      setAnyWorkflowRunning(false);
      setLeanojActivity([]);
      setLeanojStatus(result.status || null);
      setLeanojSettings(nextSettings);
      setLeanojProofRefreshToken((prev) => prev + 1);
    } catch (error) {
      alert(`Failed to clear Proof Solver progress: ${error.message}`);
    }
  };

  const handleLeanOJSkipBrainstorm = async () => {
    try {
      const result = await leanojAPI.skipBrainstorm();
      if (result.status) {
        setLeanojStatus(result.status);
      }
    } catch (error) {
      alert(`Failed to skip Proof Solver brainstorming: ${error.message}`);
    }
  };

  const handleLeanOJForceBrainstorm = async () => {
    try {
      const result = await leanojAPI.forceBrainstorm();
      if (result.status) {
        setLeanojStatus(result.status);
      }
    } catch (error) {
      alert(`Failed to force Proof Solver recursive brainstorming: ${error.message}`);
    }
  };

  const refreshBrainstorms = async () => {
    try {
      const data = await autonomousAPI.getBrainstorms();
      setBrainstorms(data.brainstorms || []);
    } catch (error) {
      console.error('Failed to refresh brainstorms:', error);
    }
  };

  const refreshPapers = async () => {
    try {
      const [data, stats] = await Promise.all([
        autonomousAPI.getPapers(),
        autonomousAPI.getStats(),
      ]);
      setPapers(data.papers || []);
      setAutonomousStats(stats);
    } catch (error) {
      console.error('Failed to refresh papers:', error);
    }
  };

  // Determine Final Answer tab label based on Tier 3 status
  const getFinalAnswerLabel = () => {
    if (autonomousStatus?.is_tier3_active) {
      return 'Autonomous Stage 3: FINAL ANSWER IN PROGRESS';
    }
    if (autonomousStatus?.tier3_status === 'complete') {
      return 'Stage 3: FINAL ANSWER COMPLETE ✓';
    }
    return 'Stage 3: Final Answer';
  };
  
  // Critique notification handlers
  const handleDismissNotification = (notificationId) => {
    const notification = critiqueNotifications.find(item => item.id === notificationId);
    markHighScoreCritiqueSeen(notification?.seenKey);
    setCritiqueNotifications(prev => prev.filter(n => n.id !== notificationId));
  };
  
  const handleClickNotification = (paperId, paperTitle, seenKey, paperType = 'autonomous_paper') => {
    const normalizedPaperType = paperType || 'autonomous_paper';
    markHighScoreCritiqueSeen(seenKey);
    setSelectedCritiquePaper({
      paper_id: paperId,
      paper_title: paperTitle,
      paper_type: normalizedPaperType,
    });
    if (normalizedPaperType === 'compiler_paper') {
      handleManualTabSelect('compiler-live-paper');
    }
    setShowCritiqueModal(true);
  };
  
  const handleCloseCritiqueModal = () => {
    setShowCritiqueModal(false);
    setSelectedCritiquePaper(null);
  };

  const markDirectorSolvedDismissed = (key) => {
    if (!dismissedDirectorSolvedRef.current) {
      dismissedDirectorSolvedRef.current = readDismissedDirectorSolved();
    }
    dismissedDirectorSolvedRef.current.add(key);
    persistDismissedDirectorSolved(dismissedDirectorSolvedRef.current);
    setDirectorSolvedNotifications(prev => prev.filter(item => item.key !== key));
  };

  const handleOpenDirectorSolvedNotification = (notification) => {
    markDirectorSolvedDismissed(notification.key);
    setShowDirectorSolution(true);
  };

  const handleDismissProofNotification = (notificationId) => {
    setProofNotifications(prev => prev.filter(n => n.id !== notificationId));
  };

  const handleClickProofNotification = (notificationOrProofId) => {
    const notification = typeof notificationOrProofId === 'object' && notificationOrProofId !== null
      ? notificationOrProofId
      : { proof_id: notificationOrProofId };
    const proofId = notification.proof_id;
    const proofScope = notification.proof_scope || notification.scope || 'autonomous';
    if (proofScope === 'manual') {
      proofSelectionRequestRef.current += 1;
      setSelectedProofId(proofId);
      setSelectedProofScope(proofScope);
      setSelectedProofSessionId('');
      handleManualTabSelect('compiler-proofs');
      return;
    }
    selectAutonomousProof(proofId, notification.session_id, { openTab: true });
  };

  // Whether an earlier session is one the Director's episode views show.
  const isDirectorEpisodeSession = async (sessionId) => {
    if (!capabilities.autonomousDirectorAvailable) return false;
    try {
      const listing = await autonomousAPI.getDirectorEpisodes();
      return (listing?.episodes || []).some((entry) => entry.session_id === sessionId);
    } catch {
      return false;
    }
  };

  // Select an Autonomous proof in the view of the session it belongs to: the current
  // view for the active session, the matching Director episode for an earlier
  // episode, and the Proof Library for any other earlier session.
  const selectAutonomousProof = (proofId, sessionId, { openTab = false } = {}) => {
    const request = ++proofSelectionRequestRef.current;
    earlierSessionOfSelection(sessionId, autonomousAPI).then(async (earlierSessionId) => {
      const inEpisodeView = !earlierSessionId || await isDirectorEpisodeSession(earlierSessionId);
      if (request !== proofSelectionRequestRef.current) return;
      if (!inEpisodeView) {
        setSelectedProofId(null);
        setSelectedProofSessionId('');
        if (openTab) {
          setSelectedHistoryProof({ corpus: 'moto', proofId, sessionId: earlierSessionId, runId: '' });
          handleAutonomousTabSelect('auto-completed-works');
          setCompletedWorksSubTab('proof-library');
        }
        return;
      }
      setSelectedProofId(proofId);
      setSelectedProofScope('autonomous');
      setSelectedProofSessionId(earlierSessionId);
      if (openTab) handleAutonomousTabSelect('auto-proofs');
    });
  };

  const handleOpenAssistantProof = (support = {}) => {
    const corpus = String(support.corpus || '').toLowerCase();
    const proofId = support.proof_id || support.search_id || null;
    const nextSelection = {
      corpus,
      proofId,
      sessionId: support.session_id || '',
      runId: support.run_id || '',
    };
    setSelectedHistoryProof(nextSelection);
    if (proofId && corpus === 'manual') {
      proofSelectionRequestRef.current += 1;
      setSelectedProofId(proofId);
      setSelectedProofScope('manual');
      setSelectedProofSessionId('');
    } else if (proofId) {
      selectAutonomousProof(proofId, nextSelection.sessionId);
    }
    if (corpus === 'manual') {
      handleManualTabSelect('compiler-proof-history');
      return;
    }
    if (corpus === 'leanoj') {
      handleLeanOJTabSelect('leanoj-completed-proof-works');
      return;
    }
    if (corpus === 'moto') {
      handleAutonomousTabSelect('auto-completed-works');
      setCompletedWorksSubTab('proof-library');
    }
  };

  const handleModeChange = (nextMode) => {
    setAppMode(nextMode);
  };

  const handleAutonomousTabSelect = (tabId) => {
    setAutonomousActiveTab(tabId);
    if (appMode !== 'autonomous') {
      setAppMode('autonomous');
    }
  };

  const handleManualTabSelect = (tabId) => {
    setManualActiveTab(tabId);
    if (appMode !== 'manual') {
      setAppMode('manual');
    }
  };

  const handleLeanOJTabSelect = (tabId) => {
    setLeanojActiveTab(tabId);
    if (appMode !== 'leanoj') {
      setAppMode('leanoj');
    }
  };

  // Credit exhaustion notification handler
  const handleDismissCreditNotification = (notificationId) => {
    setCreditExhaustionNotifications(prev => prev.filter(n => n.id !== notificationId));
  };

  const handleDismissCodexOAuthNotification = (notificationId) => {
    setCodexOAuthNotifications(prev => {
      const notification = prev.find(n => n.id === notificationId);
      if (notification?.notification_key) {
        void persistDismissedProviderNotificationId(notification.notification_key);
      }
      return prev.filter(n => n.id !== notificationId);
    });
  };

  const handleDismissModelErrorNotification = (notificationKey) => {
    void persistDismissedProviderNotificationId(notificationKey);
    setModelErrorNotifications(prev => prev.filter(item => item.notification_key !== notificationKey));
  };

  const handleOpenCloudAccessFromCodexNotification = (notification) => {
    if (isCustomEndpointProvider(notification?.provider)) {
      setShowOpenAICompatibleModal(true);
      return;
    }
    if (isLocalServerProvider(notification?.provider)) {
      setShowVllmModal(true);
      return;
    }
    setOpenRouterKeyReason('codex_oauth_error');
    setShowOpenRouterKeyModal(true);
  };

  // Critique modal API functions
  const handleGenerateCritique = async (customPrompt, validatorConfig) => {
    if (!selectedCritiquePaper) return;

    if (selectedCritiquePaper.paper_type === 'compiler_paper') {
      return compilerAPI.generateCritique(customPrompt, validatorConfig);
    }
    
    const response = await autonomousAPI.generatePaperCritique(
      selectedCritiquePaper.paper_id,
      customPrompt,
      validatorConfig
    );
    return response;
  };
  
  const handleGetCritiques = async () => {
    if (!selectedCritiquePaper) return { critiques: [] };

    if (selectedCritiquePaper.paper_type === 'compiler_paper') {
      const response = await compilerAPI.getCritiques();
      return response.data || response;
    }
    
    const response = await autonomousAPI.getPaperCritiques(selectedCritiquePaper.paper_id);
    return response;
  };

  const handleDisclaimerAcknowledge = async () => {
    setShowDisclaimer(false);
    setStartupSetupMessage('');

    const {
      capabilities: nextCapabilities,
      lmAvailable,
      hasOpenRouterKey: keyPresent,
      hasCloudAccess: cloudAccessPresent,
      keyStatusReachable,
      hasUsableLmStudioChatModel,
      hasLmStudioEmbeddingModel,
      vllmStatus,
    } = await syncProviderAvailability();
    if (keyPresent) {
      return;
    }

    if (!keyStatusReachable) {
      // Backend is still booting (e.g. Lean 4 warm start on a cold Mathlib
      // cache can push this past 20s even though uvicorn itself should be up
      // within seconds). Avoid opening the startup provider setup modal with
      // stale "no key" info — the periodic poller re-checks every 5s and
      // will surface the real state without forcing the user to re-enter a
      // key that is already persisted.
      return;
    }

    const startupChoice = localStorage.getItem(STARTUP_PROVIDER_CHOICE_STORAGE_KEY);
    if (!nextCapabilities.lmStudioEnabled) {
      if (startupChoice === LM_STUDIO_STARTUP_CHOICE) {
        setStartupSetupMessage(
          'This deployment runs in hosted web mode, so LM Studio is intentionally disabled here. Configure OpenRouter to continue.'
        );
      }
      setShowStartupSetupModal(true);
      return;
    }

    if (startupChoice === VLLM_STARTUP_CHOICE) {
      if (isVllmStartupReady(vllmStatus)) {
        return;
      }
      setStartupSetupMessage(`vLLM was previously selected, but it is not fully ready. ${describeVllmStartupGap(vllmStatus)}`);
      setShowStartupSetupModal(true);
      return;
    }

    if (
      startupChoice === LM_STUDIO_STARTUP_CHOICE
      && lmAvailable
      && hasUsableLmStudioChatModel
      && hasLmStudioEmbeddingModel
    ) {
      return;
    }

    if (
      startupChoice === LM_STUDIO_STARTUP_CHOICE
      && (!lmAvailable || !hasUsableLmStudioChatModel || !hasLmStudioEmbeddingModel)
    ) {
      setStartupSetupMessage(
        'LM Studio was previously selected, but it is not fully ready. Start LM Studio, load nomic-ai/nomic-embed-text-v1.5 and at least one usable local chat model, then try again.'
      );
      setShowStartupSetupModal(true);
      return;
    }

    if (cloudAccessPresent) {
      setStartupSetupMessage(
        'Cloud provider access is saved, but direct role providers are supplementary chat/model providers. Configure OpenRouter or confirm LM Studio for RAG embeddings before starting.'
      );
      setShowStartupSetupModal(true);
      return;
    }

    setShowStartupSetupModal(true);
  };

  const handleStartupOpenRouterChoice = () => {
    setStartupSetupMessage('');
    setShowStartupSetupModal(false);
    setOpenRouterKeyReason('startup_setup');
    setShowOpenRouterKeyModal(true);
  };

  const handleCloseOpenRouterKeyModal = () => {
    const keyWasJustSaved = openRouterKeyJustSavedRef.current;
    const cloudAccessWasJustConfigured = cloudAccessJustConfiguredRef.current;
    const startupChoice = localStorage.getItem(STARTUP_PROVIDER_CHOICE_STORAGE_KEY);
    const hasEmbeddingReadyStartupProvider = Boolean(hasOpenRouterKey) || isLmStudioStartupReady({
      capabilities,
      lmStudioAvailable,
      lmStudioStatus,
      startupChoice,
    }) || (
      startupChoice === VLLM_STARTUP_CHOICE && isVllmStartupReady(connectivityStatus?.inference?.vllm)
    );
    const shouldReturnToStartup = STARTUP_CLOUD_ACCESS_REASONS.has(openRouterKeyReason)
      && !keyWasJustSaved
      && !cloudAccessWasJustConfigured
      && !hasEmbeddingReadyStartupProvider;
    openRouterKeyJustSavedRef.current = false;
    cloudAccessJustConfiguredRef.current = false;
    setShowOpenRouterKeyModal(false);

    if (shouldReturnToStartup) {
      setShowStartupSetupModal(true);
    }
  };

  const handleStartupLmStudioChoice = async () => {
    if (!capabilities.lmStudioEnabled) {
      setStartupSetupMessage(
        'LM Studio is intentionally disabled in this deployment. Configure OpenRouter to continue.'
      );
      return;
    }

    setCheckingLmStudioStartupChoice(true);
    setStartupSetupMessage('');

    try {
      const {
        lmAvailable,
        hasUsableLmStudioChatModel,
        hasLmStudioEmbeddingModel,
        defaultLmStudioModelId,
      } = await syncProviderAvailability();

      if (!lmAvailable) {
        setStartupSetupMessage(
          'LM Studio is not detected with a loaded model yet. Install LM Studio, start the local server, load nomic-ai/nomic-embed-text-v1.5, and then try again.'
        );
        return;
      }

      if (!hasLmStudioEmbeddingModel) {
        setStartupSetupMessage(
          'LM Studio is running, but the embedding model is not loaded. Load nomic-ai/nomic-embed-text-v1.5 in LM Studio, then try again.'
        );
        return;
      }

      if (!hasUsableLmStudioChatModel || !defaultLmStudioModelId) {
        setStartupSetupMessage(
          'LM Studio is running, but no usable chat model is currently loaded. Load at least one local chat model in addition to nomic-ai/nomic-embed-text-v1.5, then try again.'
        );
        return;
      }

      const { config: nextAutonomousConfig } = applyLmStudioStartupDefaults(defaultLmStudioModelId);
      setAutonomousConfig(nextAutonomousConfig);
      localStorage.setItem(STARTUP_PROVIDER_CHOICE_STORAGE_KEY, LM_STUDIO_STARTUP_CHOICE);
      setShowStartupSetupModal(false);
    } finally {
      setCheckingLmStudioStartupChoice(false);
    }
  };

  // Confirms vLLM as the startup provider. Returns true once vLLM serves a chat
  // model and an embedding model and the first-launch role defaults are applied.
  const confirmVllmStartup = async () => {
    let vllmStatus = { configured: false, available: false };
    try {
      vllmStatus = await vllmAPI.getAvailability({ refresh: true });
    } catch (error) {
      setStartupSetupMessage(error.message || 'The vLLM servers could not be checked.');
      return false;
    }
    if (!isVllmStartupReady(vllmStatus)) {
      setStartupSetupMessage(describeVllmStartupGap(vllmStatus));
      return false;
    }
    let startupModel = { id: vllmStatus.models?.[0] || '' };
    try {
      const result = await cloudAccessAPI.getProviderModels(VLLM_PROVIDER);
      startupModel = (result.models || [])[0] || startupModel;
    } catch (error) {
      console.debug('Failed to load vLLM models for startup defaults:', error);
    }
    const { config: nextAutonomousConfig } = applyVllmStartupDefaults(startupModel);
    setAutonomousConfig(nextAutonomousConfig);
    localStorage.setItem(STARTUP_PROVIDER_CHOICE_STORAGE_KEY, VLLM_STARTUP_CHOICE);
    setStartupSetupMessage('');
    setShowStartupSetupModal(false);
    return true;
  };

  const handleStartupVllmChoice = async () => {
    if (!capabilities.vllmAvailable || capabilities.genericMode) {
      setStartupSetupMessage('vLLM is not available in this deployment. Configure OpenRouter to continue.');
      return;
    }
    setCheckingVllmStartupChoice(true);
    setStartupSetupMessage('');
    try {
      let configured = false;
      try {
        configured = Boolean((await vllmAPI.getStatus()).status?.configured);
      } catch (error) {
        console.debug('Failed to read vLLM status:', error);
      }
      if (!configured) {
        // Nothing saved yet: collect the server address first, then confirm.
        vllmStartupPendingRef.current = true;
        setShowStartupSetupModal(false);
        setShowVllmModal(true);
        return;
      }
      await confirmVllmStartup();
    } finally {
      setCheckingVllmStartupChoice(false);
    }
  };

  const handleVllmChanged = async () => {
    setCredentialStatusRefreshToken((token) => token + 1);
    refreshConnectivityStatus();
    if (vllmStartupPendingRef.current && await confirmVllmStartup()) {
      vllmStartupPendingRef.current = false;
      setShowVllmModal(false);
    }
  };

  const handleCloseVllmModal = () => {
    setShowVllmModal(false);
    if (vllmStartupPendingRef.current) {
      // Startup setup was left unfinished: return to the startup chooser.
      vllmStartupPendingRef.current = false;
      setShowStartupSetupModal(true);
    }
  };

  const handleRefreshVllmStatus = async () => {
    try {
      await vllmAPI.getAvailability({ refresh: true });
    } catch (error) {
      console.debug('Failed to refresh vLLM availability:', error);
    }
    setCredentialStatusRefreshToken((token) => token + 1);
    await refreshConnectivityStatus();
  };

  const handleOpenAICompatibleChanged = async () => {
    setCredentialStatusRefreshToken((token) => token + 1);
    await refreshConnectivityStatus();
  };

  const handleCloudAccessChanged = async (configured, provider = 'cloud', options = {}) => {
    setCredentialStatusRefreshToken((token) => token + 1);
    refreshConnectivityStatus();

    if (isCloudAccessProvider(provider) && options.modelsReady === false) {
      setHasCloudAccess(Boolean(hasOpenRouterKey));
      return;
    }

    const hasAccess = Boolean(configured) || Boolean(hasOpenRouterKey);
    setHasCloudAccess(hasAccess);

    if (!configured) {
      return;
    }

    cloudAccessJustConfiguredRef.current = true;

    if (isCloudAccessProvider(provider) && STARTUP_CLOUD_ACCESS_REASONS.has(openRouterKeyReason)) {
      setHasCloudAccess(Boolean(hasOpenRouterKey));
      cloudAccessJustConfiguredRef.current = false;
      setShowStartupSetupModal(true);
      setStartupSetupMessage(
        'Cloud provider access was saved. To start MOTO, also configure OpenRouter or confirm LM Studio so RAG embeddings are available.'
      );
    }
  };

  const handleOpenRouterKeySet = async () => {
    if (STARTUP_CLOUD_ACCESS_REASONS.has(openRouterKeyReason)) {
      // Credential setup must not replace the user's existing role selections.
      setShowStartupSetupModal(false);
      setStartupSetupMessage('');
    }

    openRouterKeyJustSavedRef.current = true;
    cloudAccessJustConfiguredRef.current = true;
    setHasOpenRouterKey(true);
    setHasCloudAccess(true);
    console.log('OpenRouter API key set successfully');
    setCredentialStatusRefreshToken((token) => token + 1);
    refreshConnectivityStatus();
  };

  const handleOpenRouterKeyCleared = async () => {
    setHasOpenRouterKey(false);
    setCredentialStatusRefreshToken((token) => token + 1);
    refreshConnectivityStatus();

    try {
      const cloudStatus = await cloudAccessAPI.getStatus();
      setHasCloudAccess(hasConfiguredCloudAccessProvider(cloudStatus));
    } catch {
      setHasCloudAccess(false);
    }
  };

  const handleConnectivityToggle = async (toggles) => {
    try {
      const nextStatus = await connectivityAPI.updateToggles(toggles);
      setConnectivityStatus(nextStatus);
      if (toggles.agent_conversation_memory_enabled === false) {
        setConfig((prev) => ({
          ...prev,
          assistantProvider: prev.validatorProvider || 'lm_studio',
          assistantModel: '',
          assistantOpenrouterProvider: null,
          assistantOpenrouterReasoningEffort: prev.validatorOpenrouterReasoningEffort || 'auto',
          assistantLmStudioFallback: null,
        }));
        setAutonomousConfig((prev) => ({
          ...prev,
          assistant_provider: prev.validator_provider || 'lm_studio',
          assistant_model: '',
          assistant_openrouter_provider: null,
          assistant_openrouter_reasoning_effort: prev.validator_openrouter_reasoning_effort || 'auto',
          assistant_lm_studio_fallback: null,
        }));
      }
      return nextStatus;
    } catch (error) {
      console.error('Failed to update connectivity toggles:', error);
      return null;
    }
  };

  // Auto Top-p Translate is a background service rather than a run-level toggle,
  // so it may change while workflows run.
  const handleToggleAutoTranslate = async (enabled) => {
    try {
      await translationAPI.control(enabled ? 'enable' : 'disable');
    } catch (error) {
      console.error('Failed to change Auto Top-p Translate:', error);
    }
    refreshConnectivityStatus();
    autoTranslateRefreshRef.current?.();
  };

  const mainTabs = [
    { id: 'auto-interface', label: 'Start Here: Autonomous Deep Research Controller', group: 'autonomous-main' },
    { id: 'auto-brainstorms', label: 'Autonomous Stage 1: Brainstorms', group: 'autonomous-main' },
    { id: 'auto-papers', label: 'Autonomous Stage 2: Papers', group: 'autonomous-main' },
    { id: 'auto-proofs', label: 'Mathematical Proofs', group: 'autonomous-main' },
    ...(autonomousConfig.tier3_enabled ? [
      { id: 'auto-final-answer', label: getFinalAnswerLabel(), subtext: '(In Development / Highly Hallucinatory)', group: 'autonomous-main' },
    ] : []),
  ];

  const autonomousSettingsTabs = [
    { id: 'auto-completed-works', label: 'Completed Works Library', group: 'autonomous-settings' },
    { id: 'auto-logs', label: 'API Call Logs', group: 'autonomous-settings' },
    { id: 'auto-settings', label: 'Select Your Models: Settings', group: 'autonomous-settings' },
  ];

  const manualTabs = [
    { id: 'aggregator-interface', label: 'Aggregator', subtext: 'Part 1', subtextClass: 'green', group: 'aggregator' },
    { id: 'aggregator-results', label: 'Live Results', subtext: 'Part 1 Live Results', subtextClass: 'green', group: 'aggregator' },
    { id: 'aggregator-logs', label: 'Aggregator Logs', group: 'aggregator' },
    { id: 'aggregator-settings', label: 'Aggregator Settings', group: 'aggregator' },
    { id: 'compiler-interface', label: 'Compiler', subtext: 'Part 2', subtextClass: 'green', group: 'compiler' },
    { id: 'compiler-live-paper', label: 'Live Paper', subtext: 'Part 2 Live Results', subtextClass: 'green', group: 'compiler' },
    { id: 'compiler-proofs', label: 'Mathematical Proofs', subtext: 'Manual Proofs', subtextClass: 'green', group: 'compiler' },
    { id: 'compiler-proof-history', label: 'Completed Proof Works', subtext: 'Manual History', group: 'compiler' },
    { id: 'compiler-logs', label: 'Compiler Logs', group: 'compiler' },
    { id: 'compiler-settings', label: 'Compiler Settings', group: 'compiler' },
  ];

  const leanojMainTabs = [
    { id: 'leanoj-interface', label: 'Proof Solver', group: 'leanoj-main' },
    { id: 'leanoj-brainstorms', label: 'Brainstorms', group: 'leanoj-main' },
    { id: 'leanoj-master-proof', label: 'Master Proof Draft', group: 'leanoj-main' },
    { id: 'leanoj-proofs', label: 'Mathematical Proofs', group: 'leanoj-main' },
  ];

  const leanojSettingsTabs = [
    { id: 'leanoj-completed-proof-works', label: 'Your Completed Proof Works Library', group: 'leanoj-settings' },
    { id: 'leanoj-logs', label: 'API Call Logs', group: 'leanoj-settings' },
    { id: 'leanoj-settings', label: 'Proof Solver Model Profiles & Settings', group: 'leanoj-settings' },
  ];

  useEffect(() => {
    if (!autonomousConfig.tier3_enabled && autonomousActiveTab === 'auto-final-answer') {
      setAutonomousActiveTab('auto-interface');
    }
  }, [autonomousConfig.tier3_enabled, autonomousActiveTab]);

  // Check if any workflow is running
  useEffect(() => {
    const checkWorkflowStatus = async () => {
      const results = await Promise.allSettled([
        api.get('/api/aggregator/status'),
        api.get('/api/compiler/status'),
        autonomousAPI.getStatus(),
        leanojAPI.getStatus(),
      ]);
      const fulfilled = results.filter((result) => result.status === 'fulfilled');
      const hasRunning = fulfilled.some((result) => Boolean(result.value?.is_running));
      if (hasRunning) {
        setAnyWorkflowRunning(true);
      } else if (fulfilled.length === results.length) {
        setAnyWorkflowRunning(false);
      }
      for (const result of results) {
        if (result.status === 'rejected') {
          console.warn('Partial workflow status reconciliation failure:', result.reason);
        }
      }
    };
    
    checkWorkflowStatus();
    const interval = setInterval(checkWorkflowStatus, 5000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className={`app ${workflowPanelCollapsed ? 'workflow-panel-collapsed' : 'workflow-panel-expanded'}`}>
      {/* Product Brand Header */}
      <div className={`app-banner ${shimmerAccentsEnabled ? '' : 'no-shimmer'}`}>
        <div className="banner-content">
          <div className="banner-brand">
            <a
              className="banner-logo-link"
              href="https://intrafere.com"
              target="_blank"
              rel="noreferrer"
              aria-label="Visit Intrafere"
            >
              <img
                className="banner-logo"
                src={intrafereLogoMark}
                alt=""
                aria-hidden="true"
              />
            </a>
            <div className="banner-identity">
              <h1 className="banner-title">
                <span className="banner-moto" aria-label="MOTO">MOTO</span>
                <span className="banner-subtitle">Autonomous ASI</span>
              </h1>
              <p className="banner-company">By Intrafere</p>
            </div>
          </div>
          <div className="banner-positioning">
            <p
              className={`banner-mode-subtitle ${appMode === 'manual' || appMode === 'leanoj' ? '' : 'banner-mode-subtitle--hidden'}`}
              aria-hidden={appMode !== 'manual' && appMode !== 'leanoj'}
            >
              {appMode === 'manual' ? 'Manual S.T.E.M. Writer' : 'Proof Solver Mode'}
            </p>
          </div>
        </div>
      </div>

      {/* Update Notice Banner — dismissible per session, reappears on restart */}
      {updateNotice && !updateNoticeDismissed && (
        <UpdateNotificationBanner
          notice={updateNotice}
          onDismiss={() => setUpdateNoticeDismissed(true)}
        />
      )}
      
      <div className={`app-header ${workflowPanelCollapsed ? 'panel-collapsed' : ''}`}>
        <div className="app-header-actions">
          <button
            className="moto-version-button"
            onClick={openWhatsNew}
            aria-label={`What's New with MOTO v${currentVersion}`}
            aria-haspopup="dialog"
          >
            MOTO v{currentVersion}
          </button>
          {capabilities.saveRestartAvailable && <SaveRestartControl />}
        </div>
        <ConnectivityPanel
          appMode={appMode}
          developerModeEnabled={developerModeEnabled}
          connectivityStatus={connectivityStatus}
          capabilities={capabilities}
          anyWorkflowRunning={anyWorkflowRunning}
          onModeChange={handleModeChange}
          onOpenOpenRouterOAuth={() => {
            setOpenRouterKeyReason('setup');
            setShowOpenRouterKeyModal(true);
          }}
          onOpenLmStudio={() => setShowLmStudioModal(true)}
          onOpenVllm={() => setShowVllmModal(true)}
          onOpenSyntheticLib4={syntheticLibSurface.open}
          onOpenAgentMemory={() => setShowAgentMemoryModal(true)}
          onOpenWolfram={() => setShowWolframModal(true)}
          onOpenAutoTranslate={() => setShowAutoTranslateModal(true)}
          onToggleSyntheticLib4={(enabled) => handleConnectivityToggle({ syntheticlib4_enabled: enabled })}
          onToggleAgentMemory={(enabled) => handleConnectivityToggle({ agent_conversation_memory_enabled: enabled })}
          onToggleWolfram={(enabled) => handleConnectivityToggle({ wolfram_alpha_enabled: enabled })}
          onToggleAutoTranslate={handleToggleAutoTranslate}
        />
      </div>
      
      <div className={`tabs ${appMode === 'manual' ? 'tabs-manual' : ''} ${appMode === 'leanoj' ? 'tabs-leanoj' : ''} ${shimmerAccentsEnabled ? 'tabs-shimmer-enabled' : ''}`}>
        {appMode === 'autonomous' ? (
          <>
            {mainTabs.map((tab, index) => {
              const prevTab = mainTabs[index - 1];
              const showSeparator = prevTab && prevTab.group !== tab.group;
              
              // Special styling for Final Answer tab
              const isFinalAnswerTab = tab.id === 'auto-final-answer';
              const tier3Classes = isFinalAnswerTab 
                ? (autonomousStatus?.tier3_status === 'complete' 
                    ? 'tab-tier3-complete' 
                    : (autonomousStatus?.is_tier3_active ? 'tab-tier3-active' : ''))
                : '';
              
              return (
                <React.Fragment key={tab.id}>
                  {showSeparator && <div className="tab-separator" />}
                  <button
                    className={`tab ${activeTab === tab.id ? 'active' : ''} tab-${tab.group} ${tier3Classes} ${tab.subtext ? 'tab-with-subtext' : ''}`}
                    onClick={() => handleAutonomousTabSelect(tab.id)}
                  >
                    <div className="tab-content-wrapper">
                      <span className="tab-main-label">{tab.label}</span>
                      {tab.subtext && <span className={`tab-subtext ${tab.subtextClass || ''}`}>{tab.subtext}</span>}
                    </div>
                  </button>
                </React.Fragment>
              );
            })}
            
            {/* Large spacer for settings group */}
            <div className="tab-group-spacer-large"></div>
            
            {autonomousSettingsTabs.map(tab => {
              return (
                <React.Fragment key={tab.id}>
                  <button
                    className={`tab ${activeTab === tab.id ? 'active' : ''} tab-${tab.group}`}
                    onClick={() => handleAutonomousTabSelect(tab.id)}
                  >
                    {tab.label}
                  </button>
                </React.Fragment>
              );
            })}
          </>
        ) : appMode === 'leanoj' ? (
          <>
            {leanojMainTabs.map((tab) => (
              <React.Fragment key={tab.id}>
                <button
                  className={`tab ${activeTab === tab.id ? 'active' : ''} tab-${tab.group}`}
                  onClick={() => handleLeanOJTabSelect(tab.id)}
                >
                  {tab.label}
                </button>
              </React.Fragment>
            ))}

            <div className="tab-group-spacer-large"></div>

            {leanojSettingsTabs.map((tab) => (
              <React.Fragment key={tab.id}>
                <button
                  className={`tab ${activeTab === tab.id ? 'active' : ''} tab-${tab.group}`}
                  onClick={() => handleLeanOJTabSelect(tab.id)}
                >
                  {tab.label}
                </button>
              </React.Fragment>
            ))}
          </>
        ) : (
          <>
            {manualTabs.map((tab, index) => {
              const prevTab = manualTabs[index - 1];
              const showSeparator = prevTab && prevTab.group !== tab.group;

              return (
                <React.Fragment key={tab.id}>
                  {showSeparator && <div className="tab-separator" />}
                  <button
                    className={`tab ${activeTab === tab.id ? 'active' : ''} tab-${tab.group} ${tab.subtext ? 'tab-with-subtext' : ''}`}
                    onClick={() => handleManualTabSelect(tab.id)}
                  >
                    <div className="tab-content-wrapper">
                      <span className="tab-main-label">{tab.label}</span>
                      {tab.subtext && <span className={`tab-subtext ${tab.subtextClass || ''}`}>{tab.subtext}</span>}
                    </div>
                  </button>
                </React.Fragment>
              );
            })}
          </>
        )}
      </div>
      
      <div className="tab-content">
        <div className="container">
          {/* Rate Limit Warning Banner - Global indicator */}
          {rateLimitedModels.size > 0 && (
            <div className="rate-limit-warning-banner">
              <div className="rate-limit-header">
                <span className="rate-limit-icon">⏳</span>
                <span className="rate-limit-title">
                  OpenRouter free model usage limits in effect - {rateLimitedModels.size} model(s) paused and retrying
                </span>
              </div>
              <div className="rate-limit-details">
                {Array.from(rateLimitedModels.entries()).map(([model, retryAfter]) => {
                  const now = new Date();
                  const minutesRemaining = Math.max(0, Math.ceil((retryAfter - now) / 60000));
                  return (
                    <div key={model} className="rate-limit-model">
                      <span className="rate-limit-model-name">{model}</span>
                      <span className="rate-limit-countdown">
                        Retry in {minutesRemaining} minute{minutesRemaining !== 1 ? 's' : ''}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
          
          {/* Main Tabs Content */}
          {activeTab === 'auto-interface' && (
            <AutonomousResearchInterface
              isRunning={autonomousRunning}
              isStopping={autonomousStopping}
              anyWorkflowRunning={anyWorkflowRunning}
              status={autonomousStatus}
              activity={autonomousActivity}
              onStart={handleAutonomousStart}
              onStartingChange={setAutonomousStarting}
              onStop={handleAutonomousStop}
              onClear={handleAutonomousClear}
              config={autonomousConfig}
              onConfigChange={handleAutonomousConfigChange}
              developerModeEnabled={developerModeEnabled}
              capabilities={capabilities}
              api={autonomousAPI}
            />
          )}
          {activeTab === 'auto-brainstorms' && (
            <>
              <BrainstormList
                brainstorms={brainstorms}
                onRefresh={refreshBrainstorms}
                api={autonomousAPI}
              />
              {capabilities.autonomousDirectorAvailable && (
                <DirectorEpisodeHistory
                  kind="brainstorms"
                  api={autonomousAPI}
                  episode={autonomousStatus?.director?.episode}
                  capabilities={capabilities}
                />
              )}
            </>
          )}
          {activeTab === 'auto-papers' && (
            <PaperLibrary
              papers={papers}
              onRefresh={refreshPapers}
              archivedCount={autonomousStats?.paper_counts?.pruned || autonomousStats?.paper_counts?.archived || 0}
              capabilities={capabilities}
              api={{ 
                getAutonomousPaper: autonomousAPI.getAutonomousPaper,
                getCurrentSession: autonomousAPI.getCurrentSession,
                getPrunedPaperHistory: autonomousAPI.getPrunedPaperHistory,
                getPrunedHistoryPaper: autonomousAPI.getPrunedHistoryPaper,
                deletePaper: autonomousAPI.deletePaper,
                deleteAllPrunedPapers: autonomousAPI.deleteAllPrunedPapers
              }}
            />
          )}
          {activeTab === 'auto-papers' && capabilities.autonomousDirectorAvailable && (
            <DirectorEpisodeHistory
              kind="papers"
              api={autonomousAPI}
              episode={autonomousStatus?.director?.episode}
              capabilities={capabilities}
            />
          )}
          {activeTab === 'auto-proofs' && (
            <MathematicalProofs
              api={autonomousAPI}
              refreshToken={proofRefreshToken}
              selectedProofId={selectedProofScope === 'autonomous' && !selectedProofSessionId ? selectedProofId : null}
              latestDependencyEvent={latestProofDependencyEvent}
            />
          )}
          {activeTab === 'auto-proofs' && capabilities.autonomousDirectorAvailable && (
            <DirectorEpisodeHistory
              kind="proofs"
              api={autonomousAPI}
              episode={autonomousStatus?.director?.episode}
              capabilities={capabilities}
              latestDependencyEvent={latestProofDependencyEvent}
              selectedProofId={selectedProofScope === 'autonomous' && selectedProofSessionId ? selectedProofId : null}
              selectedProofSessionId={selectedProofSessionId}
            />
          )}
          {activeTab === 'auto-final-answer' && (
            <FinalAnswerView
              api={autonomousAPI}
              isRunning={autonomousRunning}
              status={autonomousStatus}
              capabilities={capabilities}
            />
          )}
          {activeTab === 'auto-completed-works' && (
            <div className="completed-works-library">
              <div className="completed-works-header">
                <h2 className="completed-works-title">Completed Works Library</h2>
                <p className="completed-works-subtitle">
                  Browse all research outputs across every session — brainstorms, papers, final answers, and verified proofs.
                </p>
              </div>
              <div className="completed-works-sub-tabs">
                <button
                  className={`completed-works-sub-tab ${completedWorksSubTab === 'stage1-history' ? 'active' : ''}`}
                  onClick={() => setCompletedWorksSubTab('stage1-history')}
                >
                  Stage 1 Brainstorm History
                </button>
                <button
                  className={`completed-works-sub-tab ${completedWorksSubTab === 'stage2-history' ? 'active' : ''}`}
                  onClick={() => setCompletedWorksSubTab('stage2-history')}
                >
                  Stage 2 Papers History
                </button>
                <button
                  className={`completed-works-sub-tab ${completedWorksSubTab === 'stage3-history' ? 'active' : ''}`}
                  onClick={() => setCompletedWorksSubTab('stage3-history')}
                >
                  Stage 3 Final Answers History
                </button>
                <button
                  className={`completed-works-sub-tab ${completedWorksSubTab === 'proof-library' ? 'active' : ''}`}
                  onClick={() => setCompletedWorksSubTab('proof-library')}
                >
                  Proof Library
                </button>
                <button
                  className={`completed-works-sub-tab ${completedWorksSubTab === 'benchmarks' ? 'active' : ''}`}
                  onClick={() => setCompletedWorksSubTab('benchmarks')}
                >
                  Benchmarks
                </button>
              </div>
              <div className="completed-works-content">
                {completedWorksSubTab === 'benchmarks' && <ProofCompetitionBenchmarkReport />}
                {completedWorksSubTab === 'stage1-history' && (
                  <Stage1BrainstormHistory onCurrentSessionDataChanged={refreshBrainstorms} />
                )}
                {completedWorksSubTab === 'stage2-history' && (
                  <Stage2PaperHistory
                    capabilities={capabilities}
                    onCurrentSessionDataChanged={async () => {
                      await Promise.all([refreshPapers(), refreshBrainstorms()]);
                    }}
                  />
                )}
                {completedWorksSubTab === 'stage3-history' && (
                  <FinalAnswerLibrary capabilities={capabilities} />
                )}
                {completedWorksSubTab === 'proof-library' && (
                  <ProofLibrary
                    selectedProofId={selectedHistoryProof?.corpus === 'moto' ? selectedHistoryProof.proofId : null}
                    selectedSessionId={selectedHistoryProof?.corpus === 'moto' ? selectedHistoryProof.sessionId : ''}
                    selectedRunId={selectedHistoryProof?.corpus === 'moto' ? selectedHistoryProof.runId : ''}
                    syntheticLibIntegrationVisible={syntheticLibPresentation.showIntegration}
                    syntheticLibTradeVisible={syntheticLibPresentation.showTrade}
                    syntheticLibLaunched={syntheticLibPresentation.isLaunched}
                  />
                )}
              </div>
            </div>
          )}
          {activeTab === 'auto-logs' && (
            <AutonomousResearchLogs
              stats={autonomousStats}
              events={autonomousActivity}
            />
          )}

          {activeTab === 'leanoj-interface' && (
            <LeanOJInterface
              isRunning={leanojRunning}
              anyWorkflowRunning={anyWorkflowRunning}
              status={leanojStatus}
              activity={leanojActivity}
              settings={leanojSettings}
              onSettingsChange={setLeanojSettings}
              onStart={handleLeanOJStart}
              onStop={handleLeanOJStop}
              onClear={handleLeanOJClear}
              onSkipBrainstorm={handleLeanOJSkipBrainstorm}
              onForceBrainstorm={handleLeanOJForceBrainstorm}
              developerModeEnabled={developerModeEnabled}
              assistantMemoryEnabled={connectivityStatus?.skills?.agent_conversation_memory?.enabled !== false}
            />
          )}
          {activeTab === 'leanoj-brainstorms' && (
            <LeanOJBrainstorms status={leanojStatus} />
          )}
          {activeTab === 'leanoj-proofs' && (
            <LeanOJMathematicalProofs
              api={leanojAPI}
              status={leanojStatus}
              refreshToken={leanojProofRefreshToken}
            />
          )}
          {activeTab === 'leanoj-master-proof' && (
            <LeanOJMasterProof
              api={leanojAPI}
              status={leanojStatus}
              refreshToken={leanojProofRefreshToken}
            />
          )}
          {activeTab === 'leanoj-completed-proof-works' && (
            <LeanOJProofLibrary
              api={leanojAPI}
              refreshToken={leanojProofRefreshToken}
              selectedProofId={selectedHistoryProof?.corpus === 'leanoj' ? selectedHistoryProof.proofId : null}
              selectedSessionId={selectedHistoryProof?.corpus === 'leanoj' ? selectedHistoryProof.sessionId : ''}
              selectedRunId={selectedHistoryProof?.corpus === 'leanoj' ? selectedHistoryProof.runId : ''}
            />
          )}
          {activeTab === 'leanoj-logs' && (
            <LeanOJLogs />
          )}
          {/* Full-width settings screens with model sidebars are rendered outside the padded tab container. */}
          
          {activeTab === 'aggregator-interface' && (
            <AggregatorInterface
              config={config}
              setConfig={setConfig}
              capabilities={capabilities}
              connectivityStatus={connectivityStatus}
              anyWorkflowRunning={anyWorkflowRunning}
              onWorkflowRunningChange={setAnyWorkflowRunning}
              developerModeEnabled={developerModeEnabled}
            />
          )}
          {/* Full-width settings screens with model sidebars are rendered outside the padded tab container. */}
          {activeTab === 'aggregator-logs' && (
            <AggregatorLogs providerActivity={aggregatorProviderActivity} />
          )}
          {activeTab === 'aggregator-results' && (
            <LiveResults
              onClearPrompt={() => {
                aggregatorPromptClearedRef.current = true;
                removePromptDraft(AGGREGATOR_PROMPT_STORAGE_KEY);
                try {
                  const emptyPromptConfig = { ...buildAggregatorConfigFromStorage(), userPrompt: '' };
                  localStorage.setItem('aggregatorConfig', JSON.stringify(emptyPromptConfig));
                  localStorage.setItem('aggregator_settings', JSON.stringify(emptyPromptConfig));
                } catch {
                  localStorage.removeItem('aggregatorConfig');
                  localStorage.removeItem('aggregator_settings');
                }
                setConfig((prev) => ({ ...prev, userPrompt: '' }));
              }}
            />
          )}
          
          {activeTab === 'compiler-interface' && (
            <CompilerInterface
              activeTab={activeTab}
              capabilities={capabilities}
              connectivityStatus={connectivityStatus}
              anyWorkflowRunning={anyWorkflowRunning}
              onWorkflowRunningChange={setAnyWorkflowRunning}
            />
          )}
          {/* Full-width settings screens with model sidebars are rendered outside the padded tab container. */}
          {activeTab === 'compiler-logs' && (
            <CompilerLogs providerActivity={compilerProviderActivity} />
          )}
          {activeTab === 'compiler-live-paper' && <LivePaper capabilities={capabilities} />}
          {activeTab === 'compiler-proofs' && (
            <MathematicalProofs
              api={autonomousAPI}
              refreshToken={proofRefreshToken}
              selectedProofId={selectedProofScope === 'manual' ? selectedProofId : null}
              proofScope="manual"
              title="Manual Mathematical Proofs"
              description="Active-run Lean 4 proofs generated from the manual Aggregator and manual Compiler. Clearing the manual run archives these proofs and removes them from future prompt context."
              defaultSourceType="paper"
            />
          )}
          {activeTab === 'compiler-proof-history' && (
            <ProofLibrary
              proofScope="manual"
              title="Manual Proof Run History"
              description="Archived manual proof runs. These proofs are available for review and download only; they are not injected into new manual runs."
              selectedProofId={selectedHistoryProof?.corpus === 'manual' ? selectedHistoryProof.proofId : null}
              selectedSessionId={selectedHistoryProof?.corpus === 'manual' ? selectedHistoryProof.sessionId : ''}
              selectedRunId={selectedHistoryProof?.corpus === 'manual' ? selectedHistoryProof.runId : ''}
              syntheticLibIntegrationVisible={syntheticLibPresentation.showIntegration}
              syntheticLibTradeVisible={syntheticLibPresentation.showTrade}
              syntheticLibLaunched={syntheticLibPresentation.isLaunched}
            />
          )}
        </div>
      </div>
      
      {/* Autonomous Settings - Rendered OUTSIDE tab-content to allow full-width sidebar layout */}
      {activeTab === 'auto-settings' && (
        <div className="settings-overlay-safe-area">
          <AutonomousResearchSettings
            config={autonomousConfig}
            onConfigChange={handleAutonomousConfigChange}
            models={models}
            capabilities={capabilities}
            connectivityStatus={connectivityStatus}
            credentialStatusRefreshToken={credentialStatusRefreshToken}
            isRunning={autonomousRunning || autonomousStarting || autonomousStopping}
            developerModeEnabled={developerModeEnabled}
            settingsIssues={autonomousSettingsIssues}
            settingsIssueRequest={autonomousSettingsIssueRequest}
          />
        </div>
      )}

      {activeTab === 'leanoj-settings' && (
        <div className="settings-overlay-safe-area">
          <LeanOJSettings
            settings={leanojSettings}
            onSettingsChange={setLeanojSettings}
            capabilities={capabilities}
            connectivityStatus={connectivityStatus}
            credentialStatusRefreshToken={credentialStatusRefreshToken}
            isRunning={leanojRunning}
            developerModeEnabled={developerModeEnabled}
          />
        </div>
      )}

      {activeTab === 'aggregator-settings' && (
        <div className="settings-overlay-safe-area">
          <AggregatorSettings
            isRunning={anyWorkflowRunning}
            config={config}
            setConfig={setConfig}
            capabilities={capabilities}
            connectivityStatus={connectivityStatus}
            credentialStatusRefreshToken={credentialStatusRefreshToken}
            developerModeEnabled={developerModeEnabled}
          />
        </div>
      )}

      {activeTab === 'compiler-settings' && (
        <div className="settings-overlay-safe-area">
          <CompilerSettings
            isRunning={anyWorkflowRunning}
            capabilities={capabilities}
            connectivityStatus={connectivityStatus}
            credentialStatusRefreshToken={credentialStatusRefreshToken}
            developerModeEnabled={developerModeEnabled}
          />
        </div>
      )}
      
      {/* WorkflowPanel is ETERNAL - always visible for boost controls */}
      {/* The panel shows workflow tasks when running, but boost controls are ALWAYS accessible */}
      {/* Users can configure boost (set next count, toggle categories) at any time */}
      <WorkflowPanel
        isRunning={anyWorkflowRunning}
        onOpenBoostSettings={() => setShowBoostModal(true)}
        onOpenAssistantProof={handleOpenAssistantProof}
        onOpenSolutionPath={(snapshot) => {
          solutionPathFenceRef.current = snapshot;
          setSolutionPathSnapshot(snapshot);
        }}
        onSolutionPathSnapshotChange={(snapshot) => {
          solutionPathFenceRef.current = snapshot;
          setSolutionPathSnapshot((current) => (
            current && current.run_id === snapshot?.run_id ? snapshot : current
          ));
        }}
        collapsed={workflowPanelCollapsed}
        onCollapseChange={setWorkflowPanelCollapsed}
        directorStatus={autonomousStatus?.director || null}
        onOpenDirectorSolution={() => setShowDirectorSolution(true)}
      />
      <DirectorSolutionModal
        open={showDirectorSolution}
        onClose={() => setShowDirectorSolution(false)}
      />
      {solutionPathSnapshot && (
        <SolutionPathModal
          snapshot={solutionPathSnapshot}
          onClose={() => setSolutionPathSnapshot(null)}
          onSnapshotChange={(snapshot) => {
            solutionPathFenceRef.current = snapshot;
            setSolutionPathSnapshot((current) => (
              !current || current.run_id === snapshot?.run_id ? snapshot : current
            ));
          }}
          onOpenSettings={(mode) => {
            setSolutionPathSnapshot(null);
            if (mode === 'leanoj') {
              setAppMode('leanoj');
              setLeanojActiveTab('leanoj-settings');
            } else if (mode === 'autonomous') {
              setAppMode('autonomous');
              setAutonomousActiveTab('auto-settings');
            } else {
              setAppMode('manual');
              setManualActiveTab(mode === 'compiler' ? 'compiler-settings' : 'aggregator-settings');
            }
          }}
        />
      )}
      
      {/* Disclaimer Modal - Shows on every app load */}
      <StartupDisclaimerModal
        isOpen={showDisclaimer}
        lmStudioEnabled={capabilities.lmStudioEnabled}
        onAcknowledge={handleDisclaimerAcknowledge}
      />

      {!showDisclaimer && whatsNewVersion && (
        <WhatsNewModal version={whatsNewVersion} onClose={closeWhatsNew} />
      )}

      <StartupProviderSetupModal
        isOpen={showStartupSetupModal && !startupBlocked}
        capabilities={capabilities}
        lmStudioAvailable={lmStudioAvailable}
        hasUsableLmStudioChatModel={Boolean(lmStudioStatus.has_usable_chat_model)}
        hasLmStudioEmbeddingModel={Boolean(lmStudioStatus.has_embedding_model)}
        lmStudioModelCount={lmStudioStatus.model_count || 0}
        lmStudioError={lmStudioStatus.error || ''}
        statusMessage={startupSetupMessage}
        isCheckingLmStudio={checkingLmStudioStartupChoice}
        isCheckingVllm={checkingVllmStartupChoice}
        onChooseOpenRouter={handleStartupOpenRouterChoice}
        onConfirmLmStudio={handleStartupLmStudioChoice}
        onChooseVllm={handleStartupVllmChoice}
      />
      
      {/* Boost Control Modal */}
      <BoostControlModal 
        isOpen={showBoostModal}
        onClose={() => setShowBoostModal(false)}
        capabilities={capabilities}
      />
      
      {/* OpenRouter API Key Modal */}
      <OpenRouterApiKeyModal
        isOpen={showOpenRouterKeyModal}
        onClose={handleCloseOpenRouterKeyModal}
        onKeySet={handleOpenRouterKeySet}
        onKeyCleared={handleOpenRouterKeyCleared}
        onCloudAccessChanged={handleCloudAccessChanged}
        reason={openRouterKeyReason}
        capabilities={capabilities}
        openAICompatibleConfigured={Boolean(connectivityStatus?.inference?.openai_compatible?.configured)}
        onOpenOpenAICompatible={() => {
          handleCloseOpenRouterKeyModal();
          setShowOpenAICompatibleModal(true);
        }}
      />

      <LMStudioConnectivityModal
        isOpen={showLmStudioModal}
        onClose={() => setShowLmStudioModal(false)}
        status={lmStudioStatus}
        capabilities={capabilities}
        onRefresh={syncProviderAvailability}
      />

      <VllmConnectivityModal
        isOpen={showVllmModal}
        onClose={handleCloseVllmModal}
        status={connectivityStatus?.inference?.vllm}
        capabilities={capabilities}
        onChanged={handleVllmChanged}
        onRefresh={handleRefreshVllmStatus}
      />

      <OpenAICompatibleModal
        isOpen={showOpenAICompatibleModal}
        onClose={() => setShowOpenAICompatibleModal(false)}
        capabilities={capabilities}
        onChanged={handleOpenAICompatibleChanged}
      />

      {!syntheticLibSurface.privateSurfaceOpen ? (
        <SyntheticLib4AccessModal
          isOpen={syntheticLibSurface.modalOpen}
          onClose={syntheticLibSurface.close}
        />
      ) : (
        <SyntheticLib4DeveloperWorkspace
          isOpen={syntheticLibSurface.modalOpen}
          onClose={syntheticLibSurface.close}
          productState={syntheticLibPresentation.productState}
          launched={syntheticLibPresentation.isLaunched}
        />
      )}

      <AgentConversationMemoryModal
        isOpen={showAgentMemoryModal}
        onClose={() => setShowAgentMemoryModal(false)}
        connectivityStatus={connectivityStatus}
        onConnectivityChanged={setConnectivityStatus}
        anyWorkflowRunning={anyWorkflowRunning}
      />

      <WolframAlphaAccessModal
        isOpen={showWolframModal}
        onClose={() => setShowWolframModal(false)}
        connectivityStatus={connectivityStatus}
        onConnectivityChanged={setConnectivityStatus}
        capabilities={capabilities}
        anyWorkflowRunning={anyWorkflowRunning}
      />

      <AutoTranslateRefreshBridge refreshRef={autoTranslateRefreshRef} />
      <TranslationDeveloperModesGate developerModeEnabled={developerModeEnabled} />
      <AutoTranslateModal
        isOpen={showAutoTranslateModal}
        onClose={() => setShowAutoTranslateModal(false)}
        capabilities={capabilities}
        credentialStatusRefreshToken={credentialStatusRefreshToken}
        developerModeEnabled={developerModeEnabled}
        onStatusChanged={refreshConnectivityStatus}
      />
      
      {/* OpenRouter Privacy Warning Modal */}
      <OpenRouterPrivacyWarningModal
        isOpen={showPrivacyWarning}
        onClose={() => setShowPrivacyWarning(false)}
        errorData={privacyWarningData}
        capabilities={capabilities}
      />

      {/* Bottom-right lane: proof discoveries above high-score critiques, both persisting across screens */}
      <div
        data-testid="right-notification-lane"
        style={{
          position: 'fixed',
          bottom: 20,
          right: workflowPanelCollapsed ? 20 : 340,
          maxHeight: 'calc(100vh - 40px)',
          zIndex: 999999,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'flex-end',
          gap: 11,
          pointerEvents: 'none',
          transition: 'right 0.15s ease',
        }}
      >
        <DirectorSolvedNotificationStack
          notifications={directorSolvedNotifications}
          onDismiss={markDirectorSolvedDismissed}
          onOpen={handleOpenDirectorSolvedNotification}
        />

        <ProofNotificationStack
          notifications={proofNotifications}
          onDismiss={handleDismissProofNotification}
          onClickNotification={handleClickProofNotification}
        />

        <CritiqueNotificationStack
          notifications={critiqueNotifications}
          onDismiss={handleDismissNotification}
          onClickNotification={handleClickNotification}
        />
      </div>
      
      {/* Credit Exhaustion Notification Stack - Persists until user dismisses */}
      <CreditExhaustionNotificationStack
        notifications={creditExhaustionNotifications}
        onDismiss={handleDismissCreditNotification}
        onDismissAll={() => setCreditExhaustionNotifications([])}
      />

      <div
        data-testid="left-notification-lane"
        style={{
          position: 'fixed',
          bottom: 20,
          left: 'clamp(12px, 25vw, 360px)',
          width: 'min(380px, calc(100vw - 24px))',
          maxHeight: 'calc(100vh - 40px)',
          overflowY: 'auto',
          zIndex: 999999,
          display: 'flex',
          flexDirection: 'column',
          gap: 8,
          pointerEvents: 'none',
        }}
      >
        <CodexOAuthNotificationStack
          notifications={codexOAuthNotifications}
          onDismiss={handleDismissCodexOAuthNotification}
          onOpenCloudAccess={handleOpenCloudAccessFromCodexNotification}
          embedded
        />

        <ModelErrorNotificationStack
          notifications={modelErrorNotifications}
          onDismiss={handleDismissModelErrorNotification}
          embedded
        />
      </div>

      {/* Critique Modal - Opens when notification is clicked */}
      {showCritiqueModal && selectedCritiquePaper && (
        <PaperCritiqueModal
          isOpen={showCritiqueModal}
          onClose={handleCloseCritiqueModal}
          paperType={selectedCritiquePaper.paper_type || 'autonomous_paper'}
          paperId={selectedCritiquePaper.paper_id}
          paperTitle={selectedCritiquePaper.paper_title}
          onGenerateCritique={handleGenerateCritique}
          onGetCritiques={handleGetCritiques}
        />
      )}
      
      {/* Footer Section */}
      <footer className="app-footer">
        <div className="footer-content">
          <div className="footer-section footer-license">
            <span>MIT License</span>
            <span className="footer-divider">|</span>
            <span className="footer-copyright">© 2026 Intrafere LLC</span>
          </div>
          
          <div className="footer-section footer-links">
            <a
              href="https://intrafere.com/structured-brainstorming-validated-feedback/"
              target="_blank"
              rel="noopener noreferrer"
              className="footer-link footer-link-github"
            >
              How MOTO's Superintelligence Works
            </a>
            <a
              href="https://github.com/Intrafere/MOTO-Autonomous-ASI"
              target="_blank"
              rel="noopener noreferrer"
              className="footer-link footer-link-github"
            >
              Star Our GitHub!
            </a>
            <span className="footer-social-divider" aria-hidden="true" />
            <div className="footer-social-links" aria-label="Follow Intrafere">
              <a
                href="https://x.com/IntrafereLLC"
                target="_blank"
                rel="noopener noreferrer"
                className="footer-social-link footer-social-link-x"
                aria-label="Follow Intrafere Research Group on X"
                title="Follow us on X"
              >
                <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
                  <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24h-6.657l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25h6.826l4.713 6.231 5.45-6.231Zm-1.161 17.52h1.833L7.084 4.126H5.117L17.083 19.77Z" />
                </svg>
                <span>X</span>
              </a>
              <a
                href="https://www.youtube.com/@Intrafere"
                target="_blank"
                rel="noopener noreferrer"
                className="footer-social-link footer-social-link-youtube"
                aria-label="Subscribe to Intrafere on YouTube"
                title="Watch us on YouTube"
              >
                <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
                  <path d="M23.5 6.2a3 3 0 0 0-2.1-2.1C19.5 3.6 12 3.6 12 3.6s-7.5 0-9.4.5A3 3 0 0 0 .5 6.2 31 31 0 0 0 0 12a31 31 0 0 0 .5 5.8 3 3 0 0 0 2.1 2.1c1.9.5 9.4.5 9.4.5s7.5 0 9.4-.5a3 3 0 0 0 2.1-2.1A31 31 0 0 0 24 12a31 31 0 0 0-.5-5.8ZM9.6 15.6V8.4l6.3 3.6-6.3 3.6Z" />
                </svg>
                <span>YouTube</span>
              </a>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}

// The translation provider wraps the whole app shell so App's handlers, the
// Auto Top-p Translate modal, and every viewer share one status.
function AppWithAutoTranslate() {
  return (
    <AutoTranslateProvider>
      <App />
    </AutoTranslateProvider>
  );
}

export default AppWithAutoTranslate;

