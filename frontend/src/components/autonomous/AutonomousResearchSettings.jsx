/**
 * AutonomousResearchSettings - Settings panel for autonomous research mode.
 * Supports configurable multi-submitter brainstorm aggregation (1-10 submitters).
 * Compiler settings expose Writing and Rigor & Proofs roles.
 * Now supports per-role OpenRouter model selection with provider and fallback options.
 */
import ChatLogSettingsSection from '../ChatLogSettingsSection';
import React, { useState, useEffect, useRef, useId } from 'react';
import { openRouterAPI, api, autonomousAPI } from '../../services/api';
import {
  computeCloudProviderAutoSettings,
  computeOpenRouterAutoSettings,
  DEFAULT_OPENROUTER_REASONING_EFFORT,
  findOpenRouterModel,
  formatOpenRouterProviderLabel,
  getOpenRouterProviderTitle,
  getProviderNames,
  getReasoningSupportInfo,
  hasEndpointMetadata,
  normalizeOpenRouterReasoningEffort,
  OPENROUTER_REASONING_EFFORT_OPTIONS,
} from '../../utils/openRouterSelection';
import { refreshOpenRouterCredentialState } from '../../utils/credentialProviderRefresh';
import useCloudAccessProviders from '../../hooks/useCloudAccessProviders';
import {
  chooseCloudAccessProvider,
  isCloudSubscriptionProvider,
  isCloudAccessProvider,
} from '../../utils/oauthProviders';
import LocalServerProviderButtons from '../LocalServerProviderButtons';
import LocalFallbackOptions from '../LocalFallbackOptions';
import {
  AUTONOMOUS_PROFILES_STORAGE_KEY,
  RECOMMENDED_PROFILE_KEYS,
  RECOMMENDED_PROFILES,
  applyAutonomousProfileSelection,
  getStoredAutonomousSettings,
  persistAutonomousProfiles,
  persistAutonomousSettings,
  settingsToAutonomousConfig,
  normalizeProofCompetition,
} from '../../utils/autonomousProfiles';
import CloudProviderModelErrors from '../CloudProviderModelErrors';
import CloudReasoningControl from '../CloudReasoningControl';
import TokenCountNote from '../TokenCountNote';
import RoleAdvancedSettings, { AdvancedLast } from '../RoleAdvancedSettings';
import { duplicateTemperatureVariants, normalizeRoleTemperature } from '../../utils/roleTemperature';
import { normalizeRoleMaxCallSeconds } from '../../utils/roleMaxCallTime';
import { normalizeSuperchargeAcceptanceDepth } from '../../utils/superchargeDepth';
import SuperchargeControl from '../SuperchargeControl';
import HelpTooltip from '../HelpTooltip';
import HighlightedModelsSidebar from '../HighlightedModelsSidebar';
import OpenRouterFreeModelsControl from '../OpenRouterFreeModelsControl';
import ProofStrengthBadge from '../ProofStrengthBadge';
import UsageLevelBadge from '../UsageLevelBadge';
import {
  buildProofSettingsPayload,
  publishProofSettings,
  subscribeToProofSettings,
} from '../../utils/proofRuntimeSettings';
import RawSettingsEditor from '../RawSettingsEditor';
import ProofSelectionSettings from './ProofSelectionSettings';
import { normalizeProofSelection } from '../../utils/proofRunOverrides';
import { readBooleanStorage } from '../../utils/safeStorage';
import { migrateStoredRecommendedModels } from '../../utils/recommendedModelMigration';
import './AutonomousResearch.css';
import '../settings-common.css';

const RAW_VIEW_EXIT_WARNING = 'Switching back to the GUI view will restore your last GUI settings/profile and discard raw-only changes. Continue?';
const formatRawSettings = (value) => JSON.stringify(value, null, 2);
const LEGACY_WRITER_PROFILE_KEY = ['high', 'Context'].join('');

// ModelSelector component - extracted outside to prevent recreation on every render
const ModelSelector = ({
  provider,
  modelId,
  openrouterProv,
  openrouterReasoningEffort,
  fallback,
  onProviderChange,
  onModelChange,
  onOpenrouterProviderChange,
  onOpenrouterReasoningEffortChange,
  onFallbackChange,
  temperature = null,
  onTemperatureChange,
  maxCallSeconds = null,
  onMaxCallSecondsChange,
  showDuplicateTemperatureNote = false,
  temperatureVariant = 0,
  section = 'main',
  roleName = '',
  modelInvalid = false,
  lmStudioModels,
  openRouterModels,
  cloudProviders,
  modelProviders,
  hasOpenRouterKey,
  isRunning,
  lmStudioEnabled,
}) => {
  const effectiveProvider = lmStudioEnabled ? provider : 'openrouter';
  const oauthStatusByProvider = cloudProviders.statusByProvider;
  const configuredOAuthProviders = cloudProviders.configuredProviders;
  const currentModels = effectiveProvider === 'openrouter'
    ? openRouterModels
    : (isCloudAccessProvider(effectiveProvider)
      ? cloudProviders.modelsFor(effectiveProvider)
      : lmStudioModels);
  const providers = modelId && effectiveProvider === 'openrouter'
    ? getProviderNames(modelProviders[modelId])
    : [];
  const reasoningInfo = effectiveProvider === 'openrouter'
    ? getReasoningSupportInfo(modelProviders[modelId], openrouterProv || null)
    : { hasEndpointMetadata: false, supportsReasoning: false };
  const selectedModelMissing = Boolean(
    modelId && !currentModels.some((model) => model.id === modelId)
  );

  const advanced = modelId ? (
    <RoleAdvancedSettings
      roleName={roleName}
      temperature={temperature}
      onTemperatureChange={onTemperatureChange}
      maxCallSeconds={maxCallSeconds}
      onMaxCallSecondsChange={onMaxCallSecondsChange}
      provider={effectiveProvider}
      modelId={modelId}
      openRouterModel={effectiveProvider === 'openrouter' || isCloudAccessProvider(effectiveProvider) ? currentModels.find((m) => m.id === modelId) : null}
      disabled={isRunning}
      showDuplicateNote={showDuplicateTemperatureNote}
      temperatureVariant={temperatureVariant}
      localFallbackAvailable={lmStudioEnabled}
    >
      {effectiveProvider === 'openrouter' && (
        <div className="settings-row">
          <label>Reasoning Effort</label>
          <select
            value={normalizeOpenRouterReasoningEffort(openrouterReasoningEffort)}
            onChange={(e) => onOpenrouterReasoningEffortChange(e.target.value)}
            disabled={isRunning}
          >
            {OPENROUTER_REASONING_EFFORT_OPTIONS.map(option => (
              <option key={option.value} value={option.value}>{option.label}</option>
            ))}
          </select>
          <small className="settings-hint">
            {reasoningInfo.hasEndpointMetadata && !reasoningInfo.supportsReasoning
              ? 'This selected host does not advertise reasoning support; OpenRouter may ignore the setting.'
              : 'Auto sends OpenRouter max reasoning effort by default.'}
          </small>
        </div>
      )}

      {isCloudAccessProvider(effectiveProvider) && (
        <CloudReasoningControl
          provider={effectiveProvider}
          modelId={modelId}
          models={currentModels}
          value={openrouterReasoningEffort}
          disabled={isRunning}
          onChange={onOpenrouterReasoningEffortChange}
        />
      )}
    </RoleAdvancedSettings>
  ) : null;
  if (section === 'advanced') return advanced;

  return (
    <>
      {/* Provider Toggle */}
      <div className="settings-row">
        <label>Provider</label>
        {lmStudioEnabled ? (
          <div className="provider-toggle-group">
            <button
              type="button"
              className={`provider-toggle-btn${provider === 'lm_studio' ? ' active-lm' : ''}`}
              onClick={() => onProviderChange('lm_studio')}
              disabled={isRunning}
            >
              LM Studio
            </button>
            <LocalServerProviderButtons
              provider={provider}
              statusByProvider={oauthStatusByProvider}
              disabled={isRunning}
              onSelect={onProviderChange}
            />
            <button
              type="button"
              className={`provider-toggle-btn${provider === 'openrouter' ? ' active-or-orange' : ''}`}
              onClick={() => hasOpenRouterKey && onProviderChange('openrouter')}
              disabled={isRunning || !hasOpenRouterKey}
              style={!hasOpenRouterKey ? { color: '#666' } : undefined}
              title={!hasOpenRouterKey ? 'Set OpenRouter API key first' : 'Use OpenRouter'}
            >
              OpenRouter
            </button>
            <button
              type="button"
              className={`provider-toggle-btn${isCloudSubscriptionProvider(provider) ? ' active-or-orange' : ''}`}
              onClick={() => {
                if (configuredOAuthProviders.length > 0) {
                  onProviderChange(chooseCloudAccessProvider(oauthStatusByProvider, provider));
                }
              }}
              disabled={isRunning || configuredOAuthProviders.length === 0}
              style={configuredOAuthProviders.length === 0 ? { color: '#666' } : undefined}
              title={configuredOAuthProviders.length === 0 ? 'Set up a cloud provider login or API key first' : 'Use a configured cloud provider'}
            >
              Cloud
            </button>
            {isCloudSubscriptionProvider(provider) && configuredOAuthProviders.length > 1 && (
              <select
                value={provider}
                onChange={(event) => onProviderChange(event.target.value)}
                disabled={isRunning}
                title="Select cloud provider"
                className="input-dark provider-toggle-select"
              >
                {configuredOAuthProviders.map((oauthProvider) => (
                  <option key={oauthProvider.id} value={oauthProvider.id}>
                    {oauthProvider.label}
                  </option>
                ))}
              </select>
            )}
          </div>
        ) : (
          <small className="settings-hint">OpenRouter is required in this deployment.</small>
        )}
      </div>

      {/* Model Selection */}
      <div className="settings-row">
        <label>Model</label>
        <select
          value={modelId || ''}
          onChange={(e) => onModelChange(e.target.value)}
          disabled={isRunning}
          className={modelInvalid ? 'settings-field--invalid' : undefined}
          aria-invalid={modelInvalid || undefined}
        >
          <option value="">Select model...</option>
          {selectedModelMissing && (
            <option value={modelId}>{modelId} (configured)</option>
          )}
          {currentModels.map(m => {
            const isFree = effectiveProvider === 'openrouter' && 
                          m.pricing?.prompt === "0" && 
                          m.pricing?.completion === "0";
            const displayName = m.name || m.id;
            const contextInfo = m.context_length ? ` (${Math.round(m.context_length/1000)}K)` : '';
            
            return (
              <option key={m.id} value={m.id}>
                {displayName}{contextInfo}{isFree ? ' [FREE]' : ''}
              </option>
            );
          })}
        </select>
      </div>

      {/* OpenRouter Provider (if OpenRouter) */}
      {effectiveProvider === 'openrouter' && modelId && (
        <div className="settings-row">
          <label>Host Provider (optional)</label>
          <select
            className="openrouter-host-provider-select"
            value={openrouterProv || ''}
            onChange={(e) => onOpenrouterProviderChange(e.target.value || null)}
            disabled={isRunning}
            title={getOpenRouterProviderTitle(openrouterProv)}
          >
            <option value="">Auto (let OpenRouter choose)</option>
            {providers.map(p => (
              <option key={p} value={p} title={getOpenRouterProviderTitle(p)}>
                {formatOpenRouterProviderLabel(p)}
              </option>
            ))}
          </select>
        </div>
      )}

      {/* Local fallback: an LM Studio or vLLM model (not for LM Studio roles) */}
      {effectiveProvider !== 'lm_studio' && lmStudioEnabled && (
        <div className="settings-row">
          <label className="label--muted">Local Fallback (optional)</label>
          <select
            value={fallback || ''}
            onChange={(e) => onFallbackChange(e.target.value || null)}
            disabled={isRunning}
          >
            <LocalFallbackOptions
              lmStudioModels={lmStudioModels}
              modelsFor={cloudProviders.modelsFor}
              provider={effectiveProvider}
              modelId={modelId}
              value={fallback}
            />
          </select>
          <small className="settings-hint">An LM Studio or vLLM model used if this role's provider fails or credits run out</small>
        </div>
      )}
    </>
  );
};

// RoleConfig component - extracted outside to prevent recreation on every render
const RoleConfig = ({
  title,
  hint,
  rolePrefix,
  localConfig,
  handleProviderChange,
  handleModelChange,
  handleOpenRouterProviderChange,
  handleChange,
  handleNumericBlur,
  isRunning,
  lmStudioModels,
  openRouterModels,
  cloudProviders,
  modelProviders,
  hasOpenRouterKey,
  lmStudioEnabled,
  showProofStrengthBadge = false,
  disabled = false,
  issueFields = null,
}) => {
  const modelInvalid = Boolean(issueFields?.has('model'));
  const limitsInvalid = Boolean(issueFields?.has('limits'));
  const storedProvider = localConfig[`${rolePrefix}_provider`] || '';
  const provider = lmStudioEnabled ? storedProvider : 'openrouter';
  const modelId = localConfig[`${rolePrefix}_model`] || '';
  const openrouterProv = localConfig[`${rolePrefix}_openrouter_provider`];
  const openrouterReasoningEffort = localConfig[`${rolePrefix}_openrouter_reasoning_effort`];
  const fallback = localConfig[`${rolePrefix}_lm_studio_fallback`];
  const contextWindow = localConfig[`${rolePrefix}_context_window`] ?? '';
  const maxTokens = localConfig[`${rolePrefix}_max_tokens`] ?? '';
  const superchargeEnabled = Boolean(localConfig[`${rolePrefix}_supercharge_enabled`]);
  const superchargeAcceptanceDepth = normalizeSuperchargeAcceptanceDepth(localConfig[`${rolePrefix}_supercharge_acceptance_depth`]);
  const temperature = normalizeRoleTemperature(localConfig[`${rolePrefix}_temperature`]);
  const maxCallSeconds = normalizeRoleMaxCallSeconds(localConfig[`${rolePrefix}_max_call_seconds`]);

  return (
    <div
      className={`submitter-config-section${provider === 'openrouter' ? ' role-config-card--openrouter-orange' : ''}${issueFields ? ' role-config-card--invalid' : ''}`}
      aria-disabled={disabled}
      style={disabled ? { opacity: 0.55, pointerEvents: 'none' } : undefined}
    >
      <h5 className={provider === 'openrouter' ? 'card-title--orange' : ''}>
        <span className="role-title-with-badges">
          <span>{title}</span>
          {showProofStrengthBadge && <ProofStrengthBadge />}
        </span>
        {provider === 'openrouter' && <span className="provider-badge-inline">[OpenRouter]</span>}
      </h5>
      {hint && <p className="settings-hint">{hint}</p>}
      {disabled && (
        <p className="settings-hint">
          Assistant requires Session History Memory. Enable it from Connectivity to edit or run this role.
        </p>
      )}

      <AdvancedLast
        selector={(
          <ModelSelector
            roleName={typeof title === 'string' ? title : ''}
            modelInvalid={modelInvalid}
            provider={provider}
            modelId={modelId}
            openrouterProv={openrouterProv}
            openrouterReasoningEffort={openrouterReasoningEffort}
            fallback={fallback}
            onProviderChange={(p) => handleProviderChange(rolePrefix, p)}
            onModelChange={(m) => handleModelChange(rolePrefix, m)}
            onOpenrouterProviderChange={(p) => handleOpenRouterProviderChange(rolePrefix, p)}
            onOpenrouterReasoningEffortChange={(effort) => handleChange(`${rolePrefix}_openrouter_reasoning_effort`, normalizeOpenRouterReasoningEffort(effort, provider))}
            onFallbackChange={(f) => handleChange(`${rolePrefix}_lm_studio_fallback`, f)}
            temperature={temperature}
            onTemperatureChange={(value) => handleChange(`${rolePrefix}_temperature`, value)}
            maxCallSeconds={maxCallSeconds}
            onMaxCallSecondsChange={(value) => handleChange(`${rolePrefix}_max_call_seconds`, value)}
            lmStudioModels={lmStudioModels}
            openRouterModels={openRouterModels}
            cloudProviders={cloudProviders}
            modelProviders={modelProviders}
            hasOpenRouterKey={hasOpenRouterKey}
            isRunning={isRunning || disabled}
            lmStudioEnabled={lmStudioEnabled}
          />
        )}
      >

        <div className="settings-row">
          <label>Context Window</label>
          <input
            type="number"
            value={contextWindow}
            onChange={(e) => handleChange(`${rolePrefix}_context_window`, e.target.value)}
            onBlur={(e) => handleNumericBlur(`${rolePrefix}_context_window`, e.target.value)}
            disabled={isRunning || disabled}
            className={limitsInvalid ? 'settings-field--invalid' : undefined}
            aria-invalid={limitsInvalid || undefined}
            min={4096}
            max={50000000}
            step={1024}
          />
          <TokenCountNote provider={provider} modelId={modelId} contextWindow={contextWindow} />
        </div>

        <div className="settings-row">
          <label>Max Output Tokens</label>
          <input
            type="number"
            value={maxTokens}
            onChange={(e) => handleChange(`${rolePrefix}_max_tokens`, e.target.value)}
            onBlur={(e) => handleNumericBlur(`${rolePrefix}_max_tokens`, e.target.value)}
            disabled={isRunning || disabled}
            className={limitsInvalid ? 'settings-field--invalid' : undefined}
            aria-invalid={limitsInvalid || undefined}
            min={1000}
            max={50000000}
            step={1000}
          />
        </div>

        <SuperchargeControl
          enabled={superchargeEnabled}
          depth={superchargeAcceptanceDepth}
          disabled={isRunning || disabled}
          onEnabledChange={(checked) => handleChange(`${rolePrefix}_supercharge_enabled`, checked)}
          onDepthChange={(value) => handleChange(`${rolePrefix}_supercharge_acceptance_depth`, value)}
        />
      </AdvancedLast>
    </div>
  );
};

const COMPETITION_FIELDS = {
  provider: 'provider', model: 'model_id', context_window: 'context_window',
  max_tokens: 'max_tokens', openrouter_provider: 'openrouter_provider',
  openrouter_reasoning_effort: 'openrouter_reasoning_effort',
  lm_studio_fallback: 'lm_studio_fallback_id', supercharge_enabled: 'supercharge_enabled',
  supercharge_acceptance_depth: 'supercharge_acceptance_depth',
  temperature: 'temperature', max_call_seconds: 'max_call_seconds',
};

// primaryRoleHandlers are the Rigor & Proofs role handlers: the primary card edits that role directly.
export const ProofCompetitionSettings = ({ localConfig, onChange, getAutoSettingsForModel,
  getCloudAccessAutoSettingsForModel, primaryRoleHandlers, ...roleProps }) => {
  const competition = normalizeProofCompetition(localConfig.proof_competition);
  const requestGeneration = useRef(0);
  useEffect(() => { requestGeneration.current += 1; }, [localConfig.high_param_model]);
  useEffect(() => () => { requestGeneration.current += 1; }, []);
  const primary = Object.fromEntries(Object.entries(COMPETITION_FIELDS)
    .map(([suffix, field]) => [field, localConfig[`high_param_${suffix}`]]));
  const update = (index, patch, expected) => onChange(current => {
    const state = normalizeProofCompetition(current);
    if (!state.secondaries[index] || (expected && Object.entries(expected)
      .some(([key, value]) => state.secondaries[index][key] !== value))) return state;
    return { ...state, secondaries: state.secondaries.map((role, i) => i === index ? { ...role, ...patch } : role) };
  });
  const selectModel = async (index, model_id, openrouter_provider = null) => {
    const generation = ++requestGeneration.current;
    const provider = competition.secondaries[index].provider;
    update(index, { model_id, openrouter_provider });
    if (!model_id || (provider !== 'openrouter' && !isCloudAccessProvider(provider))) return;
    let settings;
    try {
      settings = provider === 'openrouter'
        ? await getAutoSettingsForModel(model_id, openrouter_provider)
        : getCloudAccessAutoSettingsForModel(provider, model_id);
    } catch {
      // Metadata is optional: retain the selected route and explicit token settings.
      return;
    }
    if (!settings || generation !== requestGeneration.current) return;
    update(index, {
      ...(settings.contextWindowKnown ? { context_window: settings.contextWindow } : {}),
      ...(settings.outputCapKnown ? { max_tokens: settings.maxOutputTokens } : {}),
    }, { provider, model_id, openrouter_provider });
  };
  const renderPrimary = () => <RoleConfig
    {...roleProps}
    {...primaryRoleHandlers}
    title="Primary proof model (same as Rigor & Proofs)"
    hint="Changing this model also changes the Rigor & Proofs Submitter above, which keeps discovery and critique."
    rolePrefix="high_param"
    localConfig={localConfig}
  />;
  const renderRole = (role, index) => <RoleConfig
    {...roleProps}
    title={`Secondary proof model ${index + 1}`}
    rolePrefix="competitor"
    localConfig={Object.fromEntries(Object.entries(COMPETITION_FIELDS)
      .map(([suffix, field]) => [`competitor_${suffix}`, role[field]]))}
    handleChange={(field, value) => update(index, { [COMPETITION_FIELDS[field.replace('competitor_', '')]]: value })}
    handleNumericBlur={(field, value) => update(index, { [COMPETITION_FIELDS[field.replace('competitor_', '')]]: value === '' ? '' : Number(value) })}
    handleProviderChange={(_, provider) => update(index, { provider, model_id: '', openrouter_provider: null,
      openrouter_reasoning_effort: DEFAULT_OPENROUTER_REASONING_EFFORT, lm_studio_fallback_id: null })}
    handleModelChange={(_, model) => selectModel(index, model)}
    handleOpenRouterProviderChange={(_, host) => selectModel(index, role.model_id, host)}
  />;
  return <section aria-label="Proof model competition">
    <label className="settings-checkbox-label">
      <input type="checkbox" checked={competition.enabled} disabled={roleProps.isRunning}
        onChange={event => {
          const enabled = event.target.checked;
          onChange(current => {
            const state = normalizeProofCompetition(current);
            return { enabled, secondaries: enabled && !state.secondaries.length
              ? [{ ...primary, model_id: '', supercharge_enabled: false }] : state.secondaries };
          });
        }} />
      Duplicate role to compete against other AI(s)
    </label>
    <UsageLevelBadge featureId="proofs.competition"
      context={{ models: 1 + Math.max(1, competition.secondaries.length) }} />
    <HelpTooltip label="Learn about proof model competition" useFixedPosition>
      Each model gets up to five proof attempts. A secondary tries only after the preceding model exhausts its attempts;
      the first Lean success ends that candidate's chain. Models keep private failure feedback. Pipelined handoffs let
      the primary move ahead while secondaries work, increasing concurrent model work and potentially API usage and cost.
      Added models perform formalization only; discovery and critique remain with Rigor & Proofs. Lean checks stay serialized.
    </HelpTooltip>
    {competition.enabled && <>
      {renderPrimary()}
      {!primary.model_id && <p className="settings-hint">Select a primary proof model to run with competitors.</p>}
      {competition.secondaries.map((role, index) => <div key={index}>
        {renderRole(role, index)}
        <button type="button" disabled={roleProps.isRunning} aria-label={`Remove secondary proof model ${index + 1}`}
          onClick={() => {
            requestGeneration.current += 1;
            onChange(current => ({ ...current, secondaries: current.secondaries.filter((_, i) => i !== index) }));
          }}>
          Remove secondary
        </button>
      </div>)}
      <button type="button" disabled={roleProps.isRunning} onClick={() => onChange(current => ({ ...current,
        secondaries: [...current.secondaries, { ...primary, model_id: '', supercharge_enabled: false }],
      }))}>+ Add secondary proof model</button>
    </>}
  </section>;
};

const AutonomousResearchSettings = ({
  config,
  onConfigChange,
  models,
  capabilities,
  connectivityStatus,
  credentialStatusRefreshToken = 0,
  isRunning,
  developerModeEnabled = false,
  settingsIssues = null,
  settingsIssueRequest = 0,
}) => {
  // Roles Start refused, by settings role key -> fields to fix (model, limits).
  const issueFieldsByRole = new Map();
  (settingsIssues?.roleIssues || []).forEach(({ role, field }) => {
    if (!issueFieldsByRole.has(role)) issueFieldsByRole.set(role, new Set());
    issueFieldsByRole.get(role).add(field);
  });
  const settingsRootRef = useRef(null);
  useEffect(() => {
    if (!settingsIssueRequest) return;
    const root = settingsRootRef.current;
    const target = root?.querySelector('.role-config-card--invalid') || root?.querySelector('.settings-issues-banner');
    target?.scrollIntoView?.({ behavior: 'smooth', block: 'center' });
  }, [settingsIssueRequest]);
  // Models and OpenRouter state
  const [lmStudioModels, setLmStudioModels] = useState(models || []);
  const [openRouterModels, setOpenRouterModels] = useState([]);
  const [modelProviders, setModelProviders] = useState({});
  const [hasOpenRouterKey, setHasOpenRouterKey] = useState(false);
  const [loadingOpenRouter, setLoadingOpenRouter] = useState(false);
  const [freeOnly, setFreeOnly] = useState(false);
  const [freeModelLooping, setFreeModelLooping] = useState(false);
  const [freeModelAutoSelector, setFreeModelAutoSelector] = useState(false);
  const [tier3Enabled, setTier3Enabled] = useState(false);
  const [isLoadedFromStorage, setIsLoadedFromStorage] = useState(false);

  // Profile management state
  const [userProfiles, setUserProfiles] = useState({});
  const [selectedProfile, setSelectedProfile] = useState('');
  const [profileApplyError, setProfileApplyError] = useState('');
  const [showSaveDialog, setShowSaveDialog] = useState(false);
  const [newProfileName, setNewProfileName] = useState('');
  const [editRawSettings, setEditRawSettings] = useState(false);
  const [rawSettingsText, setRawSettingsText] = useState('');
  const [rawSettingsMessage, setRawSettingsMessage] = useState('');
  const [guiSettingsBeforeRaw, setGuiSettingsBeforeRaw] = useState(null);

  const [proofStatus, setProofStatus] = useState(null);
  const [proofSettingsEnabled, setProofSettingsEnabled] = useState(false);
  const [proofSettingsTimeout, setProofSettingsTimeout] = useState('2000');
  const [proofSettingsLspEnabled, setProofSettingsLspEnabled] = useState(false);
  const [proofSettingsLspIdleTimeout, setProofSettingsLspIdleTimeout] = useState('600');
  const [proofSettingsMaxParallelCandidates, setProofSettingsMaxParallelCandidates] = useState('6');
  const submitterUsageId = useId();
  const proofParallelUsageId = useId();
  const [proofSettingsSmtEnabled, setProofSettingsSmtEnabled] = useState(false);
  const [proofSettingsSmtTimeout, setProofSettingsSmtTimeout] = useState('300');
  const [savingProofSettings, setSavingProofSettings] = useState(false);
  const [proofSettingsMessage, setProofSettingsMessage] = useState('');
  
  // Critique prompt editor state
  const [advancedSettingsExpanded, setAdvancedSettingsExpanded] = useState(false);
  const [critiquePromptExpanded, setCritiquePromptExpanded] = useState(false);
  const [customCritiquePrompt, setCustomCritiquePrompt] = useState('');
  const [critiquePromptSaved, setCritiquePromptSaved] = useState(false);
  const [defaultCritiquePrompt, setDefaultCritiquePrompt] = useState('');
  const lmStudioEnabled = capabilities?.lmStudioEnabled !== false;
  const genericMode = Boolean(capabilities?.genericMode);
  const cloudProviders = useCloudAccessProviders({
    capabilities,
    refreshToken: credentialStatusRefreshToken,
    logContext: 'Autonomous settings',
  });
  const assistantMemoryEnabled = connectivityStatus?.skills?.agent_conversation_memory?.enabled === true;
  const showLean4Settings = Boolean(lmStudioEnabled && proofStatus?.lean4_path && !genericMode);

  useEffect(() => {
    if (!developerModeEnabled && editRawSettings) {
      setEditRawSettings(false);
      setRawSettingsMessage('');
    }
  }, [developerModeEnabled, editRawSettings]);

  const handleCollapsibleKeyDown = (event, toggleFn) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      toggleFn();
    }
  };

  // Parse submitter configs from config
  const parseSubmitterConfigs = (cfg) => {
    if (!Array.isArray(cfg?.submitter_configs)) {
      return [];
    }
    return cfg.submitter_configs.map((c, idx) => ({
      ...c,
      submitterId: idx + 1,
      openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(c.openrouterReasoningEffort || c.openrouter_reasoning_effort, c.provider),
      temperature: normalizeRoleTemperature(c.temperature),
      maxCallSeconds: normalizeRoleMaxCallSeconds(c.maxCallSeconds),
    }));
  };

  const [numSubmitters, setNumSubmitters] = useState(
    Array.isArray(config?.submitter_configs) ? config.submitter_configs.length : 0
  );
  const [submitterConfigs, setSubmitterConfigs] = useState(
    parseSubmitterConfigs(config)
  );
  
  const [localConfig, setLocalConfig] = useState(() => ({ ...config }));
  const numSubmittersRef = useRef(numSubmitters);
  const submitterConfigsRef = useRef(submitterConfigs);
  const submitterTemperatureVariants = duplicateTemperatureVariants(submitterConfigs.slice(0, numSubmitters));
  const localConfigRef = useRef(localConfig);

  useEffect(() => {
    numSubmittersRef.current = numSubmitters;
  }, [numSubmitters]);

  useEffect(() => {
    submitterConfigsRef.current = submitterConfigs;
  }, [submitterConfigs]);

  useEffect(() => {
    localConfigRef.current = localConfig;
  }, [localConfig]);

  // Normalize profile models (fix common issues like blank submitters)
  const normalizeProfile = (profile) => {
    if (!profile) return profile;
    
    const normalized = { ...profile };
    const legacyWriter = normalized[LEGACY_WRITER_PROFILE_KEY];
    if (
      legacyWriter
      && (!normalized.writer || !String(normalized.writer.modelId || '').trim())
    ) {
      normalized.writer = { ...(normalized.writer || {}), ...legacyWriter };
    }
    if (legacyWriter) {
      delete normalized[LEGACY_WRITER_PROFILE_KEY];
    }
    
    // Remove obsolete metadata without inventing missing role selections.
    if (normalized.submitters && Array.isArray(normalized.submitters)) {
      normalized.submitters = normalized.submitters.map((submitter) => {
        let normalized_submitter = { ...submitter };
        
        // Remove any legacy modelPattern field
        delete normalized_submitter.modelPattern;
        
        return normalized_submitter;
      });
    }
    
    // Normalize visible roles and drop deprecated standalone critique profile data.
    const normalizeRole = (role) => {
      if (!role) return role;
      const norm = { ...role };
      delete norm.modelPattern; // Remove legacy field
      return norm;
    };
    
    normalized.validator = normalizeRole(normalized.validator);
    normalized.writer = normalizeRole(normalized.writer);
    if (!normalized.highParam?.modelId && normalized.critique?.modelId) {
      normalized.highParam = normalizeRole(normalized.critique);
    }
    normalized.highParam = normalizeRole(normalized.highParam);
    delete normalized.critique;
    
    return normalized;
  };

  // Check OpenRouter key status and fetch models on mount
  useEffect(() => {
    const init = async () => {
      // Load user profiles from localStorage (after moving them off retired models)
      migrateStoredRecommendedModels();
      const savedProfiles = localStorage.getItem(AUTONOMOUS_PROFILES_STORAGE_KEY);
      if (savedProfiles) {
        try {
          let profiles = JSON.parse(savedProfiles);
          // Normalize all profiles on load
          const normalized = {};
          for (const [key, profile] of Object.entries(profiles)) {
            normalized[key] = normalizeProfile(profile);
          }
          setUserProfiles(normalized);
          // Save normalized profiles back to localStorage if any changes were made
          if (JSON.stringify(normalized) !== JSON.stringify(profiles)) {
            persistAutonomousProfiles(normalized);
            console.log('[Profile Normalization] Profiles updated and saved to localStorage');
          }
        } catch (err) {
          console.error('Failed to load user profiles:', err);
        }
      }

      const settings = getStoredAutonomousSettings();
      if (Number.isInteger(settings.numSubmitters)) setNumSubmitters(settings.numSubmitters);
      if (Array.isArray(settings.submitterConfigs)) setSubmitterConfigs(settings.submitterConfigs);
      if (settings.localConfig) {
        setLocalConfig(prev => ({ ...prev, ...settings.localConfig }));
      }
      setSelectedProfile(settings.selectedProfile || '');
      if (settings.freeOnly !== undefined) setFreeOnly(settings.freeOnly);
      if (settings.freeModelLooping !== undefined) setFreeModelLooping(settings.freeModelLooping);
      if (settings.freeModelAutoSelector !== undefined) setFreeModelAutoSelector(settings.freeModelAutoSelector);
      if (settings.tier3Enabled !== undefined) setTier3Enabled(settings.tier3Enabled);
      if (settings.modelProviders) setModelProviders(settings.modelProviders);

      try {
        const freeModelSettings = await openRouterAPI.getFreeModelSettings();
        setFreeModelLooping(freeModelSettings.looping_enabled ?? false);
        setFreeModelAutoSelector(freeModelSettings.auto_selector_enabled ?? false);
      } catch (err) {
        console.error('Failed to load free model settings:', err);
      }
      
      try {
        const status = await openRouterAPI.getApiKeyStatus();
        setHasOpenRouterKey(status.has_key);
        if (status.has_key) {
          fetchOpenRouterModels();
        }
      } catch (err) {
        console.error('Failed to check OpenRouter key:', err);
      }

      // Try to fetch fresh LM Studio models
      if (lmStudioEnabled) {
        try {
          const freshModels = await api.getModels();
          setLmStudioModels(freshModels.models || freshModels || []);
        } catch (err) {
          console.error('Failed to fetch LM Studio models:', err);
        }
      } else {
        setLmStudioModels([]);
      }
      
      setIsLoadedFromStorage(true);
    };
    init();
  }, [lmStudioEnabled]);

  useEffect(() => {
    if (genericMode) {
      setProofStatus(null);
      return;
    }

    const loadProofStatus = async () => {
      try {
        const status = await autonomousAPI.getProofStatus();
        setProofStatus(status);
        setProofSettingsEnabled(Boolean(status.lean4_user_enabled ?? status.lean4_enabled));
        setProofSettingsTimeout(String(status.lean4_proof_timeout ?? 2000));
        setProofSettingsLspEnabled(Boolean(status.lean4_lsp_enabled));
        setProofSettingsLspIdleTimeout(String(status.lean4_lsp_idle_timeout ?? 600));
        setProofSettingsMaxParallelCandidates(String(status.proof_max_parallel_candidates ?? 6));
        setProofSettingsSmtEnabled(Boolean(status.smt_enabled));
        setProofSettingsSmtTimeout(String(status.smt_timeout ?? 300));
      } catch (err) {
        console.error('Failed to load Lean 4 proof status:', err);
      }
    };

    loadProofStatus();
  }, [genericMode]);

  // Allowed Outputs proof options edit the same settings; follow their saves
  // without discarding other unsaved edits in this panel.
  useEffect(() => subscribeToProofSettings((status) => {
    setProofStatus(status);
    setProofSettingsMaxParallelCandidates(String(status.proof_max_parallel_candidates ?? 6));
  }), []);

  // Fetch providers for any OpenRouter models after settings are loaded
  useEffect(() => {
    if (!isLoadedFromStorage || !hasOpenRouterKey) return;
    
    // Fetch providers for submitter configs
    submitterConfigs.forEach(cfg => {
      if (cfg.provider === 'openrouter' && cfg.modelId) {
        fetchProvidersForModel(cfg.modelId);
      }
    });
    
    // Fetch providers for validator
    if (localConfig.validator_provider === 'openrouter' && localConfig.validator_model) {
      fetchProvidersForModel(localConfig.validator_model);
    }

    // Fetch providers for Assistant
    if (localConfig.assistant_provider === 'openrouter' && localConfig.assistant_model) {
      fetchProvidersForModel(localConfig.assistant_model);
    }
    
    // Fetch providers for writer
    if (localConfig.writer_provider === 'openrouter' && localConfig.writer_model) {
      fetchProvidersForModel(localConfig.writer_model);
    }
    
    normalizeProofCompetition(localConfig.proof_competition).secondaries.forEach(role => {
      if (role.provider === 'openrouter' && role.model_id) fetchProvidersForModel(role.model_id);
    });

    // Fetch providers for Rigor & Proofs
    if (localConfig.high_param_provider === 'openrouter' && localConfig.high_param_model) {
      fetchProvidersForModel(localConfig.high_param_model);
    }
    
    // Fetch providers for deprecated critique compatibility fields
    if (localConfig.critique_submitter_provider === 'openrouter' && localConfig.critique_submitter_model) {
      fetchProvidersForModel(localConfig.critique_submitter_model);
    }
  }, [isLoadedFromStorage, hasOpenRouterKey, submitterConfigs, localConfig]);

  // Save settings to localStorage whenever values change
  useEffect(() => {
    if (!isLoadedFromStorage) return;
    
    const settings = {
      numSubmitters,
      submitterConfigs: submitterConfigs.slice(0, numSubmitters),
      localConfig,
      freeOnly,
      freeModelLooping,
      freeModelAutoSelector,
      allowMathematicalProofs: config?.allow_mathematical_proofs ?? false,
      allowResearchPapers: config?.allow_research_papers ?? true,
      tier3Enabled,
      creativityEmphasisBoostEnabled: config?.creativity_emphasis_boost_enabled ?? false,
      modelProviders,
      selectedProfile,
    };
    persistAutonomousSettings(settings);
  }, [isLoadedFromStorage, numSubmitters, submitterConfigs, localConfig, freeOnly, freeModelLooping, freeModelAutoSelector, tier3Enabled, modelProviders, selectedProfile]);

  useEffect(() => {
    if (!isLoadedFromStorage || lmStudioEnabled) {
      return;
    }

    setLmStudioModels([]);

    const normalizedSubmitters = submitterConfigs.map((submitterConfig) => {
      const keepOpenRouterState = submitterConfig.provider === 'openrouter';
      return {
        ...submitterConfig,
        provider: 'openrouter',
        modelId: keepOpenRouterState ? (submitterConfig.modelId || '') : '',
        openrouterProvider: keepOpenRouterState ? (submitterConfig.openrouterProvider || null) : null,
        openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(submitterConfig.openrouterReasoningEffort),
        lmStudioFallbackId: null,
      };
    });

    const competition = normalizeProofCompetition(localConfig.proof_competition);
    const normalizedLocalConfig = { ...localConfig, proof_competition: {
      ...competition,
      secondaries: competition.secondaries.map(role => ({ ...role, provider: 'openrouter',
        model_id: role.provider === 'openrouter' ? role.model_id : '',
        openrouter_provider: role.provider === 'openrouter' ? role.openrouter_provider : null,
        lm_studio_fallback_id: null,
      })),
    } };
    ['validator', 'assistant', 'writer', 'high_param', 'critique_submitter'].forEach((rolePrefix) => {
      const providerKey = `${rolePrefix}_provider`;
      const modelKey = `${rolePrefix}_model`;
      const openRouterProviderKey = `${rolePrefix}_openrouter_provider`;
      const reasoningEffortKey = `${rolePrefix}_openrouter_reasoning_effort`;
      const fallbackKey = `${rolePrefix}_lm_studio_fallback`;
      const keepOpenRouterState = normalizedLocalConfig[providerKey] === 'openrouter';

      normalizedLocalConfig[providerKey] = 'openrouter';
      normalizedLocalConfig[modelKey] = keepOpenRouterState ? (normalizedLocalConfig[modelKey] || '') : '';
      normalizedLocalConfig[openRouterProviderKey] = keepOpenRouterState
        ? (normalizedLocalConfig[openRouterProviderKey] || null)
        : null;
      normalizedLocalConfig[reasoningEffortKey] = normalizeOpenRouterReasoningEffort(normalizedLocalConfig[reasoningEffortKey]);
      normalizedLocalConfig[fallbackKey] = null;
    });

    if (JSON.stringify(normalizedSubmitters) !== JSON.stringify(submitterConfigs)) {
      setSubmitterConfigs(normalizedSubmitters);
    }
    if (JSON.stringify(normalizedLocalConfig) !== JSON.stringify(localConfig)) {
      setLocalConfig(normalizedLocalConfig);
    }

    const currentConfig = {
      ...localConfig,
      submitter_configs: submitterConfigs.slice(0, numSubmitters),
      allow_mathematical_proofs: config?.allow_mathematical_proofs ?? false,
      allow_research_papers: config?.allow_research_papers ?? true,
      tier3_enabled: tier3Enabled,
    };
    const nextConfig = {
      ...normalizedLocalConfig,
      submitter_configs: normalizedSubmitters.slice(0, numSubmitters),
      allow_mathematical_proofs: config?.allow_mathematical_proofs ?? false,
      allow_research_papers: config?.allow_research_papers ?? true,
      tier3_enabled: tier3Enabled,
    };
    if (JSON.stringify(nextConfig) !== JSON.stringify(currentConfig)) {
      onConfigChange(nextConfig);
    }
  }, [
    isLoadedFromStorage,
    lmStudioEnabled,
    submitterConfigs,
    localConfig,
    numSubmitters,
    tier3Enabled,
    onConfigChange,
  ]);

  useEffect(() => {
    if (!isLoadedFromStorage) return;
    onConfigChange({ proof_competition: normalizeProofCompetition(localConfig.proof_competition) });
  }, [isLoadedFromStorage, localConfig.proof_competition]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!isLoadedFromStorage) return;
    onConfigChange({ proof_selection: normalizeProofSelection(localConfig.proof_selection) });
  }, [isLoadedFromStorage, localConfig.proof_selection]); // eslint-disable-line react-hooks/exhaustive-deps

  // Update LM Studio models when prop changes
  useEffect(() => {
    if (!lmStudioEnabled) {
      setLmStudioModels([]);
      return;
    }

    if (models && models.length > 0) {
      setLmStudioModels(models);
    }
  }, [models, lmStudioEnabled]);

  // Propagate tier3Enabled to parent config whenever it changes
  useEffect(() => {
    if (!isLoadedFromStorage) return;
    onConfigChange({
      ...localConfig,
      submitter_configs: submitterConfigs.slice(0, numSubmitters),
      allow_mathematical_proofs: config?.allow_mathematical_proofs ?? false,
      allow_research_papers: config?.allow_research_papers ?? true,
      tier3_enabled: tier3Enabled
    });
  }, [tier3Enabled]); // eslint-disable-line react-hooks/exhaustive-deps

  // Initialize from config only once on mount
  const [initialized, setInitialized] = useState(false);
  useEffect(() => {
    if (!initialized && config) {
      setLocalConfig(prev => ({ ...prev, ...config }));
      if (config.submitter_configs) {
        setSubmitterConfigs(parseSubmitterConfigs(config));
        setNumSubmitters(Number.isInteger(config.num_submitters) ? config.num_submitters : config.submitter_configs.length);
      }
      setInitialized(true);
    }
  }, [config, initialized]);

  const fetchOpenRouterModels = async (freeFilter = freeOnly) => {
    setLoadingOpenRouter(true);
    try {
      const result = await openRouterAPI.getModels(null, freeFilter);
      setOpenRouterModels(result.models || []);
    } catch (err) {
      console.error('Failed to fetch OpenRouter models:', err);
    } finally {
      setLoadingOpenRouter(false);
    }
  };

  useEffect(() => {
    if (credentialStatusRefreshToken === 0) {
      return;
    }

    let isCurrent = true;
    refreshOpenRouterCredentialState({
      freeOnly,
      setHasOpenRouterKey,
      setOpenRouterModels,
      setLoadingOpenRouter,
      shouldApply: () => isCurrent,
      logContext: 'Autonomous settings',
    });
    return () => {
      isCurrent = false;
    };
  }, [credentialStatusRefreshToken]);

  // Refetch models when free-only toggle changes
  useEffect(() => {
    if (hasOpenRouterKey && isLoadedFromStorage) {
      fetchOpenRouterModels(freeOnly);
    }
  }, [freeOnly]);

  // Load critique prompt settings
  useEffect(() => {
    // Load custom prompt from localStorage
    const savedPrompt = localStorage.getItem('autonomous_critique_custom_prompt');
    if (savedPrompt) {
      setCustomCritiquePrompt(savedPrompt);
    }
    
    // Fetch default prompt from backend
    const fetchDefaultPrompt = async () => {
      try {
        const response = await autonomousAPI.getDefaultCritiquePrompt();
        if (response.prompt) {
          setDefaultCritiquePrompt(response.prompt);
          // If no custom prompt saved, use default
          if (!savedPrompt) {
            setCustomCritiquePrompt(response.prompt);
          }
        }
      } catch (err) {
        console.error('Failed to fetch default critique prompt:', err);
        // Fallback default prompt
        const fallback = `You are an expert academic reviewer providing an honest, thorough critique of a research paper.

Evaluate this paper and provide:
1. NOVELTY (1-10): How original and innovative is this work?
2. CORRECTNESS (1-10): How mathematically/logically sound is the content?
3. IMPACT ON RELATED FIELD (1-10): How significant could this contribution be?

For each category, provide the numeric rating (1-10) and detailed feedback explaining your assessment.

Be honest and constructive. Identify both strengths and weaknesses.`;
        setDefaultCritiquePrompt(fallback);
        if (!savedPrompt) {
          setCustomCritiquePrompt(fallback);
        }
      }
    };
    fetchDefaultPrompt();
  }, []);

  const fetchProvidersForModel = async (modelId) => {
    if (!modelId) return null;

    const cachedProviderData = modelProviders[modelId];
    if (hasEndpointMetadata(cachedProviderData)) {
      return cachedProviderData;
    }

    try {
      const result = await openRouterAPI.getProviders(modelId);
      const providerData = {
        providers: result.providers || [],
        endpoints: result.endpoints || [],
      };
      setModelProviders(prev => ({ ...prev, [modelId]: providerData }));
      return providerData;
    } catch (err) {
      console.error(`Failed to fetch providers for ${modelId}:`, err);
      return cachedProviderData || null;
    }
  };

  const getAutoSettingsForModel = async (modelId, selectedProvider = null) => {
    const model = findOpenRouterModel(openRouterModels, modelId);
    if (!model) {
      console.debug('[AutonomousAutoFill] model not in loaded list, skipping auto-fill', { modelId });
      return null;
    }

    const providerData = await fetchProvidersForModel(modelId);
    const autoSettings = computeOpenRouterAutoSettings(model, providerData, selectedProvider);
    if (autoSettings) {
      console.debug('[AutonomousAutoFill] computed auto-settings', {
        modelId,
        selectedProvider,
        source: autoSettings.source,
        contextWindow: autoSettings.contextWindow,
        maxOutputTokens: autoSettings.maxOutputTokens,
        warnings: autoSettings.warnings,
      });
      if (autoSettings.warnings && autoSettings.warnings.length > 0) {
        console.warn('[AutonomousAutoFill] auto-settings fallback used:', autoSettings.warnings);
      }
    }
    return autoSettings;
  };

  const getCloudAccessAutoSettingsForModel = (provider, modelId) => {
    const model = cloudProviders.modelsFor(provider).find((item) => item.id === modelId);
    if (!model) {
      console.debug('[AutonomousOAuthAutoFill] model not in loaded list, skipping auto-fill', { provider, modelId });
      return null;
    }
    const autoSettings = computeCloudProviderAutoSettings(provider, model);
    if (autoSettings.warnings.length > 0) {
      console.warn('[AutonomousOAuthAutoFill] auto-settings fallback used:', autoSettings.warnings);
    }
    return autoSettings;
  };

  const markProfileAsCustom = () => {
    if (selectedProfile) {
      setSelectedProfile('');
    }
    if (profileApplyError) {
      setProfileApplyError('');
    }
  };

  const handleChange = (field, value) => {
    const numericFields = [
      'validator_context_window', 'writer_context_window',
      'high_param_context_window', 'critique_submitter_context_window', 'assistant_context_window',
      'validator_max_tokens', 'writer_max_tokens',
      'high_param_max_tokens', 'critique_submitter_max_tokens', 'assistant_max_tokens'
    ];

    let newValue = value;
    if (numericFields.includes(field)) {
      // For numeric fields, just store the raw value without parsing
      // This allows typing multi-digit numbers without losing focus
      newValue = value;
    }
    
    const newConfig = { ...localConfig, [field]: newValue };
    markProfileAsCustom();
    setLocalConfig(newConfig);
    localConfigRef.current = newConfig;
    
    // CRITICAL FIX: Don't propagate numeric field changes to parent on every keystroke
    // This prevents re-renders that cause input focus loss
    if (!numericFields.includes(field)) {
      onConfigChange({
        ...newConfig,
        num_submitters: numSubmitters,
        submitter_configs: submitterConfigs.slice(0, numSubmitters),
      });
    }
  };

  // Handler for when user finishes editing a numeric field (blur event)
  const handleNumericBlur = (field, value) => {
    const numericFields = [
      'validator_context_window', 'writer_context_window',
      'high_param_context_window', 'critique_submitter_context_window', 'assistant_context_window',
      'validator_max_tokens', 'writer_max_tokens',
      'high_param_max_tokens', 'critique_submitter_max_tokens', 'assistant_max_tokens'
    ];
    
    if (numericFields.includes(field)) {
      const parsed = parseInt(value, 10);
      const finalValue = isNaN(parsed) ? '' : parsed;
      
      const newConfig = { ...localConfig, [field]: finalValue };
      markProfileAsCustom();
      setLocalConfig(newConfig);
      localConfigRef.current = newConfig;
      onConfigChange({
        ...newConfig,
        num_submitters: numSubmitters,
        submitter_configs: submitterConfigs.slice(0, numSubmitters),
      });
    }
  };

  // Handle provider change for a role.
  const handleProviderChange = (rolePrefix, provider) => {
    if (localConfig[`${rolePrefix}_provider`] === provider) {
      return;
    }
    const updates = {
      [`${rolePrefix}_provider`]: provider,
      [`${rolePrefix}_model`]: '',
      [`${rolePrefix}_openrouter_provider`]: null,
      [`${rolePrefix}_openrouter_reasoning_effort`]: DEFAULT_OPENROUTER_REASONING_EFFORT,
      [`${rolePrefix}_lm_studio_fallback`]: null,
    };
    const newConfig = { ...localConfig, ...updates };
    markProfileAsCustom();
    setLocalConfig(newConfig);
    localConfigRef.current = newConfig;
    onConfigChange({
      ...newConfig,
      num_submitters: numSubmitters,
      submitter_configs: submitterConfigs.slice(0, numSubmitters),
    });
  };

  // Handle model change with provider fetching for OpenRouter
  const handleModelChange = async (rolePrefix, modelId) => {
    const newConfig = {
      ...localConfig,
      [`${rolePrefix}_model`]: modelId,
      [`${rolePrefix}_openrouter_provider`]: null,
      [`${rolePrefix}_openrouter_reasoning_effort`]: DEFAULT_OPENROUTER_REASONING_EFFORT,
    };
    markProfileAsCustom();
    setLocalConfig(newConfig);
    localConfigRef.current = newConfig;
    onConfigChange({
      ...newConfig,
      num_submitters: numSubmitters,
      submitter_configs: submitterConfigs.slice(0, numSubmitters),
    });

    const provider = localConfig[`${rolePrefix}_provider`];
    if (!modelId || !(provider === 'openrouter' || isCloudAccessProvider(provider))) {
      return;
    }

    const autoSettings = provider === 'openrouter'
      ? await getAutoSettingsForModel(modelId, null)
      : getCloudAccessAutoSettingsForModel(provider, modelId);
    if (!autoSettings) {
      return;
    }

    const currentLocalConfig = localConfigRef.current;
    if (
      currentLocalConfig[`${rolePrefix}_model`] !== modelId
      || currentLocalConfig[`${rolePrefix}_provider`] !== provider
      || currentLocalConfig[`${rolePrefix}_openrouter_provider`] !== null
    ) {
      return;
    }
    const autofilledConfig = {
      ...currentLocalConfig,
      ...(autoSettings.contextWindowKnown ? { [`${rolePrefix}_context_window`]: autoSettings.contextWindow } : {}),
      ...(autoSettings.outputCapKnown ? { [`${rolePrefix}_max_tokens`]: autoSettings.maxOutputTokens } : {}),
    };
    setLocalConfig(autofilledConfig);
    localConfigRef.current = autofilledConfig;
    const currentCount = numSubmittersRef.current;
    onConfigChange({
      ...autofilledConfig,
      num_submitters: currentCount,
      submitter_configs: submitterConfigsRef.current.slice(0, currentCount),
    });
  };

  const handleOpenRouterProviderChange = async (rolePrefix, providerName) => {
    const newConfig = {
      ...localConfig,
      [`${rolePrefix}_openrouter_provider`]: providerName,
    };
    markProfileAsCustom();
    setLocalConfig(newConfig);
    localConfigRef.current = newConfig;
    onConfigChange({
      ...newConfig,
      num_submitters: numSubmitters,
      submitter_configs: submitterConfigs.slice(0, numSubmitters),
    });

    const modelId = newConfig[`${rolePrefix}_model`];
    if (newConfig[`${rolePrefix}_provider`] !== 'openrouter' || !modelId) {
      return;
    }

    const autoSettings = await getAutoSettingsForModel(modelId, providerName);
    if (!autoSettings) {
      return;
    }

    const currentLocalConfig = localConfigRef.current;
    if (
      currentLocalConfig[`${rolePrefix}_model`] !== modelId
      || currentLocalConfig[`${rolePrefix}_provider`] !== 'openrouter'
      || currentLocalConfig[`${rolePrefix}_openrouter_provider`] !== providerName
    ) {
      return;
    }
    const autofilledConfig = {
      ...currentLocalConfig,
      ...(autoSettings.contextWindowKnown ? { [`${rolePrefix}_context_window`]: autoSettings.contextWindow } : {}),
      ...(autoSettings.outputCapKnown ? { [`${rolePrefix}_max_tokens`]: autoSettings.maxOutputTokens } : {}),
    };
    setLocalConfig(autofilledConfig);
    localConfigRef.current = autofilledConfig;
    const currentCount = numSubmittersRef.current;
    onConfigChange({
      ...autofilledConfig,
      num_submitters: currentCount,
      submitter_configs: submitterConfigsRef.current.slice(0, currentCount),
    });
  };

  // Handle number of submitters change
  const handleNumSubmittersChange = (newCount) => {
    const count = Math.max(1, Math.min(10, parseInt(newCount, 10) || 1));
    markProfileAsCustom();
    setNumSubmitters(count);
    
    // Expand or contract submitter configs
    const newConfigs = [...submitterConfigs];
    while (newConfigs.length < count) {
      const template = submitterConfigs[0];
      newConfigs.push({
        submitterId: newConfigs.length + 1,
        provider: template?.provider || '',
        modelId: template?.modelId || '',
        openrouterProvider: template?.openrouterProvider ?? null,
        openrouterReasoningEffort: template?.openrouterReasoningEffort,
        lmStudioFallbackId: template?.lmStudioFallbackId ?? null,
        contextWindow: template?.contextWindow,
        maxOutputTokens: template?.maxOutputTokens,
        superchargeEnabled: Boolean(template?.superchargeEnabled),
        superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(template?.superchargeAcceptanceDepth),
        temperature: normalizeRoleTemperature(template?.temperature),
        maxCallSeconds: normalizeRoleMaxCallSeconds(template?.maxCallSeconds),
      });
    }
    const slicedConfigs = newConfigs.slice(0, count);
    setSubmitterConfigs(slicedConfigs);
    numSubmittersRef.current = count;
    submitterConfigsRef.current = slicedConfigs;
    const nextLocalConfig = { ...localConfigRef.current, num_submitters: count };
    setLocalConfig(nextLocalConfig);
    localConfigRef.current = nextLocalConfig;
    onConfigChange({ ...nextLocalConfig, submitter_configs: slicedConfigs });
  };

  // Handle per-submitter config change
  const handleSubmitterConfigChange = (index, field, value) => {
    const newConfigs = [...submitterConfigs];
    const numericFields = ['contextWindow', 'maxOutputTokens'];
    let newValue = value;
    
    if (numericFields.includes(field)) {
      // Store raw value without parsing to allow multi-digit input
      newValue = value;
    }
    
    // Handle provider change - reset model fields
    if (field === 'provider') {
      newConfigs[index] = {
        ...newConfigs[index],
        provider: newValue,
        modelId: '',
        openrouterProvider: null,
        openrouterReasoningEffort: DEFAULT_OPENROUTER_REASONING_EFFORT,
        lmStudioFallbackId: null
      };
    } else {
      newConfigs[index] = {
        ...newConfigs[index],
        [field]: newValue
      };
    }

    markProfileAsCustom();
    setSubmitterConfigs(newConfigs);
    
    // CRITICAL FIX: Don't propagate numeric field changes on every keystroke
    if (!numericFields.includes(field)) {
      onConfigChange({
        ...localConfig,
        num_submitters: numSubmitters,
        submitter_configs: newConfigs.slice(0, numSubmitters),
      });
    }
  };

  const handleSubmitterModelChange = async (index, modelId) => {
    const newConfigs = [...submitterConfigs];
    newConfigs[index] = {
      ...newConfigs[index],
      modelId,
      openrouterProvider: null,
      openrouterReasoningEffort: DEFAULT_OPENROUTER_REASONING_EFFORT,
    };

    markProfileAsCustom();
    setSubmitterConfigs(newConfigs);
    submitterConfigsRef.current = newConfigs;
    onConfigChange({
      ...localConfig,
      num_submitters: numSubmitters,
      submitter_configs: newConfigs.slice(0, numSubmitters),
    });

    if (!modelId || !(newConfigs[index].provider === 'openrouter' || isCloudAccessProvider(newConfigs[index].provider))) {
      return;
    }

    const autoSettings = newConfigs[index].provider === 'openrouter'
      ? await getAutoSettingsForModel(modelId, null)
      : getCloudAccessAutoSettingsForModel(newConfigs[index].provider, modelId);
    if (!autoSettings) {
      return;
    }

    const currentConfigs = submitterConfigsRef.current;
    const currentCount = numSubmittersRef.current;
    const currentTarget = currentConfigs[index];
    if (
      index >= currentCount
      || !currentTarget
      || currentTarget.modelId !== modelId
      || currentTarget.provider !== newConfigs[index].provider
      || currentTarget.openrouterProvider !== null
    ) {
      return;
    }
    const autofilledConfigs = [...currentConfigs];
    autofilledConfigs[index] = {
      ...currentConfigs[index],
      ...(autoSettings.contextWindowKnown ? { contextWindow: autoSettings.contextWindow } : {}),
      ...(autoSettings.outputCapKnown ? { maxOutputTokens: autoSettings.maxOutputTokens } : {}),
    };

    setSubmitterConfigs(autofilledConfigs);
    submitterConfigsRef.current = autofilledConfigs;
    onConfigChange({
      ...localConfigRef.current,
      num_submitters: currentCount,
      submitter_configs: autofilledConfigs.slice(0, currentCount),
    });
  };

  const handleSubmitterOpenRouterProviderChange = async (index, providerName) => {
    const newConfigs = [...submitterConfigs];
    newConfigs[index] = {
      ...newConfigs[index],
      openrouterProvider: providerName,
    };

    markProfileAsCustom();
    setSubmitterConfigs(newConfigs);
    submitterConfigsRef.current = newConfigs;
    onConfigChange({
      ...localConfig,
      num_submitters: numSubmitters,
      submitter_configs: newConfigs.slice(0, numSubmitters),
    });

    const modelId = newConfigs[index].modelId;
    if (newConfigs[index].provider !== 'openrouter' || !modelId) {
      return;
    }

    const autoSettings = await getAutoSettingsForModel(modelId, providerName);
    if (!autoSettings) {
      return;
    }

    const currentConfigs = submitterConfigsRef.current;
    const currentCount = numSubmittersRef.current;
    const currentTarget = currentConfigs[index];
    if (
      index >= currentCount
      || !currentTarget
      || currentTarget.modelId !== modelId
      || currentTarget.provider !== 'openrouter'
      || currentTarget.openrouterProvider !== providerName
    ) {
      return;
    }
    const autofilledConfigs = [...currentConfigs];
    autofilledConfigs[index] = {
      ...currentConfigs[index],
      ...(autoSettings.contextWindowKnown ? { contextWindow: autoSettings.contextWindow } : {}),
      ...(autoSettings.outputCapKnown ? { maxOutputTokens: autoSettings.maxOutputTokens } : {}),
    };

    setSubmitterConfigs(autofilledConfigs);
    submitterConfigsRef.current = autofilledConfigs;
    onConfigChange({
      ...localConfigRef.current,
      num_submitters: currentCount,
      submitter_configs: autofilledConfigs.slice(0, currentCount),
    });
  };

  // Handler for when user finishes editing a submitter numeric field
  const handleSubmitterNumericBlur = (index, field, value) => {
    const numericFields = ['contextWindow', 'maxOutputTokens'];
    
    if (numericFields.includes(field)) {
      const parsed = parseInt(value, 10);
      const finalValue = isNaN(parsed) ? '' : parsed;
      
      const newConfigs = [...submitterConfigs];
      newConfigs[index] = {
        ...newConfigs[index],
        [field]: finalValue
      };
      
      markProfileAsCustom();
      setSubmitterConfigs(newConfigs);
      onConfigChange({
        ...localConfig,
        num_submitters: numSubmitters,
        submitter_configs: newConfigs.slice(0, numSubmitters),
      });
    }
  };

  // Copy submitter 1 settings to all others
  const copyMainToAll = () => {
    if (submitterConfigs.length > 0) {
      const main = submitterConfigs[0];
      const newConfigs = submitterConfigs.map((cfg, idx) => ({
        ...cfg,
        provider: main.provider,
        modelId: main.modelId,
        openrouterProvider: main.openrouterProvider,
        openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(main.openrouterReasoningEffort, main.provider),
        lmStudioFallbackId: main.lmStudioFallbackId,
        contextWindow: main.contextWindow,
        maxOutputTokens: main.maxOutputTokens,
        superchargeEnabled: Boolean(main.superchargeEnabled),
        superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(main.superchargeAcceptanceDepth),
        temperature: normalizeRoleTemperature(main.temperature),
        maxCallSeconds: normalizeRoleMaxCallSeconds(main.maxCallSeconds),
      }));
      markProfileAsCustom();
      setSubmitterConfigs(newConfigs);
      onConfigChange({
        ...localConfig,
        num_submitters: numSubmitters,
        submitter_configs: newConfigs.slice(0, numSubmitters),
      });
    }
  };

  // Critique prompt handlers
  const handleSaveCritiquePrompt = () => {
    localStorage.setItem('autonomous_critique_custom_prompt', customCritiquePrompt);
    setCritiquePromptSaved(true);
    setTimeout(() => setCritiquePromptSaved(false), 2000);
  };
  
  const handleSaveProofSettings = async () => {
    const parsedTimeout = parseInt(proofSettingsTimeout, 10);
    const timeout = Number.isFinite(parsedTimeout) ? parsedTimeout : 2000;
    const parsedLspIdleTimeout = parseInt(proofSettingsLspIdleTimeout, 10);
    const lspIdleTimeout = Number.isFinite(parsedLspIdleTimeout) ? parsedLspIdleTimeout : 600;
    const parsedMaxParallelCandidates = parseInt(proofSettingsMaxParallelCandidates, 10);
    const maxParallelCandidates = Number.isFinite(parsedMaxParallelCandidates)
      ? Math.max(0, parsedMaxParallelCandidates)
      : 6;
    const parsedSmtTimeout = parseInt(proofSettingsSmtTimeout, 10);
    const smtTimeout = Number.isFinite(parsedSmtTimeout) ? parsedSmtTimeout : 300;

    try {
      setSavingProofSettings(true);
      setProofSettingsMessage('');
      const latestProofStatus = await autonomousAPI.getProofStatus().catch(() => null);
      const leanEnabled = latestProofStatus
        ? Boolean(latestProofStatus.lean4_user_enabled ?? latestProofStatus.lean4_enabled)
        : proofSettingsEnabled;
      // During a run only Concurrent Proof Attempts may change: every other
      // field is sent back exactly as the backend currently holds it.
      const runningStatus = isRunning ? (latestProofStatus || proofStatus) : null;
      if (isRunning && !runningStatus) {
        throw new Error('current proof settings could not be loaded');
      }
      const status = await autonomousAPI.updateProofSettings(runningStatus
        ? buildProofSettingsPayload(runningStatus, { max_parallel_candidates: maxParallelCandidates })
        : {
          enabled: leanEnabled,
          timeout,
          lean4_lsp_enabled: proofSettingsLspEnabled,
          lean4_lsp_idle_timeout: lspIdleTimeout,
          max_parallel_candidates: maxParallelCandidates,
          smt_enabled: proofSettingsSmtEnabled,
          smt_timeout: smtTimeout,
        });
      setProofStatus(status);
      publishProofSettings(status);
      setProofSettingsEnabled(Boolean(status.lean4_user_enabled ?? status.lean4_enabled));
      setProofSettingsTimeout(String(status.lean4_proof_timeout ?? timeout));
      setProofSettingsLspEnabled(Boolean(status.lean4_lsp_enabled));
      setProofSettingsLspIdleTimeout(String(status.lean4_lsp_idle_timeout ?? lspIdleTimeout));
      setProofSettingsMaxParallelCandidates(String(status.proof_max_parallel_candidates ?? maxParallelCandidates));
      setProofSettingsSmtEnabled(Boolean(status.smt_enabled));
      setProofSettingsSmtTimeout(String(status.smt_timeout ?? smtTimeout));
      setProofSettingsMessage('Lean 4 / SMT proof settings saved.');
    } catch (err) {
      setProofSettingsMessage(`Failed to save Lean 4 / SMT proof settings: ${err.message}`);
    } finally {
      setSavingProofSettings(false);
    }
  };

  const handleRestoreCritiquePrompt = () => {
    localStorage.removeItem('autonomous_critique_custom_prompt');
    setCustomCritiquePrompt(defaultCritiquePrompt);
    setCritiquePromptSaved(false);
  };

  const isUsingCustomCritiquePrompt = customCritiquePrompt && customCritiquePrompt !== defaultCritiquePrompt;

  // Apply a profile (recommended or user-saved)
  const applyProfile = async (profileKey) => {
    try {
      setProfileApplyError('');
      const { profile, settings, config: nextConfig } = await applyAutonomousProfileSelection(profileKey, userProfiles);
      const isRecommended = profileKey.startsWith('recommended_');

      console.log(`Applying profile: ${profile.name} (${isRecommended ? 'recommended' : 'user'})`);

      setNumSubmitters(settings.numSubmitters);
      setSubmitterConfigs(settings.submitterConfigs);
      setLocalConfig(settings.localConfig);
      setFreeOnly(settings.freeOnly);
      setFreeModelLooping(settings.freeModelLooping);
      setFreeModelAutoSelector(settings.freeModelAutoSelector);
      setTier3Enabled(settings.tier3Enabled);
      setModelProviders(settings.modelProviders || {});
      setSelectedProfile(settings.selectedProfile);
      onConfigChange(nextConfig);
    } catch (err) {
      console.error(err.message || 'Failed to apply profile:', err);
      setProfileApplyError(err.message || 'Failed to apply profile.');
    }
  };

  // Save current settings as a new profile
  const saveCurrentAsProfile = () => {
    if (!newProfileName.trim()) {
      alert('Please enter a profile name');
      return;
    }

    const profileKey = `user_${Date.now()}`;
    const newProfile = {
      name: newProfileName.trim(),
      proof_competition: normalizeProofCompetition(localConfig.proof_competition),
      numSubmitters,
      submitters: submitterConfigs.slice(0, numSubmitters).map(cfg => ({
        modelId: cfg.modelId,
        provider: cfg.provider,
        openrouterProvider: cfg.openrouterProvider,
        openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(cfg.openrouterReasoningEffort, cfg.provider),
        lmStudioFallbackId: cfg.lmStudioFallbackId,
        contextWindow: cfg.contextWindow,
        maxOutputTokens: cfg.maxOutputTokens,
        superchargeEnabled: Boolean(cfg.superchargeEnabled),
        superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(cfg.superchargeAcceptanceDepth),
        temperature: normalizeRoleTemperature(cfg.temperature),
        maxCallSeconds: normalizeRoleMaxCallSeconds(cfg.maxCallSeconds),
      })),
      validator: {
        modelId: localConfig.validator_model,
        provider: localConfig.validator_provider,
        openrouterProvider: localConfig.validator_openrouter_provider,
        openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(localConfig.validator_openrouter_reasoning_effort, localConfig.validator_provider),
        lmStudioFallbackId: localConfig.validator_lm_studio_fallback,
        contextWindow: localConfig.validator_context_window,
        maxOutputTokens: localConfig.validator_max_tokens,
        superchargeEnabled: Boolean(localConfig.validator_supercharge_enabled),
        superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(localConfig.validator_supercharge_acceptance_depth),
        temperature: normalizeRoleTemperature(localConfig.validator_temperature),
        maxCallSeconds: normalizeRoleMaxCallSeconds(localConfig.validator_max_call_seconds),
      },
      assistant: {
        modelId: localConfig.assistant_model,
        provider: localConfig.assistant_provider,
        openrouterProvider: localConfig.assistant_openrouter_provider,
        openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(localConfig.assistant_openrouter_reasoning_effort, localConfig.assistant_provider),
        lmStudioFallbackId: localConfig.assistant_lm_studio_fallback,
        contextWindow: localConfig.assistant_context_window,
        maxOutputTokens: localConfig.assistant_max_tokens,
        superchargeEnabled: Boolean(localConfig.assistant_supercharge_enabled),
        superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(localConfig.assistant_supercharge_acceptance_depth),
        temperature: normalizeRoleTemperature(localConfig.assistant_temperature),
        maxCallSeconds: normalizeRoleMaxCallSeconds(localConfig.assistant_max_call_seconds),
      },
      writer: {
        modelId: localConfig.writer_model,
        provider: localConfig.writer_provider,
        openrouterProvider: localConfig.writer_openrouter_provider,
        openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(localConfig.writer_openrouter_reasoning_effort, localConfig.writer_provider),
        lmStudioFallbackId: localConfig.writer_lm_studio_fallback,
        contextWindow: localConfig.writer_context_window,
        maxOutputTokens: localConfig.writer_max_tokens,
        superchargeEnabled: Boolean(localConfig.writer_supercharge_enabled),
        superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(localConfig.writer_supercharge_acceptance_depth),
        temperature: normalizeRoleTemperature(localConfig.writer_temperature),
        maxCallSeconds: normalizeRoleMaxCallSeconds(localConfig.writer_max_call_seconds),
      },
      highParam: {
        modelId: localConfig.high_param_model,
        provider: localConfig.high_param_provider,
        openrouterProvider: localConfig.high_param_openrouter_provider,
        openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(localConfig.high_param_openrouter_reasoning_effort, localConfig.high_param_provider),
        lmStudioFallbackId: localConfig.high_param_lm_studio_fallback,
        contextWindow: localConfig.high_param_context_window,
        maxOutputTokens: localConfig.high_param_max_tokens,
        superchargeEnabled: Boolean(localConfig.high_param_supercharge_enabled),
        superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(localConfig.high_param_supercharge_acceptance_depth),
        temperature: normalizeRoleTemperature(localConfig.high_param_temperature),
        maxCallSeconds: normalizeRoleMaxCallSeconds(localConfig.high_param_max_call_seconds),
      }
    };

    const updatedProfiles = { ...userProfiles, [profileKey]: newProfile };
    const persistedProfiles = persistAutonomousProfiles(updatedProfiles);
    setUserProfiles(persistedProfiles);
    setSelectedProfile(profileKey);
    setProfileApplyError('');
    setShowSaveDialog(false);
    setNewProfileName('');
  };

  // Delete a user profile
  const deleteProfile = (profileKey) => {
    if (!profileKey.startsWith('user_')) {
      alert('Cannot delete recommended profiles');
      return;
    }

    // Safety check for profile existence
    const profileToDelete = userProfiles[profileKey];
    if (!profileToDelete) {
      console.error(`Profile ${profileKey} not found`);
      return;
    }

    if (!confirm(`Delete profile "${profileToDelete.name}"?`)) {
      return;
    }

    const updatedProfiles = { ...userProfiles };
    delete updatedProfiles[profileKey];
    const persistedProfiles = persistAutonomousProfiles(updatedProfiles);
    setUserProfiles(persistedProfiles);
    
    if (selectedProfile === profileKey) {
      setSelectedProfile('');
      setProfileApplyError('');
    }
  };

  const getAutonomousRawSettings = () => ({
    numSubmitters,
    submitterConfigs: submitterConfigs.slice(0, numSubmitters),
    localConfig,
    freeOnly,
    freeModelLooping,
    freeModelAutoSelector,
    allowMathematicalProofs: config?.allow_mathematical_proofs ?? false,
    allowResearchPapers: config?.allow_research_papers ?? true,
    tier3Enabled,
    creativityEmphasisBoostEnabled: config?.creativity_emphasis_boost_enabled ?? false,
    modelProviders,
    selectedProfile,
  });

  const applyAutonomousRawSettings = (rawSettings, { updateRawText = true } = {}) => {
    const nextSettings = persistAutonomousSettings({
      numSubmitters: rawSettings.numSubmitters,
      submitterConfigs: rawSettings.submitterConfigs,
      localConfig: rawSettings.localConfig,
      freeOnly: rawSettings.freeOnly,
      freeModelLooping: rawSettings.freeModelLooping,
      freeModelAutoSelector: rawSettings.freeModelAutoSelector,
      allowMathematicalProofs: rawSettings.allowMathematicalProofs,
      allowResearchPapers: rawSettings.allowResearchPapers,
      tier3Enabled: rawSettings.tier3Enabled,
      creativityEmphasisBoostEnabled: rawSettings.creativityEmphasisBoostEnabled,
      modelProviders: rawSettings.modelProviders,
      selectedProfile: rawSettings.selectedProfile,
    });

    setNumSubmitters(nextSettings.numSubmitters);
    setSubmitterConfigs(nextSettings.submitterConfigs);
    setLocalConfig(nextSettings.localConfig);
    setFreeOnly(nextSettings.freeOnly);
    setFreeModelLooping(nextSettings.freeModelLooping);
    setFreeModelAutoSelector(nextSettings.freeModelAutoSelector);
    setTier3Enabled(nextSettings.tier3Enabled);
    setModelProviders(nextSettings.modelProviders || {});
    setSelectedProfile(nextSettings.selectedProfile || '');
    setProfileApplyError('');
    openRouterAPI
      .setFreeModelSettings(nextSettings.freeModelLooping, nextSettings.freeModelAutoSelector)
      .catch(() => {});
    onConfigChange(settingsToAutonomousConfig(nextSettings));

    if (updateRawText) {
      setRawSettingsText(formatRawSettings(nextSettings));
    }
  };

  const handleRawEditToggle = (checked) => {
    if (checked) {
      const currentSettings = getAutonomousRawSettings();
      setGuiSettingsBeforeRaw(currentSettings);
      setRawSettingsText(formatRawSettings(currentSettings));
      setRawSettingsMessage('');
      setEditRawSettings(true);
      return;
    }

    if (!confirm(RAW_VIEW_EXIT_WARNING)) {
      return;
    }

    if (guiSettingsBeforeRaw) {
      applyAutonomousRawSettings(guiSettingsBeforeRaw, { updateRawText: false });
    }
    setRawSettingsMessage('');
    setEditRawSettings(false);
  };

  const saveRawSettings = () => {
    try {
      const parsed = JSON.parse(rawSettingsText);
      applyAutonomousRawSettings(parsed);
      setRawSettingsMessage('Saved raw settings.');
    } catch (error) {
      setRawSettingsMessage(`Invalid JSON: ${error.message}`);
    }
  };

  return (
    <div className="autonomous-settings-layout">
      <HighlightedModelsSidebar />

      {/* Main Content Area */}
      <div className="autonomous-settings" ref={settingsRootRef}>
      {settingsIssues?.errors?.length > 0 && (
        <div className="settings-issues-banner" role="alert">
          <strong>Autonomous Research could not start. Fix the roles marked in red:</strong>
          <ul>
            {settingsIssues.errors.map((message) => <li key={message}>{message}</li>)}
          </ul>
        </div>
      )}
      {/* Profile Selection Section */}
      <div className="settings-group" style={{ marginBottom: '1.5rem' }}>
        <h4>Profile Selection</h4>
        <p className="settings-info">
          Load one of the preselected example profiles as a starting point, or create your own custom profile. Expect MOTO to run for at least 3 or more hours before seeing the first completed stage 2 paper. MOTO does a lot of research seeking novel discoveries before writing.
        </p>
        
        <div className="settings-row">
          <label>Select Profile</label>
          <select
            value={selectedProfile}
            onChange={(e) => {
              const value = e.target.value;
              if (!value) {
                setSelectedProfile('');
                setProfileApplyError('');
                return;
              }
              applyProfile(value);
            }}
            disabled={isRunning}
          >
            <option value="">-- Custom Settings --</option>
            <optgroup label="Recommended Profiles">
              {RECOMMENDED_PROFILE_KEYS
                .filter(key => RECOMMENDED_PROFILES[key])
                .map(key => (
                  <option key={key} value={key}>
                    {RECOMMENDED_PROFILES[key].name}
                  </option>
                ))}
            </optgroup>
            {Object.keys(userProfiles).length > 0 && (
              <optgroup label="My Profiles">
                {Object.keys(userProfiles)
                  .sort((a, b) => userProfiles[a].name.localeCompare(userProfiles[b].name))
                  .map(key => (
                    <option key={key} value={key}>
                      {userProfiles[key].name}
                    </option>
                  ))}
              </optgroup>
            )}
          </select>
          {profileApplyError && (
            <div className="settings-error" role="alert">
              {profileApplyError}
            </div>
          )}
          
          <button
            className="secondary ml-05"
            onClick={() => setShowSaveDialog(true)}
            disabled={isRunning}
            title="Save current settings as a profile"
          >
            Save as Profile
          </button>
          
          {selectedProfile && selectedProfile.startsWith('user_') && (
            <button
              className="secondary"
              onClick={() => deleteProfile(selectedProfile)}
              disabled={isRunning}
              style={{ marginLeft: '0.5rem', backgroundColor: '#e74c3c' }}
              title="Delete this profile"
            >
              Delete Profile
            </button>
          )}
        </div>
      </div>

      {/* Save Profile Dialog */}
      {showSaveDialog && (
        <div className="inline-modal-overlay">
          <div className="inline-modal-content">
            <h3 style={{ marginTop: 0 }}>Save Profile</h3>
            <p className="label--muted">
              Enter a name for this profile. Current settings will be saved.
            </p>
            <input
              type="text"
              value={newProfileName}
              onChange={(e) => setNewProfileName(e.target.value)}
              placeholder="Profile name..."
              className="input-dark"
              onKeyPress={(e) => {
                if (e.key === 'Enter') {
                  saveCurrentAsProfile();
                }
              }}
              autoFocus
            />
            <div style={{ display: 'flex', gap: '0.5rem', justifyContent: 'flex-end' }}>
              <button
                className="secondary"
                onClick={() => {
                  setShowSaveDialog(false);
                  setNewProfileName('');
                }}
              >
                Cancel
              </button>
              <button
                className="btn-success-sm"
                onClick={saveCurrentAsProfile}
              >
                Save Profile
              </button>
            </div>
          </div>
        </div>
      )}

      {/* OpenRouter Status Banner */}
      {!hasOpenRouterKey && (
        <div className="openrouter-banner openrouter-banner--orange">
          <p className="openrouter-banner__text">
            <strong>💡 OpenRouter Available:</strong> Set your OpenRouter API key in the header to enable cloud model selection for any role.
          </p>
        </div>
      )}
      <CloudProviderModelErrors modelErrors={cloudProviders.modelErrors} />

      {/* Show only free models + model refresh controls — grouped at top */}
      <div className="model-refresh-controls">
        {lmStudioEnabled && (
          <button 
            className="secondary"
            onClick={async () => {
              try {
                const freshModels = await api.getModels();
                setLmStudioModels(freshModels.models || freshModels || []);
              } catch (err) {
                console.error('Failed to refresh LM Studio models:', err);
              }
            }}
            disabled={isRunning}
          >
            Refresh LM Studio Models
          </button>
        )}
        {hasOpenRouterKey && (
          <>
            <button 
              className="secondary"
              onClick={() => fetchOpenRouterModels(freeOnly)}
              disabled={isRunning || loadingOpenRouter}
            >
              {loadingOpenRouter ? 'Loading...' : 'Refresh OpenRouter Models'}
            </button>
            <button
              className="secondary"
              onClick={() => window.open('https://openrouter.ai/models', '_blank', 'noopener,noreferrer')}
              title="Browse all available OpenRouter models"
            >
              🔗 OpenRouter Model List
            </button>
            <OpenRouterFreeModelsControl
              checked={freeOnly}
              disabled={isRunning}
              onChange={setFreeOnly}
            />
          </>
        )}
        {developerModeEnabled && (
          <>
          {hasOpenRouterKey && <span className="model-refresh-controls__divider" aria-hidden="true" />}
          <label
            className="settings-checkbox-label model-refresh-controls__toggle"
            style={{ cursor: isRunning ? 'not-allowed' : 'pointer' }}
          >
            <input
              type="checkbox"
              checked={editRawSettings}
              onChange={(e) => handleRawEditToggle(e.target.checked)}
              disabled={isRunning}
            />
            Edit Raw
          </label>
          </>
        )}
      </div>

      {editRawSettings ? (
        <RawSettingsEditor
          value={rawSettingsText}
          onChange={setRawSettingsText}
          onSave={saveRawSettings}
          message={rawSettingsMessage}
          disabled={isRunning}
        />
      ) : (
        <>
      {/* Brainstorm Submitters Section */}
      <div className="settings-group">
        <h4>Brainstorm Submitters (Tier 1 Aggregation)</h4>
        <p className="settings-info">
          Configure multiple parallel submitters for brainstorm exploration. Each submitter can use a different model or provider.
        </p>
        
        <div className="settings-row">
          <label title="Number of parallel brainstorm submitters (1-10)">
            Number of Submitters
          </label>
          <select
            aria-label="Number of Submitters"
            aria-describedby={submitterUsageId}
            value={numSubmitters}
            onChange={(e) => handleNumSubmittersChange(e.target.value)}
            disabled={isRunning}
          >
            {Array.from({ length: 10 }, (_, index) => index + 1).map(count => (
              <option key={count} value={count}>{count}</option>
            ))}
          </select>
          <UsageLevelBadge
            id={submitterUsageId}
            featureId="brainstorm.submitter_count"
            context={{ count: numSubmitters }}
          />
          {numSubmitters > 1 && (
            <button 
              className="copy-btn"
              onClick={copyMainToAll}
              disabled={isRunning}
              title="Copy Main Submitter settings to all others"
            >
              Copy Main to All
            </button>
          )}
        </div>

        {/* Per-submitter configuration */}
        {submitterConfigs.slice(0, numSubmitters).map((cfg, idx) => (
          (() => {
            const effectiveProvider = lmStudioEnabled ? cfg.provider : 'openrouter';
            const issueFields = issueFieldsByRole.get(`submitter_${idx + 1}`) || null;
            const limitsInvalid = Boolean(issueFields?.has('limits'));
            return (
          <div 
            key={cfg.submitterId}
            className={`submitter-config-section${effectiveProvider === 'openrouter' ? ' role-config-card--openrouter-orange' : ''}${issueFields ? ' role-config-card--invalid' : ''}`}
          >
            <h5 className={effectiveProvider === 'openrouter' ? 'card-title--orange' : ''}>
              <span className="role-title-with-badges">
                <span>{idx === 0 ? 'Submitter 1 (Main Submitter)' : `Submitter ${idx + 1}`}</span>
              </span>
              {effectiveProvider === 'openrouter' && <span className="provider-badge-inline">[OpenRouter]</span>}
            </h5>
            
            <AdvancedLast
              selector={(
                <ModelSelector
                  roleName={`Submitter ${idx + 1}`}
                  modelInvalid={Boolean(issueFields?.has('model'))}
                  provider={cfg.provider}
                  modelId={cfg.modelId}
                  openrouterProv={cfg.openrouterProvider}
                  openrouterReasoningEffort={cfg.openrouterReasoningEffort}
                  fallback={cfg.lmStudioFallbackId}
                  onProviderChange={(p) => handleSubmitterConfigChange(idx, 'provider', p)}
                  onModelChange={(m) => handleSubmitterModelChange(idx, m)}
                  onOpenrouterProviderChange={(p) => handleSubmitterOpenRouterProviderChange(idx, p)}
                  onOpenrouterReasoningEffortChange={(effort) => handleSubmitterConfigChange(idx, 'openrouterReasoningEffort', normalizeOpenRouterReasoningEffort(effort, cfg.provider))}
                  onFallbackChange={(f) => handleSubmitterConfigChange(idx, 'lmStudioFallbackId', f)}
                  temperature={cfg.temperature}
                  onTemperatureChange={(value) => handleSubmitterConfigChange(idx, 'temperature', value)}
                  maxCallSeconds={cfg.maxCallSeconds}
                  onMaxCallSecondsChange={(value) => handleSubmitterConfigChange(idx, 'maxCallSeconds', value)}
                  showDuplicateTemperatureNote={numSubmitters > 1}
                  temperatureVariant={submitterTemperatureVariants[idx] || 0}
                  lmStudioModels={lmStudioModels}
                  openRouterModels={openRouterModels}
                  cloudProviders={cloudProviders}
                  modelProviders={modelProviders}
                  hasOpenRouterKey={hasOpenRouterKey}
                  isRunning={isRunning}
                  lmStudioEnabled={lmStudioEnabled}
                />
              )}
            >

              <div className="settings-row">
                <label title="Context window for this submitter">Context Window</label>
                <input
                  type="number"
                  value={cfg.contextWindow}
                  onChange={(e) => handleSubmitterConfigChange(idx, 'contextWindow', e.target.value)}
                  onBlur={(e) => handleSubmitterNumericBlur(idx, 'contextWindow', e.target.value)}
                  disabled={isRunning}
                  className={limitsInvalid ? 'settings-field--invalid' : undefined}
                  aria-invalid={limitsInvalid || undefined}
                  min={4096}
                  max={50000000}
                  step={1024}
                />
                <TokenCountNote provider={cfg.provider} modelId={cfg.modelId} contextWindow={cfg.contextWindow} />
              </div>

              <div className="settings-row">
                <label title="Max output tokens for this submitter">Max Output Tokens</label>
                <input
                  type="number"
                  value={cfg.maxOutputTokens}
                  onChange={(e) => handleSubmitterConfigChange(idx, 'maxOutputTokens', e.target.value)}
                  onBlur={(e) => handleSubmitterNumericBlur(idx, 'maxOutputTokens', e.target.value)}
                  disabled={isRunning}
                  className={limitsInvalid ? 'settings-field--invalid' : undefined}
                  aria-invalid={limitsInvalid || undefined}
                  min={1000}
                  max={50000000}
                  step={1000}
                />
              </div>

              <SuperchargeControl
                enabled={Boolean(cfg.superchargeEnabled)}
                depth={cfg.superchargeAcceptanceDepth}
                disabled={isRunning}
                onEnabledChange={(checked) => handleSubmitterConfigChange(idx, 'superchargeEnabled', checked)}
                onDepthChange={(value) => handleSubmitterConfigChange(idx, 'superchargeAcceptanceDepth', value)}
              />
            </AdvancedLast>
          </div>
            );
          })()
        ))}
      </div>

      {/* Validator (Single) */}
      <div className="settings-group">
        <h4>Validator (Single Instance)</h4>
        <p className="settings-info">
          This single validator model is the gatekeeper of what gets accepted. This model's speed will be your biggest bottleneck for the system, however its knowledge capability is also very important. Choose this model wisely, about half of all API calls will be to this model so it will also greatly control system cost. This is the model that will reject wrong answers, off-track answers, etc. at all stages of solution creation and all solutions run through a single instance to ensure user alignment (markov-chain style bottleneck).
        </p>

        <RoleConfig
          title="Validator"
          rolePrefix="validator"
          localConfig={localConfig}
          issueFields={issueFieldsByRole.get('validator') || null}
          handleProviderChange={handleProviderChange}
          handleModelChange={handleModelChange}
          handleOpenRouterProviderChange={handleOpenRouterProviderChange}
          handleChange={handleChange}
          handleNumericBlur={handleNumericBlur}
          isRunning={isRunning}
          lmStudioModels={lmStudioModels}
          openRouterModels={openRouterModels}
          cloudProviders={cloudProviders}
          modelProviders={modelProviders}
          hasOpenRouterKey={hasOpenRouterKey}
          lmStudioEnabled={lmStudioEnabled}
        />

        <RoleConfig
          title="Assistant"
          hint="Runs in parallel during brainstorming, writing, proof work, and final-answer work to retrieve up to 7 relevant verified proof-memory supports from Session History Memory and SyntheticLib4 when enabled. Validators and critique phases do not receive Assistant context."
          rolePrefix="assistant"
          localConfig={localConfig}
          issueFields={issueFieldsByRole.get('assistant') || null}
          handleProviderChange={handleProviderChange}
          handleModelChange={handleModelChange}
          handleOpenRouterProviderChange={handleOpenRouterProviderChange}
          handleChange={handleChange}
          handleNumericBlur={handleNumericBlur}
          isRunning={isRunning}
          lmStudioModels={lmStudioModels}
          openRouterModels={openRouterModels}
          cloudProviders={cloudProviders}
          modelProviders={modelProviders}
          hasOpenRouterKey={hasOpenRouterKey}
          lmStudioEnabled={lmStudioEnabled}
          disabled={!assistantMemoryEnabled}
        />
      </div>

      {/* Paper Compilation (Tier 2) - Compiler Settings */}
      <div className="settings-group">
        <h4>Paper Compilation (Tier 2 - Compiler)</h4>
        <p className="settings-info">
          Separate compiler submitters for paper construction and Rigor & Proofs work.
        </p>

        <RoleConfig
          title="Writing Submitter"
          hint="Handles outline, construction, and review modes."
          rolePrefix="writer"
          localConfig={localConfig}
          issueFields={issueFieldsByRole.get('writer') || null}
          handleProviderChange={handleProviderChange}
          handleModelChange={handleModelChange}
          handleOpenRouterProviderChange={handleOpenRouterProviderChange}
          handleChange={handleChange}
          handleNumericBlur={handleNumericBlur}
          isRunning={isRunning}
          lmStudioModels={lmStudioModels}
          openRouterModels={openRouterModels}
          cloudProviders={cloudProviders}
          modelProviders={modelProviders}
          hasOpenRouterKey={hasOpenRouterKey}
          lmStudioEnabled={lmStudioEnabled}
        />

        <RoleConfig
          title="Rigor & Proofs Submitter"
          hint="Handles Lean/proof work, rigor theorem discovery, and critique generation."
          rolePrefix="high_param"
          localConfig={localConfig}
          issueFields={issueFieldsByRole.get('high_param') || null}
          handleProviderChange={handleProviderChange}
          handleModelChange={handleModelChange}
          handleOpenRouterProviderChange={handleOpenRouterProviderChange}
          handleChange={handleChange}
          handleNumericBlur={handleNumericBlur}
          isRunning={isRunning}
          lmStudioModels={lmStudioModels}
          openRouterModels={openRouterModels}
          cloudProviders={cloudProviders}
          modelProviders={modelProviders}
          hasOpenRouterKey={hasOpenRouterKey}
          lmStudioEnabled={lmStudioEnabled}
          showProofStrengthBadge
        />
        <ProofSelectionSettings
          value={localConfig.proof_selection}
          onChange={(next) => {
            markProfileAsCustom();
            setLocalConfig(current => ({ ...current, proof_selection: normalizeProofSelection(next) }));
          }}
          capabilities={capabilities}
          fallbackRole={{
            provider: localConfig.high_param_provider,
            model_id: localConfig.high_param_model || '',
            openrouter_provider: localConfig.high_param_openrouter_provider ?? null,
            openrouter_reasoning_effort: localConfig.high_param_openrouter_reasoning_effort ?? 'auto',
            lm_studio_fallback_id: localConfig.high_param_lm_studio_fallback ?? null,
            context_window: localConfig.high_param_context_window,
            max_output_tokens: localConfig.high_param_max_tokens,
            temperature: localConfig.high_param_temperature ?? null,
            max_call_seconds: localConfig.high_param_max_call_seconds ?? null,
          }}
          isRunning={isRunning}
        />
        <ProofCompetitionSettings
          localConfig={localConfig}
          onChange={updater => {
            markProfileAsCustom();
            setLocalConfig(current => ({ ...current, proof_competition: updater(normalizeProofCompetition(current.proof_competition)) }));
          }}
          getAutoSettingsForModel={getAutoSettingsForModel}
          getCloudAccessAutoSettingsForModel={getCloudAccessAutoSettingsForModel}
          primaryRoleHandlers={{
            handleProviderChange,
            handleModelChange,
            handleOpenRouterProviderChange,
            handleChange,
            handleNumericBlur,
          }}
          isRunning={isRunning}
          lmStudioModels={lmStudioModels}
          openRouterModels={openRouterModels}
          cloudProviders={cloudProviders}
          modelProviders={modelProviders}
          hasOpenRouterKey={hasOpenRouterKey}
          lmStudioEnabled={lmStudioEnabled}
        />
      </div>

      <div className="settings-group">
        <div
          className="collapsible-trigger settings-trigger--multiline"
          onClick={() => setAdvancedSettingsExpanded(prev => !prev)}
          onKeyDown={(event) => handleCollapsibleKeyDown(event, () => setAdvancedSettingsExpanded(prev => !prev))}
          role="button"
          tabIndex={0}
          aria-expanded={advancedSettingsExpanded}
          aria-controls="advanced-settings-panel"
          style={{ marginBottom: advancedSettingsExpanded ? '1rem' : 0 }}
        >
          <div className="settings-heading-stack">
            <h4 className="form-group--compact">Advanced Settings</h4>
            <p className="settings-subsection-description">
              Optional integrations, Stage 3 controls, prompt customization, interface polish, and OpenRouter fallback behavior.
            </p>
          </div>
          <span className={`collapse-chevron${advancedSettingsExpanded ? ' collapse-chevron--open' : ''}`}>▼</span>
        </div>

        {advancedSettingsExpanded && (
          <div className="collapsible-body settings-advanced-content" id="advanced-settings-panel">
            {isRunning && (
              <div className="settings-notice">
                Settings cannot be changed while autonomous research is running.
              </div>
            )}

            <ChatLogSettingsSection capabilities={capabilities} />

            <div className="settings-subsection">
              <div className="settings-subsection-header">
                <h5 className="settings-subsection-title">Integrations</h5>
                <p className="settings-subsection-description">
                  Optional desktop proof runtime controls. Wolfram Alpha access is managed from the top-right connectivity panel.
                </p>
              </div>

              {showLean4Settings && (
                <div style={{ marginBottom: '1.5rem' }}>
                  <h4 className="form-group--compact">Lean 4 Proof Solver</h4>
                  <small className="hint-text">
                    Desktop-only controls for the automatic proof checker, manual proof runs, and certificate export.
                  </small>

                  <div className="settings-row">
                    <label>Lean 4 Status</label>
                    <div>
                      <strong>
                        {proofStatus
                          ? (proofStatus.lean4_enabled
                            ? 'Enabled'
                            : (proofStatus.lean4_user_enabled && !proofStatus.lean4_runtime_available
                              ? 'Unavailable'
                              : 'Disabled'))
                          : 'Starting…'}
                      </strong>
                      <small className="settings-hint" style={{ display: 'block', marginTop: '0.35rem' }}>
                        {proofStatus?.lean4_unavailable_reason
                          ? `Launcher prerequisite: ${proofStatus.lean4_unavailable_reason.replaceAll('_', ' ')}`
                          : `Workspace: ${proofStatus ? (proofStatus.workspace_ready ? 'Ready' : 'Not ready yet') : 'Starting…'}`}
                      </small>
                    </div>
                  </div>

                  <div className="settings-row">
                    <label>Lean Version</label>
                    <div>{proofStatus?.lean4_version || 'Unavailable'}</div>
                  </div>

                  <div className="settings-row">
                    <label>Mathlib Revision</label>
                    <div>{proofStatus?.mathlib_commit || 'Unavailable'}</div>
                  </div>

                  <div className="settings-row">
                    <label>Lean Binary</label>
                    <div>{proofStatus?.lean4_path || 'Launcher-managed / not detected yet'}</div>
                  </div>

                  <div className="settings-row">
                    <label>Workspace Directory</label>
                    <div>{proofStatus?.lean4_workspace_dir || 'Unavailable'}</div>
                  </div>

                  <div className="settings-row">
                    <label>Persistent LSP Status</label>
                    <div>
                      {proofStatus?.lsp_active
                        ? 'Active'
                        : proofStatus?.lsp_available
                          ? 'Available'
                          : 'Disabled'}
                    </div>
                  </div>

                  <div className="settings-row">
                    <label>Z3 Status</label>
                    <div>
                      <strong>{proofStatus?.smt_available ? 'Ready' : 'Unavailable'}</strong>
                      <small className="settings-hint" style={{ display: 'block', marginTop: '0.35rem' }}>
                        {proofStatus?.z3_version || 'No Z3 version detected yet'}
                      </small>
                    </div>
                  </div>

                  <label className="settings-checkbox-label settings-checkbox-label--stacked" style={{ cursor: isRunning ? 'not-allowed' : 'pointer', marginTop: '1rem' }}>
                    <input
                      type="checkbox"
                      checked={proofSettingsLspEnabled}
                      onChange={(e) => setProofSettingsLspEnabled(e.target.checked)}
                      disabled={isRunning || savingProofSettings}
                    />
                    <span className="settings-option-copy">
                      <span className="settings-option-title">Enable persistent Lean LSP mode</span>
                      <span className="settings-option-description">
                        Keeps a warm Lean server available for lower-latency proof verification while preserving subprocess fallback.
                      </span>
                    </span>
                  </label>

                  <div className="settings-row">
                    <label>Proof Timeout (seconds)</label>
                    <input
                      type="number"
                      value={proofSettingsTimeout}
                      onChange={(e) => setProofSettingsTimeout(e.target.value)}
                      disabled={isRunning || savingProofSettings}
                      min={10}
                      max={3600}
                      step={5}
                    />
                  </div>

                  <div className="settings-row">
                    <label htmlFor={`${proofParallelUsageId}-input`}>Concurrent Proof Attempts</label>
                    <div>
                      <input
                        id={`${proofParallelUsageId}-input`}
                        type="number"
                        aria-describedby={proofParallelUsageId}
                        value={proofSettingsMaxParallelCandidates}
                        onChange={(e) => setProofSettingsMaxParallelCandidates(e.target.value)}
                        disabled={savingProofSettings}
                        min={0}
                        max={1000}
                        step={1}
                      />
                      <UsageLevelBadge
                        id={proofParallelUsageId}
                        className="usage-level-badge--inline-after"
                        featureId="proofs.concurrent_attempts"
                        context={{ count: proofSettingsMaxParallelCandidates }}
                      />
                      <small className="settings-hint" style={{ display: 'block', marginTop: '0.35rem' }}>
                        Default is 6. Set 0 for unlimited. Positive values run autonomous proof checks in strict batches; rigor mode stays one proof at a time. Setting this number to 0 will make the program faster but more expensive and less efficient. You can also change this under Allowed Outputs. It can be changed while a run is active and applies from the next proof round.
                      </small>
                    </div>
                  </div>

                  <div className="settings-row">
                    <label>LSP Idle Timeout (seconds)</label>
                    <input
                      type="number"
                      value={proofSettingsLspIdleTimeout}
                      onChange={(e) => setProofSettingsLspIdleTimeout(e.target.value)}
                      disabled={isRunning || savingProofSettings}
                      min={60}
                      max={7200}
                      step={30}
                    />
                  </div>

                  <div style={{ marginTop: '1rem' }}>
                    <h5 className="form-group--compact">SMT (Z3) Integration</h5>
                    <small className="hint-text">
                      Optional early theorem classification and Lean tactic hinting for arithmetic-friendly proof goals. Lean 4 remains authoritative for every stored proof.
                    </small>
                  </div>

                  <label className="settings-checkbox-label settings-checkbox-label--stacked" style={{ cursor: isRunning ? 'not-allowed' : 'pointer', marginTop: '1rem' }}>
                    <input
                      type="checkbox"
                      checked={proofSettingsSmtEnabled}
                      onChange={(e) => setProofSettingsSmtEnabled(e.target.checked)}
                      disabled={isRunning || savingProofSettings}
                    />
                    <span className="settings-option-copy">
                      <span className="settings-option-title">Enable SMT-assisted proof guidance</span>
                      <span className="settings-option-description">
                        Runs Z3 on conservative SMT-amenable goals and feeds any successful result back into Lean proof prompting as hints only.
                      </span>
                    </span>
                  </label>

                  <div className="settings-row">
                    <label>Z3 Binary Path</label>
                    <div>
                      <strong>{proofStatus?.z3_path || 'System PATH lookup'}</strong>
                      <small className="settings-hint" style={{ display: 'block', marginTop: '0.35rem' }}>
                        Configure this only through trusted startup environment settings.
                      </small>
                    </div>
                  </div>

                  <div className="settings-row">
                    <label>SMT Timeout (seconds)</label>
                    <input
                      type="number"
                      value={proofSettingsSmtTimeout}
                      onChange={(e) => setProofSettingsSmtTimeout(e.target.value)}
                      disabled={isRunning || savingProofSettings}
                      min={1}
                      max={600}
                      step={1}
                    />
                  </div>

                  <div className="actions-row">
                    <button
                      className="btn-success-sm"
                      onClick={handleSaveProofSettings}
                      disabled={savingProofSettings}
                    >
                      {savingProofSettings ? 'Saving...' : 'Save Proof Settings'}
                    </button>
                    {proofSettingsMessage && !proofSettingsMessage.startsWith('Failed') && (
                      <span className="status-success-text settings-inline-save-message">
                        {proofSettingsMessage}
                      </span>
                    )}
                  </div>

                  {proofSettingsMessage && proofSettingsMessage.startsWith('Failed') && (
                    <div className="test-result-banner test-result-banner--error">
                      {proofSettingsMessage}
                    </div>
                  )}
                </div>
              )}

            </div>

            {/* Tier 3 Final Answer Toggle */}
            <div className="settings-subsection settings-subsection--accent-danger">
              <div className="settings-subsection-header">
                <h5 className="settings-subsection-title">Advanced / Ending Options</h5>
              </div>
              <h4 className="form-group--compact">Stage 3: Final Answer Generation</h4>
              <p className="settings-info">
                Feature in construction. Enabling this is optional and not recommended. Stage 3 is an in-development mode. Most users should not enable this feature — it is expensive and wasteful at this current stage of development. When enabled, the system will automatically synthesize all completed Stage 2 papers into a final answer that is often book-length or greater. This feature is highly hallucinatory — Stage 2 papers are the recommended final output. Disabled by default; final paper quality is currently much lower than Stage 2 papers. Once optimized and better-functioning, this mode will be advertised more.
              </p>
              <label className="settings-checkbox-label settings-checkbox-label--stacked" style={{ cursor: isRunning ? 'not-allowed' : 'pointer' }}>
                <input
                  type="checkbox"
                  checked={tier3Enabled}
                  onChange={(e) => setTier3Enabled(e.target.checked)}
                  disabled={isRunning}
                />
                <span className="settings-option-copy">
                  <span className="settings-option-title">
                    Enable Stage 3 Final Answer Generation (In Development)
                    <UsageLevelBadge featureId="stage3.final_answer" />
                  </span>
                  <span className="settings-option-description">
                    Allows the system to synthesize completed Stage 2 papers into a final answer after enough papers accumulate.
                  </span>
                </span>
              </label>
            </div>

            {/* Validator Critique Prompt Editor */}
            <div className="settings-subsection">
              <div className="settings-subsection-header">
                <h5 className="settings-subsection-title">Prompt Customization</h5>
                <p className="settings-subsection-description">
                  Optional tweaks for the user-facing paper critique prompt only.
                </p>
              </div>

              <div
                className="collapsible-trigger settings-trigger--multiline"
                onClick={() => setCritiquePromptExpanded(prev => !prev)}
                onKeyDown={(event) => handleCollapsibleKeyDown(event, () => setCritiquePromptExpanded(prev => !prev))}
                role="button"
                tabIndex={0}
                aria-expanded={critiquePromptExpanded}
                aria-controls="critique-prompt-panel"
                style={{ marginBottom: critiquePromptExpanded ? '1rem' : 0 }}
              >
                <div className="settings-trigger-copy">
                  <div className="settings-trigger-title-row">
                    <h4 className="form-group--compact settings-trigger-title">Edit Validator Critique Prompt</h4>
                    {isUsingCustomCritiquePrompt && (
                      <span className="tag-badge tag-badge--purple">CUSTOM</span>
                    )}
                  </div>
                  <p className="settings-subsection-description">
                    Optional prompt customization for the user-facing paper critique mode only. This does not affect internal post-body critique generation, which uses Rigor & Proofs Submitter.
                  </p>
                </div>
                <span className={`collapse-chevron${critiquePromptExpanded ? ' collapse-chevron--open' : ''}`}>▼</span>
              </div>

              {critiquePromptExpanded && (
                <div className="collapsible-body" id="critique-prompt-panel">
                  <p className="hint-text">
                    Customize the prompt sent to your validator when requesting a paper critique.
                    The JSON output schema is automatically appended and cannot be modified.
                  </p>

                  <textarea
                    value={customCritiquePrompt}
                    onChange={(e) => setCustomCritiquePrompt(e.target.value)}
                    className="textarea-dark-mono"
                    placeholder="Enter your custom critique prompt..."
                  />

                  <div className="actions-row">
                    <button
                      className="btn-ghost"
                      onClick={handleRestoreCritiquePrompt}
                    >
                      Restore to Default
                    </button>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                      <span className={`status-success-text status-success-text--reserved${critiquePromptSaved ? '' : ' status-success-text--hidden'}`}>
                        ✓ Saved!
                      </span>
                      <button
                        className="btn-accent-purple"
                        onClick={handleSaveCritiquePrompt}
                      >
                        Save Prompt
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div className="settings-subsection">
              <div className="settings-subsection-header">
                <h5 className="settings-subsection-title">Interface</h5>
                <p className="settings-subsection-description">
                  Display-only controls for the autonomous research UI.
                </p>
              </div>

              <label className="settings-checkbox-label settings-checkbox-label--stacked">
                <input
                  type="checkbox"
                  checked={readBooleanStorage('banner_shimmer_enabled', true)}
                  onChange={(e) => {
                    localStorage.setItem('banner_shimmer_enabled', JSON.stringify(e.target.checked));
                    window.location.reload();
                  }}
                />
                <span className="settings-option-copy">
                  <span className="settings-option-title">Enable shimmer accents</span>
                  <span className="settings-option-description">
                    Keeps the animated banner shimmer and subtle active-tab border sheen on. Disable this when recording video to reduce motion and visual noise.
                  </span>
                </span>
              </label>
            </div>

            {/* Free model looping/auto-selector options */}
            {hasOpenRouterKey && (
              <div className="settings-subsection">
                <div className="settings-subsection-header">
                  <h5 className="settings-subsection-title">OpenRouter Fallback</h5>
                  <p className="settings-subsection-description">
                    Fallback behavior for OpenRouter free-model rate limits.
                  </p>
                </div>

                <div className="checkbox-group-col">
                  <label className="settings-checkbox-label settings-checkbox-label--stacked">
                    <input
                      type="checkbox"
                      checked={freeModelLooping}
                      onChange={(e) => {
                        setFreeModelLooping(e.target.checked);
                        openRouterAPI.setFreeModelSettings(e.target.checked, freeModelAutoSelector).catch(() => {});
                      }}
                    />
                    <span className="settings-option-copy">
                      <span className="settings-option-title">
                        Enable Free Model Looping
                        <HelpTooltip
                          label="Learn about free model looping"
                          anchorClassName="help-tooltip-anchor--inline"
                          popupStyle={{ top: 'auto', bottom: 'calc(100% + 10px)', left: 'calc(100% + 10px)', right: 'auto' }}
                        >
                          When a free model is rate-limited, automatically try the next available free model sorted by highest context limit. Prevents workflow stalls from rate limits.
                        </HelpTooltip>
                      </span>
                      <span className="settings-option-description">
                        Automatically rotate to the next selected free model when one hits a rate limit.
                      </span>
                    </span>
                  </label>
                  <label className="settings-checkbox-label settings-checkbox-label--stacked">
                    <input
                      type="checkbox"
                      checked={freeModelAutoSelector}
                      onChange={(e) => {
                        setFreeModelAutoSelector(e.target.checked);
                        openRouterAPI.setFreeModelSettings(freeModelLooping, e.target.checked).catch(() => {});
                      }}
                    />
                    <span className="settings-option-copy">
                      <span className="settings-option-title">
                        Use OpenRouter Free Models Auto-Selector as Backup
                        <HelpTooltip
                          label="Learn about the free models auto-selector backup"
                          anchorClassName="help-tooltip-anchor--inline"
                          popupStyle={{ top: 'auto', bottom: 'calc(100% + 10px)', left: 'calc(100% + 10px)', right: 'auto' }}
                        >
                          When all selected free models are rate-limited, use OpenRouter&apos;s Free Models Router (`openrouter/free`) as a last resort backup. Works independently of Free Model Looping.
                        </HelpTooltip>
                      </span>
                      <span className="settings-option-description">
                        Falls back to OpenRouter&apos;s free router when every selected free model is temporarily exhausted.
                      </span>
                    </span>
                  </label>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
        </>
      )}
    </div>
    </div>
  );
};

export default AutonomousResearchSettings;
