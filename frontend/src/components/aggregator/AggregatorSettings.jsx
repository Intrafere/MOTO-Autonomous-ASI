import React, { useState, useEffect, useRef, useId } from 'react';
import UsageLevelBadge from '../UsageLevelBadge';
import { api, openRouterAPI } from '../../services/api';
import {
  computeCloudProviderAutoSettings,
  computeOpenRouterAutoSettings,
  DEFAULT_CONTEXT_WINDOW,
  DEFAULT_MAX_OUTPUT_TOKENS,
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
import {
  chooseCloudAccessProvider,
  isCloudSubscriptionProvider,
  isCloudAccessProvider,
} from '../../utils/oauthProviders';
import LocalServerProviderButtons from '../LocalServerProviderButtons';
import LocalFallbackOptions from '../LocalFallbackOptions';
import useCloudAccessProviders from '../../hooks/useCloudAccessProviders';
import CloudProviderModelErrors from '../CloudProviderModelErrors';
import CloudReasoningControl from '../CloudReasoningControl';
import TokenCountNote from '../TokenCountNote';
import RoleAdvancedSettings, { AdvancedLast } from '../RoleAdvancedSettings';
import { duplicateTemperatureVariants, normalizeRoleTemperature } from '../../utils/roleTemperature';
import { normalizeRoleMaxCallSeconds } from '../../utils/roleMaxCallTime';
import HelpTooltip from '../HelpTooltip';
import SuperchargeControl from '../SuperchargeControl';
import {
  DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
  normalizeSuperchargeAcceptanceDepth,
} from '../../utils/superchargeDepth';
import HighlightedModelsSidebar from '../HighlightedModelsSidebar';
import OpenRouterFreeModelsControl from '../OpenRouterFreeModelsControl';
import ProofStrengthBadge from '../ProofStrengthBadge';
import RawSettingsEditor from '../RawSettingsEditor';
import '../autonomous/AutonomousResearch.css';
import '../settings-common.css';

const DEFAULT_SUBMITTER_CONFIG = {
  submitterId: 1,
  provider: 'lm_studio',
  modelId: '',
  openrouterProvider: null,
  openrouterReasoningEffort: DEFAULT_OPENROUTER_REASONING_EFFORT,
  lmStudioFallbackId: null,
  contextWindow: DEFAULT_CONTEXT_WINDOW,
  maxOutputTokens: DEFAULT_MAX_OUTPUT_TOKENS,
  superchargeEnabled: false,
  superchargeAcceptanceDepth: DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
  temperature: null,
  maxCallSeconds: null,
};

const RAW_VIEW_EXIT_WARNING = 'Switching back to the GUI view will restore your last GUI settings/profile and discard raw-only changes. Continue?';
const formatRawSettings = (value) => JSON.stringify(value, null, 2);

function AggregatorModelSelector({
  isRunning = false,
  provider,
  modelId,
  openrouterProvider: orProvider,
  openrouterReasoningEffort,
  lmStudioFallbackId,
  onModelChange,
  onProviderChange,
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
  label = 'Model',
  roleName = '',
  lmStudioEnabled,
  hasOpenRouterKey,
  lmStudioModels,
  openRouterModels,
  oauthModelsByProvider,
  configuredOAuthProviders,
  oauthStatusByProvider,
  modelProviders,
}) {
  const effectiveProvider = lmStudioEnabled ? provider : 'openrouter';
  const models = effectiveProvider === 'openrouter'
    ? openRouterModels
    : (isCloudAccessProvider(effectiveProvider) ? (oauthModelsByProvider[effectiveProvider] || []) : lmStudioModels);
  const providers = modelId && effectiveProvider === 'openrouter'
    ? getProviderNames(modelProviders[modelId])
    : [];
  const reasoningInfo = effectiveProvider === 'openrouter'
    ? getReasoningSupportInfo(modelProviders[modelId], orProvider || null)
    : { hasEndpointMetadata: false, supportsReasoning: false };
  const selectedModelMissing = Boolean(
    modelId && !models.some((model) => model.id === modelId)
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
      openRouterModel={effectiveProvider === 'openrouter' || isCloudAccessProvider(effectiveProvider) ? models.find((model) => model.id === modelId) : null}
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
          models={models}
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
              onClick={() => onProviderChange('lm_studio')}
              className={`provider-toggle-btn${provider === 'lm_studio' ? ' active-lm' : ''}`}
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
              onClick={() => hasOpenRouterKey && onProviderChange('openrouter')}
              disabled={!hasOpenRouterKey}
              className={`provider-toggle-btn${provider === 'openrouter' ? ' active-or-orange' : ''}`}
              title={!hasOpenRouterKey ? 'Set OpenRouter API key first' : 'Use OpenRouter'}
            >
              OpenRouter
            </button>
            <button
              type="button"
              onClick={() => {
                if (configuredOAuthProviders.length > 0) {
                  onProviderChange(chooseCloudAccessProvider(oauthStatusByProvider, provider));
                }
              }}
              disabled={configuredOAuthProviders.length === 0}
              className={`provider-toggle-btn${isCloudSubscriptionProvider(provider) ? ' active-or-orange' : ''}`}
              title={configuredOAuthProviders.length === 0 ? 'Set up a cloud provider login or API key first' : 'Use a configured cloud provider'}
            >
              Cloud
            </button>
            {isCloudSubscriptionProvider(provider) && configuredOAuthProviders.length > 1 && (
              <select
                value={provider}
                onChange={(event) => onProviderChange(event.target.value)}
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
          <small className="settings-hint">
            OpenRouter is required in this deployment.
          </small>
        )}
      </div>

      {/* Model Selection */}
      <div className="settings-row">
        <label>{label}</label>
        <select
          value={modelId || ''}
          onChange={(e) => onModelChange(e.target.value)}
        >
          <option value="">Select model...</option>
          {selectedModelMissing && (
            <option value={modelId}>{modelId} (configured)</option>
          )}
          {models.map(model => {
            const isFree = effectiveProvider === 'openrouter'
              && model.pricing?.prompt === "0"
              && model.pricing?.completion === "0";
            const displayName = model.name || model.id;
            const contextInfo = model.context_length ? ` (${Math.round(model.context_length/1000)}K)` : '';

            return (
              <option key={model.id} value={model.id}>
                {displayName}{contextInfo}{isFree ? ' [FREE]' : ''}
              </option>
            );
          })}
        </select>
      </div>

      {/* OpenRouter Provider Selection (only for OpenRouter) */}
      {effectiveProvider === 'openrouter' && modelId && (
        <div className="settings-row">
          <label>Host Provider (optional)</label>
          <select
            className="openrouter-host-provider-select"
            value={orProvider || ''}
            onChange={(e) => onOpenrouterProviderChange(e.target.value || null)}
            title={getOpenRouterProviderTitle(orProvider)}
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
          <label className="label--muted">
            Local Fallback (optional)
          </label>
          <select
            value={lmStudioFallbackId || ''}
            onChange={(e) => onFallbackChange(e.target.value || null)}
          >
            <LocalFallbackOptions
              lmStudioModels={lmStudioModels}
              modelsFor={(providerId) => oauthModelsByProvider[providerId] || []}
              provider={effectiveProvider}
              modelId={modelId}
              value={lmStudioFallbackId}
            />
          </select>
          <small className="settings-hint" style={{ marginTop: '0.25rem' }}>
            An LM Studio or vLLM model used if this role's provider fails or credits run out
          </small>
        </div>
      )}
    </>
  );
}

export default function AggregatorSettings({
  isRunning = false,
  config,
  setConfig,
  capabilities,
  connectivityStatus,
  credentialStatusRefreshToken = 0,
  developerModeEnabled = false,
}) {
  const [lmStudioModels, setLmStudioModels] = useState([]);
  const [openRouterModels, setOpenRouterModels] = useState([]);
  const [modelProviders, setModelProviders] = useState({}); // { modelId: { providers: [], endpoints: [] } }
  const [loading, setLoading] = useState(true);
  const [saveMessage, setSaveMessage] = useState('');
  const submitterUsageId = useId();
  const [numSubmitters, setNumSubmitters] = useState(
    config.submitterConfigs?.length || 3
  );
  const [submitterConfigs, setSubmitterConfigs] = useState(
    config.submitterConfigs || [
      { ...DEFAULT_SUBMITTER_CONFIG, submitterId: 1 },
      { ...DEFAULT_SUBMITTER_CONFIG, submitterId: 2 },
      { ...DEFAULT_SUBMITTER_CONFIG, submitterId: 3 }
    ]
  );
  const submitterConfigsRef = useRef(submitterConfigs);
  const submitterTemperatureVariants = duplicateTemperatureVariants(submitterConfigs);

  useEffect(() => {
    submitterConfigsRef.current = submitterConfigs;
  }, [submitterConfigs]);
  const [validatorMaxOutput, setValidatorMaxOutput] = useState(config.validatorMaxOutput ?? DEFAULT_MAX_OUTPUT_TOKENS);
  
  // Validator OpenRouter state
  const [validatorProvider, setValidatorProvider] = useState(config.validatorProvider || 'lm_studio');
  const [validatorOpenrouterProvider, setValidatorOpenrouterProvider] = useState(config.validatorOpenrouterProvider || null);
  const [validatorOpenrouterReasoningEffort, setValidatorOpenrouterReasoningEffort] = useState(normalizeOpenRouterReasoningEffort(config.validatorOpenrouterReasoningEffort, config.validatorProvider));
  const [validatorLmStudioFallback, setValidatorLmStudioFallback] = useState(config.validatorLmStudioFallback || null);
  const [validatorSuperchargeEnabled, setValidatorSuperchargeEnabled] = useState(Boolean(config.validatorSuperchargeEnabled));
  const [validatorTemperature, setValidatorTemperature] = useState(normalizeRoleTemperature(config.validatorTemperature));
  
  // OpenRouter API key status
  const [hasOpenRouterKey, setHasOpenRouterKey] = useState(false);
  const [loadingOpenRouter, setLoadingOpenRouter] = useState(false);
  const [freeOnly, setFreeOnly] = useState(false);
  const [freeModelLooping, setFreeModelLooping] = useState(false);
  const [freeModelAutoSelector, setFreeModelAutoSelector] = useState(false);
  const [isLoaded, setIsLoaded] = useState(false);
  const [editRawSettings, setEditRawSettings] = useState(false);
  const [rawSettingsText, setRawSettingsText] = useState('');
  const [rawSettingsMessage, setRawSettingsMessage] = useState('');
  const [guiSettingsBeforeRaw, setGuiSettingsBeforeRaw] = useState(null);
  const lmStudioEnabled = capabilities?.lmStudioEnabled !== false;
  const assistantMemoryEnabled = connectivityStatus?.skills?.agent_conversation_memory?.enabled === true;
  const cloudProviders = useCloudAccessProviders({
    capabilities,
    refreshToken: credentialStatusRefreshToken,
    logContext: 'Aggregator settings',
  });
  const oauthStatusByProvider = cloudProviders.statusByProvider;
  const oauthModelsByProvider = cloudProviders.modelsByProvider;
  const configuredOAuthProviders = cloudProviders.configuredProviders;

  useEffect(() => {
    if (!developerModeEnabled && editRawSettings) {
      setEditRawSettings(false);
      setRawSettingsMessage('');
    }
  }, [developerModeEnabled, editRawSettings]);

  // Load settings from localStorage on mount
  useEffect(() => {
    const loadSettings = async () => {
      const savedSettings = localStorage.getItem('aggregator_settings');
      if (savedSettings) {
        try {
          const settings = JSON.parse(savedSettings);
          // Restore all state variables
          if (settings.numSubmitters) setNumSubmitters(settings.numSubmitters);
          if (settings.submitterConfigs) {
            const normalizedSubmitters = settings.submitterConfigs.map((item, index) => ({
              ...item,
              submitterId: index + 1,
              openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(item.openrouterReasoningEffort, item.provider),
              superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(item.superchargeAcceptanceDepth),
              temperature: normalizeRoleTemperature(item.temperature),
              maxCallSeconds: normalizeRoleMaxCallSeconds(item.maxCallSeconds),
            }));
            setSubmitterConfigs(normalizedSubmitters);
            submitterConfigsRef.current = normalizedSubmitters;
          }
          if (settings.validatorProvider) setValidatorProvider(settings.validatorProvider);
          if (settings.validatorOpenrouterProvider) setValidatorOpenrouterProvider(settings.validatorOpenrouterProvider);
          if (settings.validatorOpenrouterReasoningEffort) setValidatorOpenrouterReasoningEffort(normalizeOpenRouterReasoningEffort(settings.validatorOpenrouterReasoningEffort, settings.validatorProvider));
          if (settings.validatorLmStudioFallback) setValidatorLmStudioFallback(settings.validatorLmStudioFallback);
          if (settings.validatorSuperchargeEnabled !== undefined) setValidatorSuperchargeEnabled(settings.validatorSuperchargeEnabled);
          setValidatorTemperature(normalizeRoleTemperature(settings.validatorTemperature));
          if (settings.validatorMaxOutput) setValidatorMaxOutput(settings.validatorMaxOutput);
          if (settings.freeOnly !== undefined) setFreeOnly(settings.freeOnly);
          if (settings.freeModelLooping !== undefined) setFreeModelLooping(settings.freeModelLooping);
          if (settings.freeModelAutoSelector !== undefined) setFreeModelAutoSelector(settings.freeModelAutoSelector);
          if (settings.modelProviders) setModelProviders(settings.modelProviders);
        } catch (error) {
          console.error('Failed to load aggregator settings:', error);
        }
      }
      try {
        const freeModelSettings = await openRouterAPI.getFreeModelSettings();
        setFreeModelLooping(freeModelSettings.looping_enabled ?? false);
        setFreeModelAutoSelector(freeModelSettings.auto_selector_enabled ?? false);
      } catch (error) {
        console.error('Failed to load free model settings:', error);
      }
      setIsLoaded(true);
    };
    loadSettings();
  }, []);

  // Fetch providers for any OpenRouter models after settings are loaded
  useEffect(() => {
    if (!isLoaded || !hasOpenRouterKey) return;
    
    // Fetch providers for submitter configs
    submitterConfigs.forEach(cfg => {
      if (cfg.provider === 'openrouter' && cfg.modelId) {
        fetchProvidersForModel(cfg.modelId);
      }
    });
    
    // Fetch providers for validator
    if (validatorProvider === 'openrouter' && config.validatorModel) {
      fetchProvidersForModel(config.validatorModel);
    }
    const assistantProvider = config.assistantProvider || validatorProvider;
    const assistantModel = config.assistantModel || config.validatorModel;
    if (assistantProvider === 'openrouter' && assistantModel) {
      fetchProvidersForModel(assistantModel);
    }
  }, [isLoaded, hasOpenRouterKey, submitterConfigs, validatorProvider, config.validatorModel, config.assistantProvider, config.assistantModel]);

  // Save settings to localStorage whenever values change
  useEffect(() => {
    if (!isLoaded) return;
    
    const settings = {
      userPrompt: config.userPrompt || '',
      numSubmitters,
      submitterConfigs,
      validatorModel: config.validatorModel || '',
      validatorProvider,
      validatorOpenrouterProvider,
      validatorOpenrouterReasoningEffort,
      validatorLmStudioFallback,
      validatorSuperchargeEnabled,
      validatorSuperchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(config.validatorSuperchargeAcceptanceDepth),
      validatorTemperature,
      validatorMaxCallSeconds: normalizeRoleMaxCallSeconds(config.validatorMaxCallSeconds),
      validatorContextSize: config.validatorContextSize ?? DEFAULT_CONTEXT_WINDOW,
      validatorMaxOutput,
      assistantModel: config.assistantModel || config.validatorModel || '',
      assistantProvider: config.assistantProvider || validatorProvider,
      assistantOpenrouterProvider: config.assistantOpenrouterProvider || null,
      assistantOpenrouterReasoningEffort: normalizeOpenRouterReasoningEffort(config.assistantOpenrouterReasoningEffort || validatorOpenrouterReasoningEffort, config.assistantProvider || validatorProvider),
      assistantLmStudioFallback: config.assistantLmStudioFallback || null,
      assistantContextSize: config.assistantContextSize || config.validatorContextSize || DEFAULT_CONTEXT_WINDOW,
      assistantMaxOutput: config.assistantMaxOutput || validatorMaxOutput,
      assistantSuperchargeEnabled: Boolean(config.assistantSuperchargeEnabled),
      assistantSuperchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(config.assistantSuperchargeAcceptanceDepth ?? config.validatorSuperchargeAcceptanceDepth),
      assistantTemperature: normalizeRoleTemperature(config.assistantTemperature),
      assistantMaxCallSeconds: normalizeRoleMaxCallSeconds(config.assistantMaxCallSeconds),
      freeOnly,
      freeModelLooping,
      freeModelAutoSelector,
      modelProviders,
      creativityEmphasisBoostEnabled: config.creativityEmphasisBoostEnabled,
      uploadedFiles: config.uploadedFiles || [],
    };
    localStorage.setItem('aggregator_settings', JSON.stringify(settings));
  }, [isLoaded, config.userPrompt, config.validatorModel, config.validatorContextSize, config.assistantModel, config.assistantProvider, config.assistantOpenrouterProvider, config.assistantOpenrouterReasoningEffort, config.assistantLmStudioFallback, config.assistantContextSize, config.assistantMaxOutput, config.assistantSuperchargeEnabled, config.assistantSuperchargeAcceptanceDepth, config.validatorSuperchargeAcceptanceDepth, config.assistantTemperature, config.assistantMaxCallSeconds, config.validatorMaxCallSeconds, numSubmitters, submitterConfigs, validatorProvider, validatorOpenrouterProvider, validatorOpenrouterReasoningEffort, validatorLmStudioFallback, validatorSuperchargeEnabled, validatorTemperature, validatorMaxOutput, freeOnly, freeModelLooping, freeModelAutoSelector, modelProviders, config.creativityEmphasisBoostEnabled, config.uploadedFiles]);

  useEffect(() => {
    if (lmStudioEnabled) {
      fetchModels();
    } else {
      setLmStudioModels([]);
      setLoading(false);
    }
    checkOpenRouterKey();
  }, [lmStudioEnabled]);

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
      logContext: 'Aggregator settings',
    });
    return () => {
      isCurrent = false;
    };
  }, [credentialStatusRefreshToken]);

  useEffect(() => {
    if (lmStudioEnabled) {
      return;
    }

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
    const keepValidatorOpenRouterState = validatorProvider === 'openrouter';

    if (JSON.stringify(normalizedSubmitters) !== JSON.stringify(submitterConfigs)) {
      setSubmitterConfigs(normalizedSubmitters);
    }
    if (validatorProvider !== 'openrouter') {
      setValidatorProvider('openrouter');
    }
    if (validatorOpenrouterProvider !== (keepValidatorOpenRouterState ? (validatorOpenrouterProvider || null) : null)) {
      setValidatorOpenrouterProvider(keepValidatorOpenRouterState ? (validatorOpenrouterProvider || null) : null);
    }
    if (validatorLmStudioFallback !== null) {
      setValidatorLmStudioFallback(null);
    }

    setConfig((prev) => {
      const assistantProvider = prev.assistantProvider || validatorProvider;
      const keepAssistantOpenRouterState = assistantProvider === 'openrouter';
      const hasAssistantModelField = Object.prototype.hasOwnProperty.call(prev, 'assistantModel');
      const next = {
        ...prev,
        submitterConfigs: normalizedSubmitters,
        validatorProvider: 'openrouter',
        validatorModel: keepValidatorOpenRouterState ? (prev.validatorModel || '') : '',
        validatorOpenrouterProvider: keepValidatorOpenRouterState
          ? (prev.validatorOpenrouterProvider || null)
          : null,
        validatorOpenrouterReasoningEffort: normalizeOpenRouterReasoningEffort(prev.validatorOpenrouterReasoningEffort),
        validatorLmStudioFallback: null,
        assistantProvider: 'openrouter',
        assistantModel: keepAssistantOpenRouterState
          ? (hasAssistantModelField ? (prev.assistantModel || '') : (prev.validatorModel || ''))
          : '',
        assistantOpenrouterProvider: keepAssistantOpenRouterState
          ? (prev.assistantOpenrouterProvider || null)
          : null,
        assistantOpenrouterReasoningEffort: normalizeOpenRouterReasoningEffort(prev.assistantOpenrouterReasoningEffort),
        assistantLmStudioFallback: null,
      };
      return JSON.stringify(next) === JSON.stringify(prev) ? prev : next;
    });
  }, [
    lmStudioEnabled,
    submitterConfigs,
    validatorProvider,
    validatorOpenrouterProvider,
    validatorLmStudioFallback,
    config.assistantProvider,
    setConfig,
  ]);

  const checkOpenRouterKey = async () => {
    try {
      const status = await openRouterAPI.getApiKeyStatus();
      setHasOpenRouterKey(status.has_key);
      if (status.has_key) {
        fetchOpenRouterModels();
      }
    } catch (err) {
      console.error('Failed to check OpenRouter key status:', err);
    }
  };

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

  // Refetch models when free-only toggle changes
  useEffect(() => {
    if (hasOpenRouterKey && isLoaded) {
      fetchOpenRouterModels(freeOnly);
    }
  }, [freeOnly]);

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
      console.debug('[AggregatorAutoFill] model not in loaded list, skipping auto-fill', { modelId });
      return null;
    }

    const providerData = await fetchProvidersForModel(modelId);
    const autoSettings = computeOpenRouterAutoSettings(model, providerData, selectedProvider);
    if (autoSettings) {
      console.debug('[AggregatorAutoFill] computed auto-settings', {
        modelId,
        selectedProvider,
        source: autoSettings.source,
        contextWindow: autoSettings.contextWindow,
        maxOutputTokens: autoSettings.maxOutputTokens,
        warnings: autoSettings.warnings,
      });
      if (autoSettings.warnings && autoSettings.warnings.length > 0) {
        console.warn('[AggregatorAutoFill] auto-settings fallback used:', autoSettings.warnings);
      }
    }
    return autoSettings;
  };

  const getCloudAccessAutoSettingsForModel = (provider, modelId) => {
    const model = cloudProviders.modelsFor(provider).find((item) => item.id === modelId);
    if (!model) {
      console.debug('[AggregatorOAuthAutoFill] model not in loaded list, skipping auto-fill', { provider, modelId });
      return null;
    }
    const autoSettings = computeCloudProviderAutoSettings(provider, model);
    if (autoSettings.warnings.length > 0) {
      console.warn('[AggregatorOAuthAutoFill] auto-settings fallback used:', autoSettings.warnings);
    }
    return autoSettings;
  };

  const handleSubmitterModelChange = async (submitterId, modelId) => {
    const baseConfigs = submitterConfigs.map(c =>
      c.submitterId === submitterId
        ? { ...c, modelId, openrouterProvider: null, openrouterReasoningEffort: DEFAULT_OPENROUTER_REASONING_EFFORT }
        : c
    );
    setSubmitterConfigs(baseConfigs);
    submitterConfigsRef.current = baseConfigs;
    setConfig(prev => ({ ...prev, submitterConfigs: baseConfigs }));

    const targetConfig = baseConfigs.find(c => c.submitterId === submitterId);
    if (!modelId || !(targetConfig?.provider === 'openrouter' || isCloudAccessProvider(targetConfig?.provider))) {
      return;
    }

    const autoSettings = targetConfig.provider === 'openrouter'
      ? await getAutoSettingsForModel(modelId, null)
      : getCloudAccessAutoSettingsForModel(targetConfig.provider, modelId);
    if (!autoSettings) {
      return;
    }

    const currentConfigs = submitterConfigsRef.current;
    const currentTarget = currentConfigs.find(c => c.submitterId === submitterId);
    if (
      !currentTarget
      || currentTarget.modelId !== modelId
      || currentTarget.provider !== targetConfig.provider
      || currentTarget.openrouterProvider !== null
    ) {
      return;
    }
    const nextConfigs = currentConfigs.map(c =>
      c.submitterId === submitterId
        ? {
            ...c,
            ...(autoSettings.contextWindowKnown ? { contextWindow: autoSettings.contextWindow } : {}),
            ...(autoSettings.outputCapKnown ? { maxOutputTokens: autoSettings.maxOutputTokens } : {}),
          }
        : c
    );
    setSubmitterConfigs(nextConfigs);
    submitterConfigsRef.current = nextConfigs;
    setConfig(prev => ({ ...prev, submitterConfigs: nextConfigs }));
  };

  const handleSubmitterOpenRouterProviderChange = async (submitterId, providerName) => {
    const baseConfigs = submitterConfigs.map(c =>
      c.submitterId === submitterId
        ? { ...c, openrouterProvider: providerName }
        : c
    );
    setSubmitterConfigs(baseConfigs);
    submitterConfigsRef.current = baseConfigs;
    setConfig(prev => ({ ...prev, submitterConfigs: baseConfigs }));

    const targetConfig = baseConfigs.find(c => c.submitterId === submitterId);
    if (!targetConfig?.modelId) {
      return;
    }

    const autoSettings = await getAutoSettingsForModel(targetConfig.modelId, providerName);
    if (!autoSettings) {
      return;
    }

    const currentConfigs = submitterConfigsRef.current;
    const currentTarget = currentConfigs.find(c => c.submitterId === submitterId);
    if (
      !currentTarget
      || currentTarget.modelId !== targetConfig.modelId
      || currentTarget.provider !== targetConfig.provider
      || currentTarget.openrouterProvider !== providerName
    ) {
      return;
    }
    const nextConfigs = currentConfigs.map(c =>
      c.submitterId === submitterId
        ? {
            ...c,
            ...(autoSettings.contextWindowKnown ? { contextWindow: autoSettings.contextWindow } : {}),
            ...(autoSettings.outputCapKnown ? { maxOutputTokens: autoSettings.maxOutputTokens } : {}),
          }
        : c
    );
    setSubmitterConfigs(nextConfigs);
    submitterConfigsRef.current = nextConfigs;
    setConfig(prev => ({ ...prev, submitterConfigs: nextConfigs }));
  };

  const handleValidatorModelChange = async (modelId) => {
    setConfig(prev => ({
      ...prev,
      validatorModel: modelId,
      validatorOpenrouterProvider: null,
      validatorOpenrouterReasoningEffort: DEFAULT_OPENROUTER_REASONING_EFFORT,
    }));
    setValidatorOpenrouterProvider(null);
    setValidatorOpenrouterReasoningEffort(DEFAULT_OPENROUTER_REASONING_EFFORT);

    if (!modelId || !(validatorProvider === 'openrouter' || isCloudAccessProvider(validatorProvider))) {
      return;
    }

    const autoSettings = validatorProvider === 'openrouter'
      ? await getAutoSettingsForModel(modelId, null)
      : getCloudAccessAutoSettingsForModel(validatorProvider, modelId);
    if (!autoSettings) {
      return;
    }

    if (autoSettings.outputCapKnown) {
      setValidatorMaxOutput(autoSettings.maxOutputTokens);
    }
    setConfig(prev => ({
      ...prev,
      validatorModel: modelId,
      validatorOpenrouterProvider: null,
      validatorOpenrouterReasoningEffort: DEFAULT_OPENROUTER_REASONING_EFFORT,
      ...(autoSettings.contextWindowKnown ? { validatorContextSize: autoSettings.contextWindow } : {}),
      ...(autoSettings.outputCapKnown ? { validatorMaxOutput: autoSettings.maxOutputTokens } : {}),
    }));
  };

  const handleValidatorOpenRouterProviderChange = async (providerName) => {
    setValidatorOpenrouterProvider(providerName);
    setConfig(prev => ({
      ...prev,
      validatorOpenrouterProvider: providerName,
    }));

    if (!config.validatorModel) {
      return;
    }

    const autoSettings = await getAutoSettingsForModel(config.validatorModel, providerName);
    if (!autoSettings) {
      return;
    }

    if (autoSettings.outputCapKnown) {
      setValidatorMaxOutput(autoSettings.maxOutputTokens);
    }
    setConfig(prev => ({
      ...prev,
      ...(autoSettings.contextWindowKnown ? { validatorContextSize: autoSettings.contextWindow } : {}),
      ...(autoSettings.outputCapKnown ? { validatorMaxOutput: autoSettings.maxOutputTokens } : {}),
    }));
  };

  // Handle number of submitters change - expand/contract configs
  const handleNumSubmittersChange = (newNum) => {
    const parsed = parseInt(newNum, 10);
    const num = Number.isFinite(parsed) ? Math.min(10, Math.max(1, parsed)) : 1;
    setNumSubmitters(num);
    
    const newConfigs = [];
    for (let i = 1; i <= num; i++) {
      const existing = submitterConfigs.find(c => c.submitterId === i);
      if (existing) {
        newConfigs.push(existing);
      } else {
        // Use first submitter's settings as template for new submitters
        const template = submitterConfigs[0] || DEFAULT_SUBMITTER_CONFIG;
        newConfigs.push({
          ...DEFAULT_SUBMITTER_CONFIG,
          submitterId: i,
          provider: template.provider,
          modelId: template.modelId,
          openrouterProvider: template.openrouterProvider,
          openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(template.openrouterReasoningEffort, template.provider),
          lmStudioFallbackId: template.lmStudioFallbackId,
          contextWindow: template.contextWindow,
          maxOutputTokens: template.maxOutputTokens,
          superchargeEnabled: Boolean(template.superchargeEnabled),
          superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(template.superchargeAcceptanceDepth),
          temperature: normalizeRoleTemperature(template.temperature),
          maxCallSeconds: normalizeRoleMaxCallSeconds(template.maxCallSeconds),
        });
      }
    }
    setSubmitterConfigs(newConfigs);
    submitterConfigsRef.current = newConfigs;
    setConfig(prev => ({ ...prev, submitterConfigs: newConfigs }));
  };

  const fetchModels = async () => {
    if (!lmStudioEnabled) {
      setLmStudioModels([]);
      setLoading(false);
      return;
    }

    try {
      const data = await api.getModels();
      const nextModels = data.models || data || [];
      setLmStudioModels(nextModels);
      
      // Auto-select first model if none selected (only for LM Studio provider)
      if (nextModels.length > 0) {
        const firstModelId = nextModels[0].id;
        
        // Update submitter configs with first model if needed
        const updatedConfigs = submitterConfigs.map(s => ({
          ...s,
          modelId: (s.provider === 'lm_studio' && !s.modelId) ? firstModelId : s.modelId
        }));
        setSubmitterConfigs(updatedConfigs);
        submitterConfigsRef.current = updatedConfigs;
        
        setConfig(prev => ({
          ...prev,
          validatorModel: (validatorProvider === 'lm_studio' && !prev.validatorModel) ? firstModelId : prev.validatorModel,
          submitterConfigs: updatedConfigs
        }));
      }
    } catch (error) {
      console.error('Failed to fetch models:', error);
    } finally {
      setLoading(false);
    }
  };

  const updateSubmitterConfig = (submitterId, field, value) => {
    // Handle NaN for numeric fields - use defaults
    let safeValue = value;
    if (field === 'contextWindow' && isNaN(value)) {
      safeValue = DEFAULT_CONTEXT_WINDOW;
    } else if (field === 'maxOutputTokens' && isNaN(value)) {
      safeValue = DEFAULT_MAX_OUTPUT_TOKENS;
    }
    
    const newConfigs = submitterConfigs.map(c => {
      if (c.submitterId !== submitterId) return c;
      
      const updated = { ...c, [field]: safeValue };
      
      // If switching provider, reset model-specific fields
      if (field === 'provider') {
        updated.modelId = '';
        updated.openrouterProvider = null;
        updated.openrouterReasoningEffort = DEFAULT_OPENROUTER_REASONING_EFFORT;
        updated.lmStudioFallbackId = null;
      }

      return updated;
    });
    
    setSubmitterConfigs(newConfigs);
    submitterConfigsRef.current = newConfigs;
    setConfig(prev => ({ ...prev, submitterConfigs: newConfigs }));
  };

  const applyToAll = (fromSubmitterId) => {
    const source = submitterConfigs.find(c => c.submitterId === fromSubmitterId);
    if (!source) return;
    
    const newConfigs = submitterConfigs.map(c => ({
      ...c,
      provider: source.provider,
      modelId: source.modelId,
      openrouterProvider: source.openrouterProvider,
      openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(source.openrouterReasoningEffort, source.provider),
      lmStudioFallbackId: source.lmStudioFallbackId,
      contextWindow: source.contextWindow,
      maxOutputTokens: source.maxOutputTokens,
      superchargeEnabled: Boolean(source.superchargeEnabled),
      superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(source.superchargeAcceptanceDepth),
      temperature: normalizeRoleTemperature(source.temperature),
      maxCallSeconds: normalizeRoleMaxCallSeconds(source.maxCallSeconds),
    }));
    setSubmitterConfigs(newConfigs);
    submitterConfigsRef.current = newConfigs;
    setConfig(prev => ({ ...prev, submitterConfigs: newConfigs }));
    setSaveMessage('Applied to all submitters ✓');
  };

  // Update validator config
  const updateValidatorProvider = (provider) => {
    setValidatorProvider(provider);
    if (provider === 'lm_studio') {
      setValidatorOpenrouterProvider(null);
      setValidatorOpenrouterReasoningEffort(DEFAULT_OPENROUTER_REASONING_EFFORT);
      setValidatorLmStudioFallback(null);
    }
    setConfig(prev => ({
      ...prev,
      validatorProvider: provider,
      validatorModel: '',
      validatorOpenrouterProvider: null,
      validatorOpenrouterReasoningEffort: DEFAULT_OPENROUTER_REASONING_EFFORT,
      validatorLmStudioFallback: null
    }));
  };

  const getAggregatorRawSettings = () => ({
    userPrompt: config.userPrompt || '',
    numSubmitters,
    submitterConfigs,
    validatorModel: config.validatorModel || '',
    validatorProvider,
    validatorOpenrouterProvider,
    validatorOpenrouterReasoningEffort,
    validatorLmStudioFallback,
    validatorSuperchargeEnabled,
    validatorSuperchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(config.validatorSuperchargeAcceptanceDepth),
    validatorTemperature,
    validatorMaxCallSeconds: normalizeRoleMaxCallSeconds(config.validatorMaxCallSeconds),
    validatorContextSize: config.validatorContextSize ?? DEFAULT_CONTEXT_WINDOW,
    validatorMaxOutput,
    assistantModel: config.assistantModel || config.validatorModel || '',
    assistantProvider: config.assistantProvider || validatorProvider,
    assistantOpenrouterProvider: config.assistantOpenrouterProvider || null,
    assistantOpenrouterReasoningEffort: normalizeOpenRouterReasoningEffort(config.assistantOpenrouterReasoningEffort || validatorOpenrouterReasoningEffort, config.assistantProvider || validatorProvider),
    assistantLmStudioFallback: config.assistantLmStudioFallback || null,
    assistantContextSize: config.assistantContextSize || config.validatorContextSize || DEFAULT_CONTEXT_WINDOW,
    assistantMaxOutput: config.assistantMaxOutput || validatorMaxOutput,
    assistantSuperchargeEnabled: Boolean(config.assistantSuperchargeEnabled),
    assistantSuperchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(config.assistantSuperchargeAcceptanceDepth ?? config.validatorSuperchargeAcceptanceDepth),
    assistantTemperature: normalizeRoleTemperature(config.assistantTemperature),
    assistantMaxCallSeconds: normalizeRoleMaxCallSeconds(config.assistantMaxCallSeconds),
    freeOnly,
    freeModelLooping,
    freeModelAutoSelector,
    modelProviders,
  });

  const applyAggregatorRawSettings = (rawSettings, { updateRawText = true } = {}) => {
    if (!Array.isArray(rawSettings.submitterConfigs) || rawSettings.submitterConfigs.length < 1) {
      throw new Error('submitterConfigs must contain 1-10 configured roles');
    }
    const nextNumSubmitters = Number(rawSettings.numSubmitters);
    if (!Number.isInteger(nextNumSubmitters) || nextNumSubmitters < 1 || nextNumSubmitters > 10) {
      throw new Error('numSubmitters must be an integer from 1 to 10');
    }
    if (rawSettings.submitterConfigs.length !== nextNumSubmitters) {
      throw new Error('numSubmitters must match the number of submitterConfigs');
    }
    const nextSubmitters = rawSettings.submitterConfigs.map((item, index) => ({
          ...item,
          submitterId: index + 1,
          openrouterReasoningEffort: normalizeOpenRouterReasoningEffort(item.openrouterReasoningEffort, item.provider),
          superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(item.superchargeAcceptanceDepth),
          temperature: normalizeRoleTemperature(item.temperature),
          maxCallSeconds: normalizeRoleMaxCallSeconds(item.maxCallSeconds),
        }));
    const nextValidatorProvider = rawSettings.validatorProvider || 'lm_studio';
    const nextValidatorOpenrouterProvider = rawSettings.validatorOpenrouterProvider || null;
    const nextValidatorOpenrouterReasoningEffort = normalizeOpenRouterReasoningEffort(rawSettings.validatorOpenrouterReasoningEffort, rawSettings.validatorProvider);
    const nextValidatorLmStudioFallback = rawSettings.validatorLmStudioFallback || null;
    const nextValidatorSuperchargeEnabled = Boolean(rawSettings.validatorSuperchargeEnabled);
    const nextValidatorSuperchargeAcceptanceDepth = normalizeSuperchargeAcceptanceDepth(rawSettings.validatorSuperchargeAcceptanceDepth);
    const nextValidatorTemperature = normalizeRoleTemperature(rawSettings.validatorTemperature);
    const nextValidatorContextSize = rawSettings.validatorContextSize ?? DEFAULT_CONTEXT_WINDOW;
    const nextValidatorMaxOutput = rawSettings.validatorMaxOutput ?? DEFAULT_MAX_OUTPUT_TOKENS;
    const nextModelProviders = rawSettings.modelProviders || {};

    setNumSubmitters(nextNumSubmitters);
    setSubmitterConfigs(nextSubmitters);
    submitterConfigsRef.current = nextSubmitters;
    setValidatorProvider(nextValidatorProvider);
    setValidatorOpenrouterProvider(nextValidatorOpenrouterProvider);
    setValidatorOpenrouterReasoningEffort(nextValidatorOpenrouterReasoningEffort);
    setValidatorLmStudioFallback(nextValidatorLmStudioFallback);
    setValidatorSuperchargeEnabled(nextValidatorSuperchargeEnabled);
    setValidatorTemperature(nextValidatorTemperature);
    setValidatorMaxOutput(nextValidatorMaxOutput);
    setFreeOnly(rawSettings.freeOnly ?? false);
    setFreeModelLooping(rawSettings.freeModelLooping ?? false);
    setFreeModelAutoSelector(rawSettings.freeModelAutoSelector ?? false);
    setModelProviders(nextModelProviders);
    openRouterAPI
      .setFreeModelSettings(rawSettings.freeModelLooping ?? false, rawSettings.freeModelAutoSelector ?? false)
      .catch(() => {});

    const hasRawUserPrompt = Object.prototype.hasOwnProperty.call(rawSettings, 'userPrompt');
    const nextConfig = {
      ...config,
      userPrompt: hasRawUserPrompt ? (rawSettings.userPrompt || '') : (config.userPrompt || ''),
      submitterConfigs: nextSubmitters,
      validatorModel: rawSettings.validatorModel || '',
      validatorProvider: nextValidatorProvider,
      validatorOpenrouterProvider: nextValidatorOpenrouterProvider,
      validatorOpenrouterReasoningEffort: nextValidatorOpenrouterReasoningEffort,
      validatorLmStudioFallback: nextValidatorLmStudioFallback,
      validatorSuperchargeEnabled: nextValidatorSuperchargeEnabled,
      validatorSuperchargeAcceptanceDepth: nextValidatorSuperchargeAcceptanceDepth,
      validatorTemperature: nextValidatorTemperature,
      validatorMaxCallSeconds: normalizeRoleMaxCallSeconds(rawSettings.validatorMaxCallSeconds),
      validatorContextSize: nextValidatorContextSize,
      validatorMaxOutput: nextValidatorMaxOutput,
      assistantModel: rawSettings.assistantModel || rawSettings.validatorModel || '',
      assistantProvider: rawSettings.assistantProvider || nextValidatorProvider,
      assistantOpenrouterProvider: rawSettings.assistantOpenrouterProvider || null,
      assistantOpenrouterReasoningEffort: normalizeOpenRouterReasoningEffort(rawSettings.assistantOpenrouterReasoningEffort || rawSettings.validatorOpenrouterReasoningEffort, rawSettings.assistantProvider || rawSettings.validatorProvider),
      assistantLmStudioFallback: rawSettings.assistantLmStudioFallback || null,
      assistantContextSize: rawSettings.assistantContextSize || nextValidatorContextSize,
      assistantMaxOutput: rawSettings.assistantMaxOutput || nextValidatorMaxOutput,
      assistantSuperchargeEnabled: Boolean(rawSettings.assistantSuperchargeEnabled),
      assistantSuperchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(rawSettings.assistantSuperchargeAcceptanceDepth ?? rawSettings.validatorSuperchargeAcceptanceDepth),
      assistantTemperature: normalizeRoleTemperature(rawSettings.assistantTemperature),
      assistantMaxCallSeconds: normalizeRoleMaxCallSeconds(rawSettings.assistantMaxCallSeconds),
    };
    setConfig(nextConfig);

    if (updateRawText) {
      setRawSettingsText(formatRawSettings({
        ...rawSettings,
        ...nextConfig,
        numSubmitters: nextNumSubmitters,
        freeOnly: rawSettings.freeOnly ?? false,
        validatorOpenrouterReasoningEffort: nextValidatorOpenrouterReasoningEffort,
        validatorSuperchargeEnabled: nextValidatorSuperchargeEnabled,
        validatorSuperchargeAcceptanceDepth: nextValidatorSuperchargeAcceptanceDepth,
        freeModelLooping: rawSettings.freeModelLooping ?? false,
        freeModelAutoSelector: rawSettings.freeModelAutoSelector ?? false,
        modelProviders: nextModelProviders,
      }));
    }
  };

  const handleRawEditToggle = (checked) => {
    if (checked) {
      const currentSettings = getAggregatorRawSettings();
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
      applyAggregatorRawSettings(guiSettingsBeforeRaw, { updateRawText: false });
    }
    setRawSettingsMessage('');
    setEditRawSettings(false);
  };

  const saveRawSettings = () => {
    try {
      const parsed = JSON.parse(rawSettingsText);
      applyAggregatorRawSettings(parsed);
      setRawSettingsMessage('Saved raw settings.');
    } catch (error) {
      setRawSettingsMessage(`Invalid JSON: ${error.message}`);
    }
  };

  return (
    <div className="autonomous-settings-layout">
      <HighlightedModelsSidebar />
      <div className="autonomous-settings">
          <div className="settings-header-row">
            <h2>Aggregator Settings</h2>
            {saveMessage && (
              <div className="save-message">
                {saveMessage}
              </div>
            )}
          </div>
          <CloudProviderModelErrors modelErrors={cloudProviders.modelErrors} />

      {/* OpenRouter Status Banner */}
      {!hasOpenRouterKey && (
        <div className="openrouter-banner">
          <p className="openrouter-banner__text">
            <strong>💡 OpenRouter Available:</strong> Set your OpenRouter API key in the header to enable cloud model selection for any role.
          </p>
        </div>
      )}

      {loading ? (
        <div>Loading models...</div>
      ) : lmStudioEnabled && lmStudioModels.length === 0 && !hasOpenRouterKey ? (
        <div className="error-text">
          <p>No models found. Make sure LM Studio is running on http://127.0.0.1:1234 or configure OpenRouter.</p>
          <button onClick={fetchModels} className="secondary">Retry</button>
        </div>
      ) : !lmStudioEnabled && !hasOpenRouterKey ? (
        <div className="error-text">
          <p>This deployment disables LM Studio. Set an OpenRouter API key in the header to configure models.</p>
        </div>
      ) : (
        <>
          <div className="model-refresh-controls">
            {lmStudioEnabled && (
              <button onClick={fetchModels} className="secondary">
                Refresh LM Studio Models
              </button>
            )}
            {hasOpenRouterKey && (
              <>
                <button onClick={() => fetchOpenRouterModels(freeOnly)} className="secondary" disabled={loadingOpenRouter}>
                  {loadingOpenRouter ? 'Loading...' : 'Refresh OpenRouter Models'}
                </button>
                <OpenRouterFreeModelsControl
                  checked={freeOnly}
                  onChange={setFreeOnly}
                />
              </>
            )}
            {developerModeEnabled && (
              <>
              {hasOpenRouterKey && <span className="model-refresh-controls__divider" aria-hidden="true" />}
              <label className="settings-checkbox-label model-refresh-controls__toggle">
                <input
                  type="checkbox"
                  checked={editRawSettings}
                  onChange={(e) => handleRawEditToggle(e.target.checked)}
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
            />
          ) : (
            <>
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
                  type="button"
                  className="copy-btn"
                  onClick={() => applyToAll(1)}
                  title="Copy Main Submitter settings to all others"
                >
                  Copy Main to All
                </button>
              )}
            </div>
            
            {submitterConfigs.map((cfg, idx) => (
              (() => {
                const effectiveProvider = lmStudioEnabled ? cfg.provider : 'openrouter';
                return (
              <div 
                key={cfg.submitterId}
                className={`submitter-config-section${effectiveProvider === 'openrouter' ? ' role-config-card--openrouter-orange' : ''}`}
              >
                <h5 className={effectiveProvider === 'openrouter' ? 'card-title--orange' : ''}>
                  <span className="role-title-with-badges">
                    <span>{idx === 0 ? 'Submitter 1 (Main Submitter)' : `Submitter ${idx + 1}`}</span>
                    {idx === 0 && <ProofStrengthBadge />}
                  </span>
                  {effectiveProvider === 'openrouter' && <span className="provider-badge-inline">[OpenRouter]</span>}
                </h5>

                  <AdvancedLast
                    selector={(
                      <AggregatorModelSelector
                        roleName={`Submitter ${idx + 1}`}
                        isRunning={isRunning}
                        provider={cfg.provider}
                        modelId={cfg.modelId}
                        openrouterProvider={cfg.openrouterProvider}
                        openrouterReasoningEffort={cfg.openrouterReasoningEffort}
                        lmStudioFallbackId={cfg.lmStudioFallbackId}
                        onProviderChange={(p) => updateSubmitterConfig(cfg.submitterId, 'provider', p)}
                        onModelChange={(m) => handleSubmitterModelChange(cfg.submitterId, m)}
                        onOpenrouterProviderChange={(p) => handleSubmitterOpenRouterProviderChange(cfg.submitterId, p)}
                        onOpenrouterReasoningEffortChange={(effort) => updateSubmitterConfig(cfg.submitterId, 'openrouterReasoningEffort', effort)}
                        onFallbackChange={(f) => updateSubmitterConfig(cfg.submitterId, 'lmStudioFallbackId', f)}
                        temperature={cfg.temperature}
                        onTemperatureChange={(value) => updateSubmitterConfig(cfg.submitterId, 'temperature', value)}
                        maxCallSeconds={cfg.maxCallSeconds}
                        onMaxCallSecondsChange={(value) => updateSubmitterConfig(cfg.submitterId, 'maxCallSeconds', value)}
                        showDuplicateTemperatureNote={submitterConfigs.length > 1}
                        temperatureVariant={submitterTemperatureVariants[idx] || 0}
                        lmStudioEnabled={lmStudioEnabled}
                        hasOpenRouterKey={hasOpenRouterKey}
                        lmStudioModels={lmStudioModels}
                        openRouterModels={openRouterModels}
                        oauthModelsByProvider={oauthModelsByProvider}
                        configuredOAuthProviders={configuredOAuthProviders}
                        oauthStatusByProvider={oauthStatusByProvider}
                        modelProviders={modelProviders}
                      />
                    )}
                  >

                    <div className="settings-row">
                      <label>Context Window</label>
                      <input
                        type="number"
                        value={cfg.contextWindow}
                        onChange={(e) => updateSubmitterConfig(cfg.submitterId, 'contextWindow', parseInt(e.target.value))}
                        min="4096"
                        max="50000000"
                        step="1024"
                      />
                      <TokenCountNote provider={cfg.provider} modelId={cfg.modelId} contextWindow={cfg.contextWindow} />
                    </div>

                    <div className="settings-row">
                      <label>Max Output Tokens</label>
                      <input
                        type="number"
                        value={cfg.maxOutputTokens}
                        onChange={(e) => updateSubmitterConfig(cfg.submitterId, 'maxOutputTokens', parseInt(e.target.value))}
                        min="1000"
                        max="50000000"
                        step="1000"
                      />
                    </div>

                    <SuperchargeControl
                      enabled={Boolean(cfg.superchargeEnabled)}
                      depth={cfg.superchargeAcceptanceDepth}
                      idPrefix={`aggregator-submitter-${cfg.submitterId}-supercharge`}
                      onEnabledChange={(checked) => updateSubmitterConfig(cfg.submitterId, 'superchargeEnabled', checked)}
                      onDepthChange={(value) => updateSubmitterConfig(cfg.submitterId, 'superchargeAcceptanceDepth', value)}
                    />
                  </AdvancedLast>
              </div>
                );
              })()
            ))}
          </div>

          {/* Validator Configuration (Single) */}
          <div className="settings-group">
            <h4>Validator (Single Instance)</h4>
            <p className="settings-info">
              Only one validator is allowed to maintain a single Markov chain evolution of the database.
            </p>

            <div
              className={`submitter-config-section${validatorProvider === 'openrouter' ? ' role-config-card--openrouter-orange' : ''}`}
              style={{ borderColor: validatorProvider === 'openrouter' ? undefined : '#ff6b6b' }}
            >
              <h5 className={validatorProvider === 'openrouter' ? 'card-title--orange' : ''} style={validatorProvider === 'openrouter' ? undefined : { color: '#ff6b6b' }}>
                Validator
                {validatorProvider === 'openrouter' && <span className="provider-badge-inline">[OpenRouter]</span>}
              </h5>

              <AdvancedLast
                selector={(
                  <AggregatorModelSelector
                    isRunning={isRunning}
                    provider={validatorProvider}
                    modelId={config.validatorModel}
                    openrouterProvider={validatorOpenrouterProvider}
                    openrouterReasoningEffort={validatorOpenrouterReasoningEffort}
                    lmStudioFallbackId={validatorLmStudioFallback}
                    onProviderChange={updateValidatorProvider}
                    onModelChange={handleValidatorModelChange}
                    onOpenrouterProviderChange={handleValidatorOpenRouterProviderChange}
                    onOpenrouterReasoningEffortChange={(effort) => {
                      const normalized = normalizeOpenRouterReasoningEffort(effort, validatorProvider);
                      setValidatorOpenrouterReasoningEffort(normalized);
                      setConfig({ ...config, validatorOpenrouterReasoningEffort: normalized });
                    }}
                    onFallbackChange={(f) => {
                      setValidatorLmStudioFallback(f);
                      setConfig({ ...config, validatorLmStudioFallback: f });
                    }}
                    temperature={validatorTemperature}
                    onTemperatureChange={(value) => {
                      setValidatorTemperature(value);
                      setConfig({ ...config, validatorTemperature: value });
                    }}
                    maxCallSeconds={config.validatorMaxCallSeconds}
                    onMaxCallSecondsChange={(value) => setConfig({ ...config, validatorMaxCallSeconds: value })}
                    label="Validator Model"
                    roleName="Validator"
                    lmStudioEnabled={lmStudioEnabled}
                    hasOpenRouterKey={hasOpenRouterKey}
                    lmStudioModels={lmStudioModels}
                    openRouterModels={openRouterModels}
                    oauthModelsByProvider={oauthModelsByProvider}
                    configuredOAuthProviders={configuredOAuthProviders}
                    oauthStatusByProvider={oauthStatusByProvider}
                    modelProviders={modelProviders}
                  />
                )}
              >

                <div className="settings-row">
                  <label>Context Window</label>
                  <input
                    type="number"
                    value={config.validatorContextSize}
                    onChange={(e) => {
                      const parsed = parseInt(e.target.value);
                      setConfig({ ...config, validatorContextSize: isNaN(parsed) ? '' : parsed });
                    }}
                    min="4096"
                    max="50000000"
                    step="1024"
                  />
                  <TokenCountNote
                    provider={validatorProvider}
                    modelId={config.validatorModel}
                    contextWindow={config.validatorContextSize}
                  />
                </div>

                <div className="settings-row">
                  <label>
                    Max Output Tokens{' '}
                    <HelpTooltip
                      label="Learn about validator max output tokens"
                      anchorClassName="help-tooltip-anchor--inline"
                      buttonContent="?"
                    >
                      Uses the max output token setting you enter here. OpenRouter and Codex selections auto-fill from provider metadata when available.
                    </HelpTooltip>
                  </label>
                  <input
                    type="number"
                    value={validatorMaxOutput}
                    onChange={(e) => {
                      const parsed = parseInt(e.target.value);
                      const value = isNaN(parsed) ? '' : parsed;
                      setValidatorMaxOutput(value);
                      setConfig({ ...config, validatorMaxOutput: value });
                    }}
                    min="1000"
                    max="50000000"
                    step="1000"
                  />
                </div>

                <SuperchargeControl
                  enabled={validatorSuperchargeEnabled}
                  depth={config.validatorSuperchargeAcceptanceDepth}
                  idPrefix="aggregator-validator-supercharge"
                  onEnabledChange={(checked) => {
                    setValidatorSuperchargeEnabled(checked);
                    setConfig({ ...config, validatorSuperchargeEnabled: checked });
                  }}
                  onDepthChange={(value) => setConfig({ ...config, validatorSuperchargeAcceptanceDepth: value })}
                />
              </AdvancedLast>
            </div>
          </div>

          <div className="settings-group">
            <h4>Assistant</h4>
            <p className="settings-info">
              Runs in parallel during brainstorming and proof work to retrieve up to 7 relevant verified proof-memory supports from Session History Memory and SyntheticLib4 when enabled. Validators and critique phases never receive Assistant context.
            </p>
            <div
              className={`submitter-config-section${(config.assistantProvider || validatorProvider) === 'openrouter' ? ' role-config-card--openrouter-orange' : ''}`}
              aria-disabled={!assistantMemoryEnabled}
              style={!assistantMemoryEnabled ? { opacity: 0.55, pointerEvents: 'none' } : undefined}
            >
              <h5 className={(config.assistantProvider || validatorProvider) === 'openrouter' ? 'card-title--orange' : ''}>
                Assistant
                {(config.assistantProvider || validatorProvider) === 'openrouter' && <span className="provider-badge-inline">[OpenRouter]</span>}
              </h5>
              {!assistantMemoryEnabled && (
                <p className="settings-hint">
                  Assistant requires Session History Memory. Enable it from Connectivity to edit or run this role.
                </p>
              )}
              <fieldset disabled={!assistantMemoryEnabled} style={{ border: 0, margin: 0, padding: 0, minWidth: 0 }}>
                <AdvancedLast
                  selector={(
                    <AggregatorModelSelector
                      isRunning={isRunning}
                      provider={config.assistantProvider || validatorProvider}
                      modelId={config.assistantModel || config.validatorModel || ''}
                      openrouterProvider={config.assistantOpenrouterProvider || null}
                      openrouterReasoningEffort={config.assistantOpenrouterReasoningEffort || validatorOpenrouterReasoningEffort}
                      lmStudioFallbackId={config.assistantLmStudioFallback || null}
                      temperature={config.assistantTemperature}
                      onTemperatureChange={(value) => setConfig({ ...config, assistantTemperature: value })}
                      maxCallSeconds={config.assistantMaxCallSeconds}
                      onMaxCallSecondsChange={(value) => setConfig({ ...config, assistantMaxCallSeconds: value })}
                      onProviderChange={(provider) => setConfig({
                        ...config,
                        assistantProvider: provider,
                        assistantModel: '',
                        assistantOpenrouterProvider: null,
                        assistantOpenrouterReasoningEffort: DEFAULT_OPENROUTER_REASONING_EFFORT,
                        assistantLmStudioFallback: null,
                      })}
                      onModelChange={async (modelId) => {
                        const next = {
                          ...config,
                          assistantModel: modelId,
                          assistantOpenrouterProvider: null,
                          assistantOpenrouterReasoningEffort: DEFAULT_OPENROUTER_REASONING_EFFORT,
                        };
                        const provider = config.assistantProvider || validatorProvider;
                        if (modelId && (provider === 'openrouter' || isCloudAccessProvider(provider))) {
                          const autoSettings = provider === 'openrouter'
                            ? await getAutoSettingsForModel(modelId, null)
                            : getCloudAccessAutoSettingsForModel(provider, modelId);
                          if (autoSettings?.contextWindowKnown) next.assistantContextSize = autoSettings.contextWindow;
                          if (autoSettings?.outputCapKnown) next.assistantMaxOutput = autoSettings.maxOutputTokens;
                        }
                        setConfig(next);
                      }}
                      onOpenrouterProviderChange={async (providerName) => {
                        const next = { ...config, assistantOpenrouterProvider: providerName };
                        if (config.assistantModel) {
                          const autoSettings = await getAutoSettingsForModel(config.assistantModel, providerName);
                          if (autoSettings?.contextWindowKnown) next.assistantContextSize = autoSettings.contextWindow;
                          if (autoSettings?.outputCapKnown) next.assistantMaxOutput = autoSettings.maxOutputTokens;
                        }
                        setConfig(next);
                      }}
                      onOpenrouterReasoningEffortChange={(effort) => setConfig({
                        ...config,
                        assistantOpenrouterReasoningEffort: normalizeOpenRouterReasoningEffort(effort, config.assistantProvider || validatorProvider),
                      })}
                      onFallbackChange={(fallback) => setConfig({ ...config, assistantLmStudioFallback: fallback })}
                      label="Assistant Model"
                      roleName="Assistant"
                      lmStudioEnabled={lmStudioEnabled}
                      hasOpenRouterKey={hasOpenRouterKey}
                      lmStudioModels={lmStudioModels}
                      openRouterModels={openRouterModels}
                      oauthModelsByProvider={oauthModelsByProvider}
                      configuredOAuthProviders={configuredOAuthProviders}
                      oauthStatusByProvider={oauthStatusByProvider}
                      modelProviders={modelProviders}
                    />
                  )}
                >
                  <div className="settings-row">
                    <label>Context Window</label>
                    <input
                      type="number"
                      value={config.assistantContextSize || config.validatorContextSize || DEFAULT_CONTEXT_WINDOW}
                      onChange={(e) => setConfig({ ...config, assistantContextSize: parseInt(e.target.value) || '' })}
                      min="4096"
                      max="50000000"
                      step="1024"
                    />
                    <TokenCountNote
                      provider={config.assistantProvider || validatorProvider}
                      modelId={config.assistantModel || config.validatorModel || ''}
                      contextWindow={config.assistantContextSize || config.validatorContextSize}
                    />
                  </div>
                  <div className="settings-row">
                    <label>Max Output Tokens</label>
                    <input
                      type="number"
                      value={config.assistantMaxOutput || validatorMaxOutput}
                      onChange={(e) => setConfig({ ...config, assistantMaxOutput: parseInt(e.target.value) || '' })}
                      min="1000"
                      max="50000000"
                      step="1000"
                    />
                  </div>
                  <SuperchargeControl
                    enabled={Boolean(config.assistantSuperchargeEnabled)}
                    depth={config.assistantSuperchargeAcceptanceDepth ?? config.validatorSuperchargeAcceptanceDepth}
                    idPrefix="aggregator-assistant-supercharge"
                    onEnabledChange={(checked) => setConfig({ ...config, assistantSuperchargeEnabled: checked })}
                    onDepthChange={(value) => setConfig({ ...config, assistantSuperchargeAcceptanceDepth: value })}
                  />
                </AdvancedLast>
              </fieldset>
            </div>
          </div>

          {hasOpenRouterKey && (
            <div className="settings-group">
              <h4>OpenRouter Fallback</h4>
              <p className="settings-info">
                Fallback behavior for OpenRouter free-model rate limits.
              </p>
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
            </>
          )}
        </>
      )}

      {/* Current Configuration Summary */}
      <div className="settings-panel mt-1">
        <h3>Current Configuration Summary</h3>
        <pre className="config-summary-pre">
          {JSON.stringify({
            numSubmitters: submitterConfigs.length,
            submitterConfigs: submitterConfigs.map(s => ({
              id: s.submitterId,
              provider: s.provider,
              model: s.modelId?.split('/').pop() || 'Not selected',
              host: s.provider === 'openrouter' ? (s.openrouterProvider || 'Auto') : 'N/A',
              fallback: s.provider === 'openrouter' ? (s.lmStudioFallbackId?.split('/').pop() || 'None') : 'N/A',
              context: s.contextWindow,
              maxOutput: s.maxOutputTokens,
              supercharge: Boolean(s.superchargeEnabled),
              superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(s.superchargeAcceptanceDepth)
            })),
            validator: {
              provider: validatorProvider,
              model: config.validatorModel?.split('/').pop() || 'Not selected',
              host: validatorProvider === 'openrouter' ? (validatorOpenrouterProvider || 'Auto') : 'N/A',
              fallback: validatorProvider === 'openrouter' ? (validatorLmStudioFallback?.split('/').pop() || 'None') : 'N/A',
              context: config.validatorContextSize,
              maxOutput: validatorMaxOutput,
              supercharge: validatorSuperchargeEnabled,
              superchargeAcceptanceDepth: normalizeSuperchargeAcceptanceDepth(config.validatorSuperchargeAcceptanceDepth)
            },
            uploadedFiles: config.uploadedFiles?.length || 0
          }, null, 2)}
        </pre>
      </div>
      </div>
    </div>
  );
}
