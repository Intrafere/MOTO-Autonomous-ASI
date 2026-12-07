import React, { useState, useEffect, useRef } from 'react';
import { boostAPI, openRouterAPI } from '../services/api';
import {
  computeOpenRouterAutoSettings,
  DEFAULT_CONTEXT_WINDOW,
  DEFAULT_MAX_OUTPUT_TOKENS,
  DEFAULT_OPENROUTER_REASONING_EFFORT,
  findOpenRouterModel,
  formatOpenRouterProviderLabel,
  getOpenRouterProviderTitle,
  getProviderNames,
  getReasoningSupportInfo,
  normalizeOpenRouterReasoningEffort,
  OPENROUTER_REASONING_EFFORT_OPTIONS,
} from '../utils/openRouterSelection';
import SecretInput from './SecretInput';
import RoleAdvancedSettings from './RoleAdvancedSettings';
import { normalizeRoleTemperature } from '../utils/roleTemperature';
import './BoostControlModal.css';

const BOOST_SETTINGS_STORAGE_KEY = 'boost_modal_settings';

export default function BoostControlModal({
  isOpen,
  onClose,
  capabilities,
}) {
  const [apiKey, setApiKey] = useState('');
  const [boostModel, setBoostModel] = useState('');
  const [selectedProvider, setSelectedProvider] = useState('');
  const [reasoningEffort, setReasoningEffort] = useState(DEFAULT_OPENROUTER_REASONING_EFFORT);
  const [temperature, setTemperature] = useState(null);
  const [contextWindow, setContextWindow] = useState(DEFAULT_CONTEXT_WINDOW);
  const [maxOutputTokens, setMaxOutputTokens] = useState(DEFAULT_MAX_OUTPUT_TOKENS);
  const [models, setModels] = useState([]);
  const [providerData, setProviderData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadingProviders, setLoadingProviders] = useState(false);
  const [testing, setTesting] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [boostStatus, setBoostStatus] = useState(null);
  const [freeOnly, setFreeOnly] = useState(false);
  const [hasGlobalKey, setHasGlobalKey] = useState(false);
  
  // Track mouse down position to prevent closing on text selection drag
  const mouseDownTargetRef = useRef(null);

  const hasAvailableKey = Boolean(apiKey.trim() || hasGlobalKey);
  const providers = getProviderNames(providerData);
  const reasoningInfo = getReasoningSupportInfo(providerData, selectedProvider || null);
  const lmStudioEnabled = capabilities?.lmStudioEnabled !== false;
  
  // Load saved settings from localStorage on mount
  useEffect(() => {
    try {
      const saved = localStorage.getItem(BOOST_SETTINGS_STORAGE_KEY);
      if (saved) {
        const settings = JSON.parse(saved);
        if (settings.boostModel) setBoostModel(settings.boostModel);
        if (settings.selectedProvider) setSelectedProvider(settings.selectedProvider);
        if (settings.reasoningEffort) setReasoningEffort(normalizeOpenRouterReasoningEffort(settings.reasoningEffort));
        setTemperature(normalizeRoleTemperature(settings.temperature));
        if (settings.contextWindow) setContextWindow(settings.contextWindow);
        if (settings.maxOutputTokens) setMaxOutputTokens(settings.maxOutputTokens);
        if (settings.freeOnly !== undefined) setFreeOnly(settings.freeOnly);
      }
    } catch (e) {
      console.error('Failed to load boost settings from localStorage:', e);
    }
  }, []);
  
  // Save settings to localStorage whenever they change
  useEffect(() => {
    // Only save if we have meaningful values (not initial empty state)
    if (boostModel || selectedProvider || reasoningEffort !== DEFAULT_OPENROUTER_REASONING_EFFORT || temperature !== null || contextWindow !== DEFAULT_CONTEXT_WINDOW || maxOutputTokens !== DEFAULT_MAX_OUTPUT_TOKENS || freeOnly) {
      try {
        const settings = {
          boostModel,
          selectedProvider,
          reasoningEffort,
          temperature,
          contextWindow,
          maxOutputTokens,
          freeOnly
        };
        localStorage.setItem(BOOST_SETTINGS_STORAGE_KEY, JSON.stringify(settings));
      } catch (e) {
        console.error('Failed to save boost settings to localStorage:', e);
      }
    }
  }, [boostModel, selectedProvider, reasoningEffort, temperature, contextWindow, maxOutputTokens, freeOnly]);

  const fetchProviders = async (modelId, keyOverride = undefined) => {
    if (!modelId) {
      setProviderData(null);
      return null;
    }

    const effectiveKey = keyOverride === undefined ? apiKey.trim() : keyOverride;

    setLoadingProviders(true);
    try {
      const response = await boostAPI.getModelProviders(effectiveKey || null, modelId);
      const nextProviderData = {
        providers: response.providers || [],
        endpoints: response.endpoints || [],
      };
      setProviderData(nextProviderData);
      return nextProviderData;
    } catch (error) {
      console.error('Failed to fetch providers:', error);
      setProviderData(null);
      return null;
    } finally {
      setLoadingProviders(false);
    }
  };

  const getAutoSettingsForModel = async (modelId, selectedProvider = null, keyOverride = undefined) => {
    const model = findOpenRouterModel(models, modelId);
    if (!model) {
      console.debug('[BoostAutoFill] model not in loaded models list, skipping auto-fill', { modelId });
      return null;
    }

    const nextProviderData = await fetchProviders(modelId, keyOverride);
    const autoSettings = computeOpenRouterAutoSettings(model, nextProviderData, selectedProvider);
    if (autoSettings) {
      console.debug('[BoostAutoFill] computed auto-settings', {
        modelId,
        selectedProvider,
        source: autoSettings.source,
        contextWindow: autoSettings.contextWindow,
        maxOutputTokens: autoSettings.maxOutputTokens,
        warnings: autoSettings.warnings,
      });
    }
    return autoSettings;
  };

  const fetchBoostStatus = async (keyOverride = undefined) => {
    const effectiveKey = keyOverride === undefined ? apiKey.trim() : keyOverride;

    try {
      const response = await boostAPI.getStatus();
      if (response.status) {
        setBoostStatus(response.status);
        if (response.status.enabled) {
          // Boost is enabled - use backend values (they're authoritative)
          setBoostModel(response.status.model_id);
          setSelectedProvider(response.status.provider || '');
          setReasoningEffort(normalizeOpenRouterReasoningEffort(response.status.reasoning_effort));
          setTemperature(normalizeRoleTemperature(response.status.temperature));
          setContextWindow(response.status.context_window);
          setMaxOutputTokens(response.status.max_output_tokens);
          if (response.status.model_id) {
            await fetchProviders(response.status.model_id, effectiveKey);
          }
          
          // Also save to localStorage so settings persist even if backend restarts
          try {
            const settings = {
              boostModel: response.status.model_id,
              selectedProvider: response.status.provider || '',
              reasoningEffort: normalizeOpenRouterReasoningEffort(response.status.reasoning_effort),
              temperature: normalizeRoleTemperature(response.status.temperature),
              contextWindow: response.status.context_window,
              maxOutputTokens: response.status.max_output_tokens,
              freeOnly
            };
            localStorage.setItem(BOOST_SETTINGS_STORAGE_KEY, JSON.stringify(settings));
          } catch (e) {
            console.error('Failed to sync boost settings to localStorage:', e);
          }
        } else {
          setProviderData(null);
          // Boost not enabled - localStorage values are already loaded in useEffect
        }
      }
    } catch (error) {
      console.error('Failed to fetch boost status:', error);
    }
  };

  // Handle model selection change
  const handleModelChange = async (modelId) => {
    setBoostModel(modelId);
    setSelectedProvider(''); // Reset provider when model changes
    setReasoningEffort(DEFAULT_OPENROUTER_REASONING_EFFORT);
    if (modelId) {
      const autoSettings = await getAutoSettingsForModel(modelId, null);
      if (autoSettings) {
        if (autoSettings.contextWindowKnown) {
          setContextWindow(autoSettings.contextWindow);
        }
        if (autoSettings.outputCapKnown) {
          setMaxOutputTokens(autoSettings.maxOutputTokens);
        }
        if (autoSettings.warnings && autoSettings.warnings.length > 0) {
          console.warn('[BoostAutoFill] auto-settings fallback used:', autoSettings.warnings);
        }
      }
    } else {
      setProviderData(null);
    }
  };

  const fetchModels = async (
    freeFilter = freeOnly,
    { silent = false, keyOverride = undefined } = {}
  ) => {
    const effectiveKey = keyOverride === undefined ? apiKey.trim() : keyOverride;

    setLoading(true);
    if (!silent) {
      setError('');
      setSuccess('');
    }

    try {
      const response = await boostAPI.getOpenRouterModels(effectiveKey || null);
      if (response.models) {
        const filtered = freeFilter
          ? response.models.filter(model => model.pricing && model.pricing.prompt === '0' && model.pricing.completion === '0')
          : response.models;
        setModels(filtered);
        if (boostModel) {
          await fetchProviders(boostModel, effectiveKey);
        }
        if (!silent) {
          setSuccess(`Models loaded successfully (${filtered.length} ${freeFilter ? 'free ' : ''}models)`);
        }
      }
    } catch (error) {
      if (!silent) {
        setError(error.message || 'Failed to fetch models');
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!isOpen) {
      return;
    }

    const initializeModal = async () => {
      setApiKey('');
      setError('');
      setSuccess('');

      let useGlobalKey = false;
      try {
        let keyStatus = await openRouterAPI.getApiKeyStatus();
        if (keyStatus.has_key && keyStatus.validation_state !== 'valid') {
          keyStatus = await openRouterAPI.validateCurrentApiKey();
        }
        useGlobalKey = Boolean(keyStatus.has_key && keyStatus.validation_state === 'valid');
        setHasGlobalKey(useGlobalKey);
      } catch (error) {
        console.error('Failed to check OpenRouter key status for boost modal:', error);
        setHasGlobalKey(false);
      }

      const preferredKey = null;
      await fetchBoostStatus(preferredKey);

      if (useGlobalKey) {
        await fetchModels(freeOnly, { silent: true, keyOverride: preferredKey });
      } else {
        setModels([]);
      }
    };

    initializeModal();
  }, [isOpen]);

  // Refetch models when free-only toggle changes
  useEffect(() => {
    if (isOpen && hasAvailableKey && models.length > 0) {
      fetchModels(freeOnly, { silent: true });
    }
  }, [freeOnly]);

  const testConnection = async () => {
    if (!hasAvailableKey) {
      setError('Please enter an API key or use an active OpenRouter key');
      return;
    }

    const effectiveKey = apiKey.trim() || null;
    const usingGlobalKey = !apiKey.trim() && hasGlobalKey;

    setTesting(true);
    setError('');
    setSuccess('');

    try {
      if (usingGlobalKey) {
        await openRouterAPI.validateCurrentApiKey();
      } else {
        await openRouterAPI.testConnection(effectiveKey);
      }
      setSuccess(`✓ Authenticated successfully${usingGlobalKey ? ' using the active OpenRouter key' : ''}.`);
      await fetchModels(freeOnly, { silent: true, keyOverride: effectiveKey });
    } catch (error) {
      setError(error.message || 'Connection failed');
    } finally {
      setTesting(false);
    }
  };

  const enableBoost = async () => {
    if (!boostModel) {
      setError('Please select a model');
      return;
    }

    const trimmedApiKey = apiKey.trim();

    setLoading(true);
    setError('');
    setSuccess('');

    try {
      const config = {
        enabled: true,
        openrouter_api_key: trimmedApiKey,
        boost_model_id: boostModel,
        boost_provider: selectedProvider || null,
        boost_reasoning_effort: reasoningEffort,
        boost_temperature: normalizeRoleTemperature(temperature),
        boost_context_window: contextWindow,
        boost_max_output_tokens: maxOutputTokens
      };

      // Check if boost is already enabled - if so, use update endpoint instead
      const isBoostCurrentlyEnabled = boostStatus && boostStatus.enabled;
      
      let response;
      if (isBoostCurrentlyEnabled) {
        // Boost already enabled - update model seamlessly (preserves boost state)
        response = await boostAPI.updateModel(config);
        
        if (response.success) {
          setApiKey('');
          setSuccess(`✓ Boost model updated! State preserved: ${response.preserved_state.boost_next_count} next calls`);
          await fetchBoostStatus();
          
          // REMOVED: Auto-close modal - user wants it to stay open
          // Modal stays open so user can continue configuring boost settings
        }
      } else {
        // Boost not enabled - use enable endpoint
        response = await boostAPI.enable(config);
        
        if (response.success) {
          setApiKey('');
          setSuccess('✓ Boost enabled successfully!');
          await fetchBoostStatus();
          
          // REMOVED: Auto-close modal - user wants it to stay open
          // Modal stays open so user can continue configuring boost settings
        }
      }
    } catch (error) {
      setError(error.message || 'Failed to enable boost');
    } finally {
      setLoading(false);
    }
  };

  const disableBoost = async () => {
    setLoading(true);
    setError('');
    setSuccess('');

    try {
      const response = await boostAPI.disable();
      
      if (response.success) {
        setSuccess('✓ Boost disabled');
        await fetchBoostStatus();
        
        // REMOVED: Auto-close modal - user wants it to stay open
        // Modal stays open so user can re-enable or configure boost settings
      }
    } catch (error) {
      setError(error.message || 'Failed to disable boost');
    } finally {
      setLoading(false);
    }
  };

  // Handle overlay click - only close if mousedown AND mouseup both happened on overlay
  // This prevents closing when user drags to select text in inputs
  const handleOverlayMouseDown = (e) => {
    mouseDownTargetRef.current = e.target;
  };

  const handleClose = () => {
    setApiKey('');
    setError('');
    setSuccess('');
    onClose();
  };
  
  const handleOverlayClick = (e) => {
    // Only close if both mousedown and click happened on the overlay itself
    if (e.target === e.currentTarget && mouseDownTargetRef.current === e.currentTarget) {
      handleClose();
    }
    mouseDownTargetRef.current = null;
  };

  if (!isOpen) return null;

  return (
    <div 
      className="modal-overlay" 
      onMouseDown={handleOverlayMouseDown}
      onClick={handleOverlayClick}
    >
      <div className="boost-modal">
        <div className="modal-header">
          <h2>API Boost Configuration</h2>
          <button className="close-btn" onClick={handleClose}>×</button>
        </div>

        <div className="modal-body">
          {boostStatus && boostStatus.enabled && (
            <div className="boost-status-banner enabled">
              <span>✓ Boost Active</span>
              <span className="boost-model">{boostStatus.model_id}</span>
              {boostStatus.provider ? (
                <span className="boost-provider">via {boostStatus.provider}</span>
              ) : (
                <span className="boost-provider auto-route">auto-routing</span>
              )}
              <span className="boost-tasks">{boostStatus.boosted_task_count} tasks boosted</span>
            </div>
          )}

          {boostStatus && !boostStatus.enabled && (
            <div className="boost-status-banner disabled">
              <span>Boost Disabled</span>
            </div>
          )}

          <div className="boost-form-group">
            <label htmlFor="boost-openrouter-api-key">OpenRouter API Key</label>
            <SecretInput
              id="boost-openrouter-api-key"
              name="moto-boost-openrouter-api-key"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="sk-or-..."
              disabled={loading}
            />
            <small>Leave this blank to reuse the active OpenRouter key, or paste a different key just for boost.</small>
          </div>

          <div className="boost-button-group">
            <button 
              onClick={testConnection} 
              disabled={testing || !hasAvailableKey}
              className="secondary"
            >
              {testing ? 'Testing...' : 'Test Connection'}
            </button>
            <button 
              onClick={() => fetchModels(freeOnly)} 
              disabled={loading || !hasAvailableKey}
              className="secondary"
            >
              {loading ? 'Loading...' : 'Load Models'}
            </button>
            <label style={{ display: 'inline-flex', alignItems: 'center', marginLeft: '1rem', fontSize: '0.9rem' }}>
              <input
                type="checkbox"
                checked={freeOnly}
                onChange={(e) => setFreeOnly(e.target.checked)}
                style={{ marginRight: '0.5rem' }}
              />
              Show only free models
            </label>
          </div>

          <div className="boost-form-group">
            <label>Boost Model</label>
            <select
              value={boostModel}
              onChange={(e) => handleModelChange(e.target.value)}
              disabled={loading || models.length === 0}
            >
              <option value="">Select a model...</option>
              {models.map(model => (
                <option key={model.id} value={model.id}>
                  {model.id}
                </option>
              ))}
            </select>
            {models.length === 0 && (
              <small>Models load automatically when an OpenRouter key is active. Use "Load Models" to refresh.</small>
            )}
          </div>

          {boostModel && (
            <div className="boost-form-group">
              <label>Provider</label>
              <select
                className="openrouter-host-provider-select"
                value={selectedProvider}
                title={getOpenRouterProviderTitle(selectedProvider)}
                onChange={async (e) => {
                  const providerName = e.target.value;
                  setSelectedProvider(providerName);
                  const autoSettings = await getAutoSettingsForModel(boostModel, providerName || null);
                  if (autoSettings) {
                    if (autoSettings.contextWindowKnown) {
                      setContextWindow(autoSettings.contextWindow);
                    }
                    if (autoSettings.outputCapKnown) {
                      setMaxOutputTokens(autoSettings.maxOutputTokens);
                    }
                  }
                }}
                disabled={loading || loadingProviders}
              >
                <option value="">Default (OpenRouter chooses)</option>
                {providers.map(provider => (
                  <option key={provider} value={provider} title={getOpenRouterProviderTitle(provider)}>
                    {formatOpenRouterProviderLabel(provider)}
                  </option>
                ))}
              </select>
              {loadingProviders && (
                <small>Loading providers...</small>
              )}
              {!loadingProviders && providers.length === 0 && boostModel && (
                <small>No specific providers available - OpenRouter will auto-route</small>
              )}
              {!loadingProviders && providers.length > 0 && (
                <small>Select a specific provider or leave as default</small>
              )}
            </div>
          )}


          <div className="form-row">
            <div className="boost-form-group">
              <label>Context Window</label>
              <input
                type="number"
                value={contextWindow}
                onChange={(e) => {
                  const parsed = parseInt(e.target.value, 10);
                  if (Number.isFinite(parsed) && parsed > 0) {
                    setContextWindow(parsed);
                  }
                }}
                min="4096"
                max="50000000"
                step="1024"
                disabled={loading}
              />
            </div>

            <div className="boost-form-group">
              <label>Max Output Tokens</label>
              <input
                type="number"
                value={maxOutputTokens}
                onChange={(e) => {
                  const parsed = parseInt(e.target.value, 10);
                  if (Number.isFinite(parsed) && parsed > 0) {
                    setMaxOutputTokens(parsed);
                  }
                }}
                min="1000"
                max="50000000"
                step="1000"
                disabled={loading}
              />
            </div>
          </div>

          {boostModel && (
            <RoleAdvancedSettings
              roleName="Boost"
              temperature={temperature}
              onTemperatureChange={setTemperature}
              provider="openrouter"
              modelId={boostModel}
              openRouterModel={findOpenRouterModel(models, boostModel)}
              disabled={loading}
              localFallbackAvailable={false}
            >
              <div className="boost-form-group">
                <label>Reasoning Effort</label>
                <select
                  value={normalizeOpenRouterReasoningEffort(reasoningEffort)}
                  onChange={(e) => setReasoningEffort(e.target.value)}
                  disabled={loading}
                >
                  {OPENROUTER_REASONING_EFFORT_OPTIONS.map(option => (
                    <option key={option.value} value={option.value}>{option.label}</option>
                  ))}
                </select>
                <small>
                  {reasoningInfo.hasEndpointMetadata && !reasoningInfo.supportsReasoning
                    ? 'This selected provider does not advertise reasoning support; OpenRouter may ignore the setting.'
                    : 'Auto sends OpenRouter max reasoning effort by default.'}
                </small>
              </div>
            </RoleAdvancedSettings>
          )}

          {error && (
            <div className="message error">
              {error}
            </div>
          )}

          {success && (
            <div className="message success">
              {success}
            </div>
          )}

          <div className="info-box">
            <h4>How API Boost Works</h4>
            <ul>
              <li>Click tasks in the MOTO Workflow panel to toggle boost</li>
              <li>Boosted tasks use your selected OpenRouter model and optional host provider</li>
              <li>Supercharge is enabled per role in each settings panel; when Boost also applies, all 5 Supercharge calls use this Boost model</li>
              <li>
                {lmStudioEnabled
                  ? 'If boost credits or provider capacity fail, the task falls back to its primary model path for that call'
                  : 'If boost credits or provider capacity fail, the task falls back to its primary hosted model path for that call'}
              </li>
              <li>You can toggle which tasks use the boost at any time</li>
            </ul>
          </div>
        </div>

        <div className="modal-footer">
          {boostStatus && boostStatus.enabled ? (
            <>
              <button 
                onClick={enableBoost} 
                disabled={loading || !boostModel}
                className="primary"
                title="Update boost model (preserves boost_next_count and categories)"
              >
                {loading ? 'Updating...' : 'Update Model'}
              </button>
              <button 
                onClick={disableBoost} 
                disabled={loading}
                className="danger"
              >
                {loading ? 'Disabling...' : 'Disable Boost'}
              </button>
            </>
          ) : (
            <button 
              onClick={enableBoost} 
              disabled={loading || !boostModel}
              className="primary"
            >
              {loading ? 'Enabling...' : 'Enable Boost'}
            </button>
          )}
          <button onClick={handleClose} className="secondary">
            Close
          </button>
        </div>
      </div>
    </div>
  );
}

