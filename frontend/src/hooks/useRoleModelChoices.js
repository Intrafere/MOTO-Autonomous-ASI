import { useCallback, useEffect, useRef, useState } from 'react';
import { api, openRouterAPI } from '../services/api';
import useCloudAccessProviders from './useCloudAccessProviders';
import { refreshOpenRouterCredentialState } from '../utils/credentialProviderRefresh';
import { isCloudAccessProvider } from '../utils/oauthProviders';
import {
  computeCloudProviderAutoSettings,
  computeOpenRouterAutoSettings,
  findOpenRouterModel,
  hasEndpointMetadata,
  normalizeProviderData,
} from '../utils/openRouterSelection';

// Same provider, model and OpenRouter host: limits auto-filled for one fit the other.
export function sameModelRoute(left = {}, right = {}) {
  return left.provider === right.provider
    && left.modelId === right.modelId
    && (left.openrouterProvider || null) === (right.openrouterProvider || null);
}

// A newly chosen OpenRouter or cloud-provider model whose limits can be auto-filled.
export function shouldAutoFillRole(previous = {}, next = {}) {
  return (next.provider === 'openrouter' || isCloudAccessProvider(next.provider))
    && Boolean(next.modelId)
    && !sameModelRoute(previous, next);
}

// Model lists and limit auto-fill for a standalone RoleModelEditor (one outside the
// big settings panels): LM Studio and OpenRouter models, every registry cloud
// provider's models, and OpenRouter host metadata kept in memory only.
export default function useRoleModelChoices({
  capabilities,
  credentialStatusRefreshToken = 0,
  logContext = 'settings',
} = {}) {
  const lmStudioEnabled = capabilities?.lmStudioEnabled !== false;
  const [lmStudioModels, setLmStudioModels] = useState([]);
  const [openRouterModels, setOpenRouterModels] = useState([]);
  const [hasOpenRouterKey, setHasOpenRouterKey] = useState(false);
  const [modelProviders, setModelProviders] = useState({});
  const mountedRef = useRef(false);
  const openRouterModelsRef = useRef(openRouterModels);
  const modelProvidersRef = useRef(modelProviders);
  openRouterModelsRef.current = openRouterModels;

  const cloudProviders = useCloudAccessProviders({
    capabilities,
    refreshToken: credentialStatusRefreshToken,
    logContext,
  });
  const cloudProvidersRef = useRef(cloudProviders);
  cloudProvidersRef.current = cloudProviders;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    let isCurrent = true;
    const loadOpenRouter = async () => {
      try {
        const status = await openRouterAPI.getApiKeyStatus();
        if (!isCurrent) return;
        const hasKey = Boolean(status?.has_key);
        setHasOpenRouterKey(hasKey);
        if (hasKey) {
          const result = await openRouterAPI.getModels(null, false);
          if (isCurrent) {
            setOpenRouterModels(result?.models || []);
          }
        }
      } catch (error) {
        console.error(`Failed to load OpenRouter state for ${logContext}:`, error);
      }
    };
    const loadLmStudio = async () => {
      if (!lmStudioEnabled) return;
      try {
        const result = await api.getModels();
        if (isCurrent) {
          setLmStudioModels(Array.isArray(result?.models) ? result.models : (Array.isArray(result) ? result : []));
        }
      } catch (error) {
        console.error(`Failed to load LM Studio models for ${logContext}:`, error);
      }
    };
    loadOpenRouter();
    loadLmStudio();
    return () => {
      isCurrent = false;
    };
  }, [lmStudioEnabled, logContext]);

  useEffect(() => {
    if (credentialStatusRefreshToken <= 0) {
      return undefined;
    }
    let isCurrent = true;
    refreshOpenRouterCredentialState({
      freeOnly: false,
      setHasOpenRouterKey,
      setOpenRouterModels,
      shouldApply: () => isCurrent,
      logContext,
    });
    return () => {
      isCurrent = false;
    };
  }, [credentialStatusRefreshToken, logContext]);

  // Endpoint metadata is reused only when it carries endpoints.
  const fetchProvidersForModel = useCallback(async (modelId) => {
    const cached = modelProvidersRef.current[modelId];
    if (hasEndpointMetadata(cached)) {
      return cached;
    }
    try {
      const result = await openRouterAPI.getProviders(modelId);
      const data = normalizeProviderData(result);
      if (hasEndpointMetadata(result) && mountedRef.current) {
        modelProvidersRef.current = { ...modelProvidersRef.current, [modelId]: data };
        setModelProviders(modelProvidersRef.current);
      }
      return data;
    } catch (error) {
      console.error(`Failed to fetch OpenRouter hosts for ${logContext}:`, error);
      return null;
    }
  }, [logContext]);

  // Context window and max output from known model metadata only (null when unknown).
  const computeAutoSettings = useCallback(async (config) => {
    if (config.provider === 'openrouter') {
      const model = findOpenRouterModel(openRouterModelsRef.current, config.modelId);
      if (!model) return null;
      const providerData = await fetchProvidersForModel(config.modelId);
      return computeOpenRouterAutoSettings(model, providerData, config.openrouterProvider || null);
    }
    if (isCloudAccessProvider(config.provider)) {
      const model = cloudProvidersRef.current.modelsFor(config.provider).find((item) => item.id === config.modelId);
      return model ? computeCloudProviderAutoSettings(config.provider, model) : null;
    }
    return null;
  }, [fetchProvidersForModel]);

  return {
    lmStudioEnabled,
    lmStudioModels,
    openRouterModels,
    hasOpenRouterKey,
    modelProviders,
    cloudProviders,
    computeAutoSettings,
  };
}
