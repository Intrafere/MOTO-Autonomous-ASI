// Per-role temperature. null means "Default": MOTO sends no temperature, so the
// provider uses the model's own default. A number is sent exactly (0 to 2).
// Requests always carry the saved value: the backend leaves it out on routes
// that take none and still uses it if the role falls back to a local model.
import { getCloudAccessProvider } from './oauthProviders';

export const ROLE_TEMPERATURE_MIN = 0;
export const ROLE_TEMPERATURE_MAX = 2;
export const ROLE_TEMPERATURE_STEP = 0.1;
// Starting value offered when switching a role from Default to Custom and the
// model publishes no default of its own.
export const ROLE_TEMPERATURE_FALLBACK_START = 1;

export function normalizeRoleTemperature(value) {
  if (value === null || value === undefined || typeof value === 'boolean') {
    return null;
  }
  const text = typeof value === 'number' ? null : String(value).trim();
  if (text === '') {
    return null;
  }
  const number = text === null ? value : Number(text);
  if (!Number.isFinite(number)) {
    return null;
  }
  const clamped = Math.min(ROLE_TEMPERATURE_MAX, Math.max(ROLE_TEMPERATURE_MIN, number));
  return Math.round(clamped * 100) / 100;
}

function publishedDefaultTemperature(openRouterModel) {
  const value = openRouterModel?.default_parameters?.temperature;
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

// Whether a role's route accepts a temperature setting, why not, and the model's
// published default when OpenRouter reports one.
export function roleTemperatureSupport(provider, modelId, openRouterModel = null) {
  if (provider === 'openrouter') {
    const parameters = openRouterModel?.supported_parameters;
    const publishedDefault = publishedDefaultTemperature(openRouterModel);
    if (Array.isArray(parameters) && !parameters.includes('temperature')) {
      const name = openRouterModel?.name || modelId || 'This model';
      return {
        supported: false,
        reason: `${name} on OpenRouter does not accept a temperature setting.`,
        publishedDefault,
      };
    }
    return { supported: true, reason: '', publishedDefault };
  }
  const temperature = getCloudAccessProvider(provider)?.temperature;
  if (!temperature) {
    return { supported: true, reason: '', publishedDefault: null };
  }
  if (!temperature.supported) {
    return { supported: false, reason: temperature.reason, publishedDefault: null };
  }
  if (temperature.unsupportedModelPattern?.test(String(modelId || ''))) {
    return { supported: false, reason: temperature.reason, publishedDefault: null };
  }
  return { supported: true, reason: '', publishedDefault: null };
}
