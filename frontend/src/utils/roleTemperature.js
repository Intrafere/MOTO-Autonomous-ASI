// Per-role temperature. null means "Default": MOTO sends no temperature, so the
// provider uses the model's own default. A number is sent exactly (0 to 2).
// Requests always carry the saved value: the backend leaves it out on routes
// that take none and still uses it if the role falls back to a local model.
import { getCloudAccessProvider } from './oauthProviders';

export const ROLE_TEMPERATURE_MIN = 0;
export const ROLE_TEMPERATURE_MAX = 2;
export const ROLE_TEMPERATURE_STEP = 0.1;
// The standard default temperature of the major providers. Offered when
// switching a role from Default to Custom and the model publishes no default of
// its own, and named in the Default choice for such models.
export const ROLE_TEMPERATURE_FALLBACK_START = 1;

export function formatTemperature(value) {
  return Number.isInteger(value) ? value.toFixed(1) : String(value);
}

// Text after "Default" in every temperature control: the model's published
// default when it reports one, otherwise that none was found and the standard.
export function defaultTemperatureDescription(publishedDefault) {
  return publishedDefault !== null && publishedDefault !== undefined
    ? `model default ${formatTemperature(publishedDefault)}`
    : `none published, standard ${formatTemperature(ROLE_TEMPERATURE_FALLBACK_START)}`;
}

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
  // Set per model in its endpoint setup (OpenAI-compatible endpoints); the third
  // argument is then the selected model record.
  const metadata = temperature.perModel ? openRouterModel?.provider_metadata : null;
  if (metadata?.supports_temperature === false) {
    return {
      supported: false,
      reason: metadata.temperature_unsupported_reason || 'This model is set up as not accepting a temperature.',
      publishedDefault: null,
    };
  }
  return { supported: true, reason: '', publishedDefault: null };
}

// Mirrors backend/shared/role_temperature.py: duplicate submitters running the
// same model are spread from an anchor (the role's temperature, else the
// published default, else 1.0) by +0.1, -0.1, +0.2, -0.2, ..., staying in 0 to 2.
export function spreadTemperature(anchor, variant) {
  const base = Math.min(ROLE_TEMPERATURE_MAX, Math.max(ROLE_TEMPERATURE_MIN, Number(anchor)));
  const round = (value) => Math.round(value * 100) / 100;
  if (!(variant > 0)) {
    return round(base);
  }
  let found = 0;
  let last = base;
  const maxSteps = Math.round((ROLE_TEMPERATURE_MAX - ROLE_TEMPERATURE_MIN) / ROLE_TEMPERATURE_STEP);
  for (let step = 1; step <= maxSteps; step += 1) {
    for (const sign of [1, -1]) {
      const value = round(base + sign * step * ROLE_TEMPERATURE_STEP);
      if (value >= ROLE_TEMPERATURE_MIN && value <= ROLE_TEMPERATURE_MAX) {
        found += 1;
        last = value;
        if (found === variant) {
          return value;
        }
      }
    }
  }
  return last;
}

function duplicateModelKey(config) {
  const provider = String(config?.provider || '');
  let model = String(config?.modelId || '').trim();
  if (provider === 'lm_studio') {
    const match = /^(.+):(\d+)$/.exec(model);
    if (match) {
      model = match[1];
    }
  }
  const host = String(config?.openrouterProvider || '');
  return JSON.stringify([provider, model, host, normalizeRoleTemperature(config?.temperature)]);
}

// Spread variant of each submitter config, in order: the first copy of a model
// keeps 0 (its own setting), each later copy of the same model gets 1, 2, 3, ...
export function duplicateTemperatureVariants(configs) {
  const seen = new Map();
  return (configs || []).map((config) => {
    const key = duplicateModelKey(config);
    const variant = seen.get(key) || 0;
    seen.set(key, variant + 1);
    return variant;
  });
}
