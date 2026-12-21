/**
 * API service for backend communication
 */

import { getCloudAccessProvider } from '../utils/oauthProviders';
import { AUTO_TRANSLATE_NAME } from '../hooks/useAutoTranslate';
import { normalizeSuperchargeAcceptanceDepth } from '../utils/superchargeDepth';

const API_BASE = import.meta.env.VITE_MOTO_API_BASE || '/api';
const PROOF_STATUS_READY_CACHE_MS = 5000;
const PROOF_STATUS_STARTING_CACHE_MS = 30000;

let proofStatusCache = null;
let proofStatusCacheTime = 0;
let proofStatusInFlight = null;

export const API_ERROR_KINDS = Object.freeze({
  BACKEND_UNAVAILABLE: 'backend_unavailable',
  STALE_TOKEN: 'stale_token',
  BACKEND_VALIDATION: 'backend_validation',
  CONFLICT: 'conflict',
  AMBIGUOUS_RUN: 'ambiguous_run',
  OLD_CONTRACT: 'old_contract',
  AMBIGUOUS_TRANSPORT: 'ambiguous_transport',
  BACKEND_RESPONSE: 'backend_response',
});

export class MotoApiError extends Error {
  constructor(message, { kind, status = null, details = null, cause = null } = {}) {
    super(message, cause ? { cause } : undefined);
    this.name = 'MotoApiError';
    this.kind = kind || API_ERROR_KINDS.BACKEND_RESPONSE;
    this.status = status;
    this.details = details;
  }
}

function isProofStatusStartingUp(status) {
  const version = (status?.lean4_version || status?.lean_version || '').trim();
  return Boolean(status?.lean4_enabled && (!version || !status?.workspace_ready));
}

function getProofStatusCacheMs(status) {
  return isProofStatusStartingUp(status)
    ? PROOF_STATUS_STARTING_CACHE_MS
    : PROOF_STATUS_READY_CACHE_MS;
}

function rememberProofStatus(status) {
  proofStatusCache = status;
  proofStatusCacheTime = Date.now();
  return status;
}

function withProofScope(path, scope) {
  if (!scope || scope === 'autonomous') {
    return path;
  }
  const separator = path.includes('?') ? '&' : '?';
  return `${path}${separator}scope=${encodeURIComponent(scope)}`;
}

// Address one Autonomous session's store (an earlier Director episode). No
// session ID keeps the route on the active session, exactly as before.
function withSessionId(path, sessionId) {
  if (!sessionId) {
    return path;
  }
  const separator = path.includes('?') ? '&' : '?';
  return `${path}${separator}session_id=${encodeURIComponent(sessionId)}`;
}

function sessionProofPath(path, scope, sessionId) {
  return withSessionId(withProofScope(path, scope), sessionId);
}

/**
 * Extract the most useful human-readable message from a non-ok fetch Response.
 *
 * The backend returns FastAPI-style `{ "detail": "..." }` on errors, but:
 *   - `detail` may be a string, or a list/object (e.g. 422 validation errors)
 *   - proxies / dev servers can return HTML or empty bodies on 502/504
 *   - `response.json()` throws on any non-JSON body, which is how the old
 *     wrappers ended up surfacing a generic "Failed to ..." fallback even
 *     when the backend had a perfectly clear error to report
 *
 * Returns a string containing the HTTP status + the best available reason.
 */
async function extractErrorMessage(response, fallbackMessage) {
  const status = response.status;
  const statusText = response.statusText || '';
  const prefix = `HTTP ${status}${statusText ? ` ${statusText}` : ''}`;

  let bodyText = '';
  try {
    bodyText = await response.text();
  } catch {
    return `${prefix} (no response body): ${fallbackMessage}`;
  }

  if (!bodyText.trim()) {
    return `${prefix}: ${fallbackMessage}`;
  }

  let parsed = null;
  try {
    parsed = JSON.parse(bodyText);
  } catch {
    const snippet = bodyText.trim().slice(0, 500);
    return `${prefix}: ${snippet || fallbackMessage}`;
  }

  let detail = parsed && typeof parsed === 'object' ? parsed.detail : null;
  if (detail == null && parsed && typeof parsed === 'object') {
    detail = parsed.message || parsed.error || null;
  }

  if (typeof detail === 'string' && detail.trim()) {
    return `${prefix}: ${detail.trim()}`;
  }
  if (Array.isArray(detail)) {
    const formattedDetails = detail
      .map((item) => {
        if (!item || typeof item !== 'object') {
          return String(item || '').trim();
        }
        const location = Array.isArray(item.loc)
          ? item.loc.filter((part) => part !== 'body').join('.')
          : '';
        const message = String(item.msg || item.message || '').trim();
        const type = String(item.type || '').trim();
        return [location, message || type].filter(Boolean).join(': ');
      })
      .filter(Boolean)
      .join('; ');
    if (formattedDetails) {
      return `${prefix}: ${formattedDetails}`;
    }
  }
  if (detail != null) {
    try {
      return `${prefix}: ${JSON.stringify(detail)}`;
    } catch {
      // fall through to fallback
    }
  }
  return `${prefix}: ${fallbackMessage}`;
}

/**
 * Throw an Error whose `.message` is the most informative reason we can
 * synthesize from a non-ok Response. Attaches `.status` and `.body` so callers
 * can inspect them programmatically.
 */
async function throwFromResponse(response, fallbackMessage, options = {}) {
  const message = await extractErrorMessage(response, fallbackMessage);
  let kind = API_ERROR_KINDS.BACKEND_RESPONSE;
  if (response.status === 401) {
    kind = API_ERROR_KINDS.STALE_TOKEN;
  } else if (response.status === 409) {
    kind = /ambiguous|multiple (?:matching )?(?:proof )?runs?/i.test(message)
      ? API_ERROR_KINDS.AMBIGUOUS_RUN
      : API_ERROR_KINDS.CONFLICT;
  } else if (
    options.contractEndpoint
    && (response.status === 404 || response.status === 405 || response.status === 501)
  ) {
    kind = API_ERROR_KINDS.OLD_CONTRACT;
  } else if (response.status === 400 || response.status === 422) {
    kind = API_ERROR_KINDS.BACKEND_VALIDATION;
  }
  throw new MotoApiError(message, {
    kind,
    status: response.status,
    details: message,
  });
}

const PROOF_RUN_MODES = new Set(['one_round', 'loop_with_pruning']);

function proofRunContractError(message) {
  return new MotoApiError(message, {
    kind: API_ERROR_KINDS.OLD_CONTRACT,
    details: 'Update the MOTO backend, then reload this page.',
  });
}

export function buildProofSourceKey(scope = 'autonomous', sourceType, sourceId) {
  return `${scope || 'autonomous'}:${sourceType || ''}:${sourceId || ''}`;
}

export function normalizeProofRunSnapshot(value, fallback = {}) {
  const snapshot = value?.run || value?.proof_run || value;
  if (!snapshot || typeof snapshot !== 'object' || Array.isArray(snapshot)) {
    throw proofRunContractError('The backend returned an unsupported proof-run response.');
  }
  const proofRunId = snapshot.proof_run_id;
  const sourceType = snapshot.source_type || fallback.sourceType;
  const sourceId = snapshot.source_id || fallback.sourceId;
  if (!proofRunId || !sourceType || !sourceId) {
    throw proofRunContractError('The backend proof-run response is missing run or source identity.');
  }
  const runMode = snapshot.run_mode || fallback.runMode || 'one_round';
  if (!PROOF_RUN_MODES.has(runMode)) {
    throw proofRunContractError(`The backend returned an unsupported proof run mode: ${runMode}.`);
  }
  const generation = Number(snapshot.lifecycle_generation ?? snapshot.generation ?? 1);
  const scope = snapshot.scope || fallback.scope || 'autonomous';
  return {
    ...snapshot,
    proof_run_id: String(proofRunId),
    run_mode: runMode,
    scope,
    source_type: sourceType,
    source_id: String(sourceId),
    lifecycle_generation: Number.isFinite(generation) && generation > 0 ? generation : 1,
    status: snapshot.status || (snapshot.queued ? 'queued' : 'unknown'),
    unbounded: snapshot.unbounded ?? runMode === 'loop_with_pruning',
    source_key: buildProofSourceKey(
      scope,
      sourceType,
      String(sourceId),
    ),
  };
}

export function normalizeProofRunList(value) {
  const rawRuns = Array.isArray(value)
    ? value
    : (value?.runs || value?.proof_runs || value?.items);
  if (!Array.isArray(rawRuns)) {
    throw proofRunContractError('This backend does not expose proof-run discovery in the expected format.');
  }
  return {
    runs: rawRuns.map((run) => normalizeProofRunSnapshot(run)),
    next_cursor: value?.next_cursor ?? null,
  };
}

async function requestProofRunJson(path, options, fallbackMessage) {
  try {
    const response = await fetch(`${API_BASE}${path}`, options);
    if (!response.ok) {
      await throwFromResponse(response, fallbackMessage, { contractEndpoint: true });
    }
    return await response.json();
  } catch (error) {
    if (error instanceof MotoApiError) throw error;
    const method = String(options?.method || 'GET').toUpperCase();
    throw new MotoApiError(
      ['GET', 'HEAD', 'OPTIONS'].includes(method)
        ? `${fallbackMessage}: backend unavailable`
        : `${fallbackMessage}: the outcome is unknown; refresh proof runs before retrying`,
      {
        kind: ['GET', 'HEAD', 'OPTIONS'].includes(method)
          ? API_ERROR_KINDS.BACKEND_UNAVAILABLE
          : API_ERROR_KINDS.AMBIGUOUS_TRANSPORT,
        cause: error,
      },
    );
  }
}

export async function requestJson(url, options = {}, fallbackMessage = 'Backend request failed') {
  const method = String(options.method || 'GET').toUpperCase();
  try {
    const response = await fetch(url, options);
    if (!response.ok) {
      await throwFromResponse(response, fallbackMessage);
    }
    return await response.json();
  } catch (error) {
    if (error instanceof MotoApiError) {
      throw error;
    }
    const isMutation = !['GET', 'HEAD', 'OPTIONS'].includes(method);
    throw new MotoApiError(
      isMutation
        ? `${fallbackMessage}: the request outcome is unknown because the backend response was not received`
        : `${fallbackMessage}: backend unavailable`,
      {
        kind: isMutation
          ? API_ERROR_KINDS.AMBIGUOUS_TRANSPORT
          : API_ERROR_KINDS.BACKEND_UNAVAILABLE,
        cause: error,
      },
    );
  }
}

// Aggregator API
export const api = {
  async get(path) {
    if (/^https?:\/\//i.test(path)) {
      const response = await fetch(path);
      if (!response.ok) throw new Error(`Failed to fetch ${path}`);
      return response.json();
    }
    const base = API_BASE.replace(/\/$/, '');
    const normalizedPath = path.startsWith('/api/')
      ? (base.endsWith('/api') ? path.slice(4) : path)
      : (path.startsWith('/') ? path : `/${path}`);
    const url = `${base}${normalizedPath}`;
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Failed to fetch ${path}`);
    return response.json();
  },

  // Get available models from LM Studio
  async getModels() {
    const response = await fetch(`${API_BASE}/aggregator/models`);
    if (!response.ok) throw new Error('Failed to fetch models');
    return response.json();
  },

  // Get shared runtime feature flags and build identity
  async getFeatures() {
    const response = await fetch(`${API_BASE}/features`);
    if (!response.ok) throw new Error('Failed to fetch features');
    return response.json();
  },

  // Get update notice written by the launcher (if any)
  async getUpdateNotice() {
    const response = await fetch(`${API_BASE}/update-notice`);
    if (!response.ok) return { update_available: false };
    return response.json();
  },

  async startPull() {
    const response = await fetch(`${API_BASE}/update/pull`, { method: 'POST' });
    if (!response.ok) throw new Error('Failed to start pull');
    return response.json();
  },

  async getPullStatus() {
    const response = await fetch(`${API_BASE}/update/pull-status`);
    if (!response.ok) throw new Error('Failed to get pull status');
    return response.json();
  },

  // Start aggregator
  async startAggregator(config) {
    return requestJson(`${API_BASE}/aggregator/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    }, 'Failed to start aggregator');
  },

  // Stop aggregator
  async stopAggregator() {
    return requestJson(`${API_BASE}/aggregator/stop`, {
      method: 'POST',
    }, 'Failed to stop aggregator');
  },

  // Get status
  async getStatus() {
    return requestJson(`${API_BASE}/aggregator/status`, {}, 'Failed to get aggregator status');
  },

  async getAggregatorPrompt() {
    const response = await fetch(`${API_BASE}/aggregator/prompt`);
    if (!response.ok) throw new Error('Failed to get aggregator prompt');
    return response.json();
  },

  // Get results
  async getResults() {
    const response = await fetch(`${API_BASE}/aggregator/results`);
    if (!response.ok) throw new Error('Failed to get results');
    return response.json();
  },

  // Save results
  async saveResults() {
    const response = await fetch(`${API_BASE}/aggregator/save-results`, {
      method: 'POST',
    });
    if (!response.ok) throw new Error('Failed to save results');
    return response.json();
  },

  // Clear all submissions
  async clearAllSubmissions() {
    const response = await fetch(`${API_BASE}/aggregator/clear-all`, {
      method: 'POST',
    });
    if (!response.ok) {
      await throwFromResponse(response, 'Failed to clear submissions');
    }
    return response.json();
  },

  // Upload file
  async uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);
    
    const response = await fetch(`${API_BASE}/aggregator/upload-file`, {
      method: 'POST',
      body: formData,
    });
    if (!response.ok) {
      await throwFromResponse(response, 'Failed to upload file');
    }
    return response.json();
  },

  async deleteUploadedFile(filename) {
    const response = await fetch(`${API_BASE}/aggregator/upload-file/${encodeURIComponent(filename)}`, {
      method: 'DELETE',
    });
    if (!response.ok) {
      await throwFromResponse(response, 'Failed to remove uploaded file');
    }
    return response.json();
  },

  // Get aggregator settings
  async getSettings() {
    const response = await fetch(`${API_BASE}/aggregator/settings`);
    if (!response.ok) throw new Error('Failed to fetch settings');
    return { data: await response.json() };
  },
  
  // Wolfram Alpha API
  async getWolframStatus() {
    const response = await fetch(`${API_BASE}/compiler/wolfram/status`);
    if (!response.ok) throw new Error('Failed to get Wolfram Alpha status');
    return response.json();
  },
  
  async setWolframApiKey(apiKey) {
    const response = await fetch(`${API_BASE}/compiler/wolfram/set-api-key`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ api_key: apiKey }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to set Wolfram Alpha API key');
    return response.json();
  },
  
  async clearWolframApiKey() {
    const response = await fetch(`${API_BASE}/compiler/wolfram/api-key`, {
      method: 'DELETE',
    });
    if (!response.ok) throw new Error('Failed to clear Wolfram Alpha API key');
    return response.json();
  },
  
  async testWolframQuery(request) {
    const response = await fetch(`${API_BASE}/compiler/wolfram/test-query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    if (!response.ok) throw new Error('Failed to test Wolfram Alpha query');
    return response.json();
  },
};

// Export aggregatorAPI as alias for backward compatibility
export const aggregatorAPI = api;

// Compiler API
export const compilerAPI = {
  // Get available models (reuse from main API)
  async getModels() {
    const response = await fetch(`${API_BASE}/aggregator/models`);
    if (!response.ok) throw new Error('Failed to fetch models');
    return { data: await response.json() };
  },

  // Start compiler
  async start(config) {
    const data = await requestJson(`${API_BASE}/compiler/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    }, 'Failed to start compiler');
    return { data };
  },

  // Test models compatibility
  async testModels(config) {
    const response = await fetch(`${API_BASE}/compiler/test-models`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    if (!response.ok) throw new Error('Failed to test models');
    return { data: await response.json() };
  },

  // Stop compiler
  async stop() {
    const data = await requestJson(`${API_BASE}/compiler/stop`, {
      method: 'POST',
    }, 'Failed to stop compiler');
    return { data };
  },

  // Get status
  async getStatus() {
    const data = await requestJson(`${API_BASE}/compiler/status`, {}, 'Failed to get compiler status');
    return { data };
  },

  async getPrompt() {
    const response = await fetch(`${API_BASE}/compiler/prompt`);
    if (!response.ok) throw new Error('Failed to get compiler prompt');
    return { data: await response.json() };
  },

  // Get paper
  async getPaper() {
    const response = await fetch(`${API_BASE}/compiler/paper`);
    if (!response.ok) throw new Error('Failed to get paper');
    return { data: await response.json() };
  },

  // Get outline
  async getOutline() {
    const response = await fetch(`${API_BASE}/compiler/outline`);
    if (!response.ok) throw new Error('Failed to get outline');
    return { data: await response.json() };
  },

  // Save paper
  async savePaper() {
    const response = await fetch(`${API_BASE}/compiler/save-paper`, {
      method: 'POST',
    });
    if (!response.ok) throw new Error('Failed to save paper');
    return { data: await response.json() };
  },

  // Get metrics
  async getMetrics() {
    const response = await fetch(`${API_BASE}/compiler/metrics`);
    if (!response.ok) throw new Error('Failed to get metrics');
    return { data: await response.json() };
  },

  // Clear paper
  async clearPaper() {
    const response = await fetch(`${API_BASE}/compiler/clear-paper?confirm=true`, {
      method: 'POST',
    });
    if (!response.ok) {
      await throwFromResponse(response, 'Failed to clear paper');
    }
    return { data: await response.json() };
  },

  // ============================================================
  // Paper Critique API (Validator Critique Feature)
  // ============================================================

  // Generate a critique for the current compiler paper
  async generateCritique(customPrompt = null, validatorConfig = null) {
    const body = { custom_prompt: customPrompt };
    if (validatorConfig) {
      body.validator_model = validatorConfig.validator_model;
      body.validator_context_window = validatorConfig.validator_context_window;
      body.validator_max_tokens = validatorConfig.validator_max_tokens;
      body.validator_provider = validatorConfig.validator_provider;
      body.validator_openrouter_provider = validatorConfig.validator_openrouter_provider;
      body.validator_openrouter_reasoning_effort = validatorConfig.validator_openrouter_reasoning_effort || 'auto';
      body.validator_supercharge_enabled = Boolean(validatorConfig.validator_supercharge_enabled);
      body.validator_supercharge_acceptance_depth = normalizeSuperchargeAcceptanceDepth(validatorConfig.validator_supercharge_acceptance_depth);
      body.validator_temperature = validatorConfig.validator_temperature ?? null;
      body.validator_max_call_seconds = validatorConfig.validator_max_call_seconds ?? null;
    }

    const response = await fetch(`${API_BASE}/compiler/critique-paper`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to generate critique');
    }
    return { data: await response.json() };
  },

  // Get all critiques for the current compiler paper
  async getCritiques() {
    const response = await fetch(`${API_BASE}/compiler/critiques`);
    if (!response.ok) throw new Error('Failed to get critiques');
    return { data: await response.json() };
  },

  // Clear all critiques for the current compiler paper
  async clearCritiques() {
    const response = await fetch(`${API_BASE}/compiler/critiques?confirm=true`, {
      method: 'DELETE',
    });
    if (!response.ok) throw new Error('Failed to clear critiques');
    return { data: await response.json() };
  },

  // Get default critique prompt
  async getDefaultCritiquePrompt() {
    const response = await fetch(`${API_BASE}/compiler/default-critique-prompt`);
    if (!response.ok) throw new Error('Failed to get default critique prompt');
    return { data: await response.json() };
  },
};

// Autonomous Research API
export const proofCompetitionBenchmarksAPI = {
  list({ current = false, sessionId, offset = 0, limit = 25 } = {}) {
    const query = new URLSearchParams({ current: String(current), offset: String(offset), limit: String(limit) });
    if (sessionId) query.set('session_id', sessionId);
    return requestJson(`${API_BASE}/proof-competition/benchmarks?${query}`, { cache: 'no-store' }, 'Failed to load benchmarks');
  },
  get(sessionId, reportId) {
    return requestJson(`${API_BASE}/proof-competition/benchmarks/${encodeURIComponent(sessionId)}/${encodeURIComponent(reportId)}`, { cache: 'no-store' }, 'Failed to load benchmark report');
  },
};

export const autonomousAPI = {
  // Start autonomous research
  async start(config) {
    return requestJson(`${API_BASE}/auto-research/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    }, 'Failed to start autonomous research');
  },

  // Stop autonomous research
  async stop() {
    return requestJson(`${API_BASE}/auto-research/stop`, {
      method: 'POST',
    }, 'Failed to stop autonomous research');
  },

  // Clear all autonomous research data
  async clear() {
    const response = await fetch(`${API_BASE}/auto-research/clear?confirm=true`, {
      method: 'POST',
    });
    if (!response.ok) throw new Error('Failed to clear autonomous research data');
    return response.json();
  },

  async getPrompt() {
    const response = await fetch(`${API_BASE}/auto-research/prompt`);
    if (!response.ok) throw new Error('Failed to get autonomous research prompt');
    return response.json();
  },

  // Get status
  async getStatus() {
    return requestJson(
      `${API_BASE}/auto-research/status`,
      { cache: 'no-store' },
      'Failed to get autonomous status',
    );
  },

  // 24/7 Director: state, decision history, and verified solution (if any)
  async getDirector() {
    return requestJson(
      `${API_BASE}/auto-research/director`,
      { cache: 'no-store' },
      'Failed to get the Director status',
    );
  },

  // Earlier Director episodes and what each one's (retired) session produced
  async getDirectorEpisodes() {
    return requestJson(
      `${API_BASE}/auto-research/director/episodes`,
      { cache: 'no-store' },
      'Failed to get the earlier Director episodes',
    );
  },

  async setDirectorOptions(body) {
    return requestJson(`${API_BASE}/auto-research/director/options`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {}),
    }, 'Failed to save the Director options');
  },

  async controlDirector(action) {
    return requestJson(`${API_BASE}/auto-research/director/control`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action }),
    }, 'Failed to update the Director');
  },

  // Get all brainstorms
  async getBrainstorms() {
    const response = await fetch(`${API_BASE}/auto-research/brainstorms`);
    if (!response.ok) throw new Error('Failed to get brainstorms');
    return response.json();
  },

  // Get all papers
  async getPapers() {
    const response = await fetch(`${API_BASE}/auto-research/papers`);
    if (!response.ok) throw new Error('Failed to get papers');
    return response.json();
  },

  // Get specific brainstorm
  async getBrainstorm(topicId, sessionId = null) {
    const response = await fetch(`${API_BASE}${withSessionId(`/auto-research/brainstorm/${topicId}`, sessionId)}`);
    if (!response.ok) throw new Error(`Failed to get brainstorm ${topicId}`);
    return response.json();
  },

  // Get specific paper (alias for getAutonomousPaper)
  async getPaper(paperId) {
    return this.getAutonomousPaper(paperId);
  },

  // Get specific autonomous paper with outline
  async getAutonomousPaper(paperId) {
    const response = await fetch(`${API_BASE}/auto-research/paper/${paperId}`);
    if (!response.ok) throw new Error(`Failed to get paper ${paperId}`);
    return response.json();
  },

  // Get all Stage 1 history brainstorms across legacy + sessions
  async getBrainstormHistory() {
    const response = await fetch(`${API_BASE}/auto-research/brainstorm-history`);
    if (!response.ok) throw new Error('Failed to get Stage 1 brainstorm history');
    return response.json();
  },

  // Get all Stage 2 history papers across legacy + sessions
  async getPaperHistory() {
    const response = await fetch(`${API_BASE}/auto-research/paper-history`);
    if (!response.ok) throw new Error('Failed to get Stage 2 paper history');
    return response.json();
  },

  // Get one Stage 2 history paper by session-aware identifier
  async getHistoryPaper(sessionId, paperId) {
    const response = await fetch(
      `${API_BASE}/auto-research/paper-history/${encodeURIComponent(sessionId)}/${encodeURIComponent(paperId)}`
    );
    if (!response.ok) throw new Error(`Failed to get history paper ${sessionId}/${paperId}`);
    return response.json();
  },

  async getPrunedPaperHistory() {
    const response = await fetch(`${API_BASE}/auto-research/paper-history/pruned`);
    if (!response.ok) throw new Error('Failed to get pruned Stage 2 paper history');
    return response.json();
  },

  async getPrunedHistoryPaper(sessionId, paperId) {
    const response = await fetch(
      `${API_BASE}/auto-research/paper-history/pruned/${encodeURIComponent(sessionId)}/${encodeURIComponent(paperId)}`
    );
    if (!response.ok) throw new Error(`Failed to get pruned history paper ${sessionId}/${paperId}`);
    return response.json();
  },

  // Get statistics
  async getStats() {
    const response = await fetch(`${API_BASE}/auto-research/stats`);
    if (!response.ok) throw new Error('Failed to get autonomous stats');
    return response.json();
  },

  // Get all verified proofs
  async getProofs(scope = 'autonomous', sessionId = null) {
    const response = await fetch(`${API_BASE}${sessionProofPath('/proofs', scope, sessionId)}`);
    if (!response.ok) throw new Error('Failed to get proofs');
    return response.json();
  },

  // Get only novel verified proofs
  async getNovelProofs(scope = 'autonomous', sessionId = null) {
    const response = await fetch(`${API_BASE}${sessionProofPath('/proofs/novel', scope, sessionId)}`);
    if (!response.ok) throw new Error('Failed to get novel proofs');
    return response.json();
  },

  // Get Lean 4 proof system status
  async getProofStatus({ force = false } = {}) {
    const now = Date.now();
    if (
      !force &&
      proofStatusCache &&
      now - proofStatusCacheTime < getProofStatusCacheMs(proofStatusCache)
    ) {
      return proofStatusCache;
    }
    if (!force && proofStatusInFlight) {
      return proofStatusInFlight;
    }

    proofStatusInFlight = fetch(`${API_BASE}/proofs/status`)
      .then((response) => {
        if (!response.ok) throw new Error('Failed to get proof status');
        return response.json();
      })
      .then(rememberProofStatus)
      .finally(() => {
        proofStatusInFlight = null;
      });
    return proofStatusInFlight;
  },

  // Update runtime Lean 4 proof settings
  async updateProofSettings(settings) {
    const response = await fetch(`${API_BASE}/proofs/settings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    });
    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData?.detail?.message || errorData?.detail || 'Failed to update proof settings');
    }
    return rememberProofStatus(await response.json());
  },

  // Queue a manual proof run for one brainstorm or paper.
  async runProofCheck({
    sourceType,
    sourceId,
    scope = 'autonomous',
    runMode = 'one_round',
    proofRuntimeConfig = null,
    proofModelOverride = null,
    selectionModelOverride = null,
    validatorModelOverride = null,
    restartMasterProofs = false,
    noDiscoveryRoundLimit = null,
    maxParallelCandidates = null,
  }) {
    if (!PROOF_RUN_MODES.has(runMode)) {
      throw new MotoApiError(`Unsupported proof run mode: ${runMode}`, {
        kind: API_ERROR_KINDS.BACKEND_VALIDATION,
      });
    }
    const body = {
      source_type: sourceType,
      source_id: sourceId,
      run_mode: runMode,
    };
    if (proofRuntimeConfig) {
      body.proof_runtime_config = proofRuntimeConfig;
    }
    if (proofModelOverride) {
      body.proof_model_override = proofModelOverride;
    }
    if (selectionModelOverride) {
      body.selection_model_override = selectionModelOverride;
    }
    if (validatorModelOverride) {
      body.validator_model_override = validatorModelOverride;
    }
    // Restart proof loop: start fresh instead of continuing unfinished master proofs.
    if (restartMasterProofs) {
      body.restart_master_proofs = true;
    }
    // Continuous runs only; 0 means no limit, null keeps the backend default.
    if (runMode === 'loop_with_pruning' && Number.isInteger(noDiscoveryRoundLimit) && noDiscoveryRoundLimit >= 0) {
      body.no_discovery_round_limit = noDiscoveryRoundLimit;
    }
    // Concurrent Proof Attempts for this run only; 0 means no limit, null keeps the saved setting.
    if (Number.isInteger(maxParallelCandidates) && maxParallelCandidates >= 0) {
      body.max_parallel_candidates = maxParallelCandidates;
    }
    const data = await requestProofRunJson('/proofs/check', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }, 'Failed to queue proof run');
    return normalizeProofRunSnapshot(data, { sourceType, sourceId, scope, runMode });
  },

  async listProofRuns({ scope = null, sourceType = null, sourceId = null } = {}) {
    if (sourceType || sourceId) {
      if (!scope || !sourceType || !sourceId) {
        throw new MotoApiError(
          'Proof-run source discovery requires scope, source type, and source ID.',
          { kind: API_ERROR_KINDS.BACKEND_VALIDATION },
        );
      }
      const sourceParams = new URLSearchParams({
        scope,
        source_type: sourceType,
        source_id: sourceId,
      });
      const data = await requestProofRunJson(
        `/proofs/runs/by-source?${sourceParams.toString()}`,
        { cache: 'no-store' },
        'Failed to discover proof runs for this source',
      );
      return {
        ...normalizeProofRunList(data),
        ambiguous: Boolean(data?.ambiguous),
        preferred_proof_run_id: data?.preferred_proof_run_id ?? null,
      };
    }
    const params = new URLSearchParams();
    if (scope) params.set('scope', scope);
    const suffix = params.toString() ? `?${params.toString()}` : '';
    const data = await requestProofRunJson(
      `/proofs/runs${suffix}`,
      { cache: 'no-store' },
      'Failed to discover proof runs',
    );
    return normalizeProofRunList(data);
  },

  async getProofRun(proofRunId) {
    const data = await requestProofRunJson(
      `/proofs/runs/${encodeURIComponent(proofRunId)}`,
      { cache: 'no-store' },
      'Failed to load proof run',
    );
    return normalizeProofRunSnapshot(data);
  },

  async getProofRunActivity(proofRunId, { afterSequence = 0, limit = null } = {}) {
    const params = new URLSearchParams({ after_sequence: String(afterSequence) });
    if (limit !== null) params.set('limit', String(limit));
    return requestProofRunJson(
      `/proofs/runs/${encodeURIComponent(proofRunId)}/activity?${params.toString()}`,
      { cache: 'no-store' },
      'Failed to load proof run activity',
    );
  },

  async stopProofRun(proofRunId, lifecycleGeneration) {
    const data = await requestProofRunJson(
      `/proofs/runs/${encodeURIComponent(proofRunId)}/stop`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ expected_lifecycle_generation: lifecycleGeneration }),
      },
      'Failed to stop proof run',
    );
    return normalizeProofRunSnapshot(data);
  },

  async updateProofLiveContext({
    proofId,
    scope = 'autonomous',
    status,
    runId,
    proofSetRevision,
    reason,
    theoremHash = '',
    leanHash = '',
    sessionId = null,
  }) {
    const path = sessionProofPath(`/proofs/${encodeURIComponent(proofId)}/live-context`, scope, sessionId);
    return requestProofRunJson(path, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        status,
        actor: 'user',
        expected_run_id: runId,
        expected_proof_set_revision: proofSetRevision,
        reason,
        expected_theorem_hash: theoremHash,
        expected_lean_hash: leanHash,
      }),
    }, 'Failed to update proof live context');
  },

  async updateProofLiveContextBulk({
    scope = 'autonomous',
    proofSetRevision,
    items = [],
    sessionId = null,
  }) {
    return requestProofRunJson(sessionProofPath('/proofs/live-context/bulk', scope, sessionId), {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        expected_proof_set_revision: proofSetRevision,
        items: items.map((item) => ({
          proof_id: item.proofId,
          status: item.status,
          actor: 'user',
          expected_run_id: item.runId,
          reason: item.reason || '',
          expected_theorem_hash: item.theoremHash || '',
          expected_lean_hash: item.leanHash || '',
        })),
      }),
    }, 'Failed to update proof live context in bulk');
  },

  // Get one proof with full Lean code
  async getProof(proofId, scope = 'autonomous', sessionId = null) {
    const response = await fetch(`${API_BASE}${sessionProofPath(`/proofs/${encodeURIComponent(proofId)}`, scope, sessionId)}`);
    if (!response.ok) throw new Error(`Failed to get proof ${proofId}`);
    return response.json();
  },

  // Get dependency edges for one proof
  async getProofDependencies(proofId, scope = 'autonomous', sessionId = null) {
    const response = await fetch(`${API_BASE}${sessionProofPath(`/proofs/${encodeURIComponent(proofId)}/dependencies`, scope, sessionId)}`);
    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData?.detail?.message || errorData?.detail || `Failed to get proof dependencies for ${proofId}`);
    }
    return response.json();
  },

  // Get the full proof dependency graph in one payload
  async getProofGraph(scope = 'autonomous', sessionId = null) {
    const response = await fetch(`${API_BASE}${sessionProofPath('/proofs/graph', scope, sessionId)}`);
    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData?.detail?.message || errorData?.detail || 'Failed to get proof graph');
    }
    return response.json();
  },

  async getProofCertificate(proofId, scope = 'autonomous', sessionId = null) {
    const response = await fetch(`${API_BASE}${sessionProofPath(`/proofs/${encodeURIComponent(proofId)}/certificate`, scope, sessionId)}`);
    if (!response.ok) {
      await throwFromResponse(response, `Failed to get proof certificate for ${proofId}`);
    }
    return response.json();
  },

  async getProofLeanSource(proofId, scope = 'autonomous', sessionId = null) {
    const response = await fetch(`${API_BASE}${sessionProofPath(`/proofs/${encodeURIComponent(proofId)}/certificate.lean`, scope, sessionId)}`);
    if (!response.ok) {
      await throwFromResponse(response, `Failed to get Lean source for ${proofId}`);
    }
    return response.text();
  },

  async getProofNoveltyGroup(proofId, scope = 'autonomous', sessionId = null) {
    const response = await fetch(`${API_BASE}${sessionProofPath(`/proofs/${encodeURIComponent(proofId)}/novelty-group`, scope, sessionId)}`);
    if (!response.ok) {
      await throwFromResponse(response, `Failed to get novelty group for ${proofId}`);
    }
    return response.json();
  },

  async getMasterProofBundle(proofId, scope = 'autonomous', sessionId = null) {
    const response = await fetch(`${API_BASE}${sessionProofPath(`/proofs/${encodeURIComponent(proofId)}/master-proof`, scope, sessionId)}`);
    if (!response.ok) {
      await throwFromResponse(response, `Failed to get the master proof for ${proofId}`);
    }
    return response.json();
  },

  async getLibraryMasterProofBundle(sessionId, proofId, scope = 'autonomous') {
    const response = await fetch(`${API_BASE}${withProofScope(`/proofs/library/${encodeURIComponent(sessionId)}/${encodeURIComponent(proofId)}/master-proof`, scope)}`);
    if (!response.ok) {
      await throwFromResponse(response, `Failed to get the archived master proof for ${proofId}`);
    }
    return response.json();
  },

  async getProofLibrary(category = 'novel', scope = 'autonomous') {
    const normalizedCategory = typeof category === 'boolean'
      ? (category ? 'novel' : 'all')
      : (category || 'novel');
    const response = await fetch(`${API_BASE}${withProofScope(`/proofs/library?category=${encodeURIComponent(normalizedCategory)}`, scope)}`);
    if (!response.ok) throw new Error('Failed to get proof library');
    return response.json();
  },

  async getLibraryProof(sessionId, proofId, scope = 'autonomous') {
    const response = await fetch(`${API_BASE}${withProofScope(`/proofs/library/${encodeURIComponent(sessionId)}/${encodeURIComponent(proofId)}`, scope)}`);
    if (!response.ok) throw new Error(`Failed to get library proof ${proofId}`);
    return response.json();
  },

  async getLibraryProofNoveltyGroup(sessionId, proofId, scope = 'autonomous') {
    const response = await fetch(`${API_BASE}${withProofScope(`/proofs/library/${encodeURIComponent(sessionId)}/${encodeURIComponent(proofId)}/novelty-group`, scope)}`);
    if (!response.ok) {
      await throwFromResponse(response, `Failed to get archived novelty group for ${proofId}`);
    }
    return response.json();
  },

  // Get current paper progress (in-progress paper during Tier 2)
  async getCurrentPaperProgress() {
    const response = await fetch(`${API_BASE}/auto-research/current-paper-progress`);
    if (!response.ok) throw new Error('Failed to get current paper progress');
    return response.json();
  },

  // Force paper writing (manual override)
  async forcePaperWriting() {
    const response = await fetch(`${API_BASE}/auto-research/force-paper-writing`, {
      method: 'POST',
    });
    if (!response.ok) {
      const errorData = await response.json();
      const error = new Error('Failed to force paper writing');
      error.details = errorData.detail;
      throw error;
    }
    return response.json();
  },

  // Reset current paper (delete and retry from scratch)
  async resetAutonomousPaper() {
    const response = await fetch(`${API_BASE}/auto-research/reset-current-paper?confirm=true`, {
      method: 'POST',
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to reset paper');
    }
    return { data: await response.json() };
  },

  // Force Tier 3 Final Answer (manual override)
  async forceTier3(mode = 'complete_current') {
    const response = await fetch(`${API_BASE}/auto-research/force-tier3?mode=${mode}`, {
      method: 'POST',
    });
    if (!response.ok) {
      const errorData = await response.json();
      const error = new Error('Failed to force Tier 3');
      error.details = errorData.detail;
      throw error;
    }
    return response.json();
  },

  // Get all research sessions
  async getSessions() {
    const response = await fetch(`${API_BASE}/auto-research/sessions`);
    if (!response.ok) throw new Error('Failed to get sessions');
    return response.json();
  },

  // Get current session info
  async getCurrentSession() {
    const response = await fetch(`${API_BASE}/auto-research/current-session`);
    if (!response.ok) throw new Error('Failed to get current session');
    return response.json();
  },

  // Delete brainstorm
  async deleteBrainstorm(topicId, sessionId = null) {
    const response = await fetch(`${API_BASE}${withSessionId(`/auto-research/brainstorm/${topicId}?confirm=true`, sessionId)}`, {
      method: 'DELETE',
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || `Failed to delete brainstorm ${topicId}`);
    }
    return response.json();
  },

  // Delete paper
  async deletePaper(paperId) {
    const response = await fetch(`${API_BASE}/auto-research/paper/${paperId}?confirm=true`, {
      method: 'DELETE',
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || `Failed to delete paper ${paperId}`);
    }
    return response.json();
  },

  async prunePapersBatch(targets) {
    const result = await requestJson(
      `${API_BASE}/auto-research/papers/prune-batch`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ targets, confirm: true }),
      },
      'Failed to prune selected papers',
    );
    if (result.success !== true) {
      throw new MotoApiError('Failed to prune selected papers: the backend returned an unsupported response.', {
        kind: API_ERROR_KINDS.OLD_CONTRACT,
      });
    }
    return result;
  },

  async deleteAllPrunedPapers(sessionId = null) {
    const endpoint = sessionId
      ? `${API_BASE}/auto-research/paper-history/pruned/${encodeURIComponent(sessionId)}?confirm=true`
      : `${API_BASE}/auto-research/pruned-papers?confirm=true`;
    const response = await fetch(endpoint, { method: 'DELETE' });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to delete pruned papers');
    }
    return response.json();
  },

  // Delete Stage 2 history paper by session-aware identifier
  async deleteHistoryPaper(sessionId, paperId) {
    const response = await fetch(
      `${API_BASE}/auto-research/paper-history/${encodeURIComponent(sessionId)}/${encodeURIComponent(paperId)}?confirm=true`,
      {
        method: 'DELETE',
      }
    );
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || `Failed to delete history paper ${sessionId}/${paperId}`);
    }
    return response.json();
  },

  // ============================================================
  // Tier 3 - Final Answer API
  // ============================================================

  // Get final answer status
  async getFinalAnswerStatus() {
    const response = await fetch(`${API_BASE}/auto-research/tier3/status`);
    if (!response.ok) throw new Error('Failed to get final answer status');
    return response.json();
  },

  // Get final answer content (for both long-form volumes and short-form papers)
  async getFinalAnswerVolume() {
    const response = await fetch(`${API_BASE}/auto-research/tier3/final-answer`);
    if (!response.ok) throw new Error('Failed to get final answer');
    return response.json();
  },

  // Get final answer paper (for short-form answers) - same endpoint handles both
  async getFinalAnswerPaper() {
    const response = await fetch(`${API_BASE}/auto-research/tier3/final-answer`);
    if (!response.ok) throw new Error('Failed to get final answer');
    return response.json();
  },

  // Get volume progress (detailed chapter status for long-form)
  async getVolumeProgress() {
    const response = await fetch(`${API_BASE}/auto-research/tier3/volume-progress`);
    if (!response.ok) throw new Error('Failed to get volume progress');
    return response.json();
  },

  // Get Tier 3 rejections
  async getTier3Rejections(phase = null) {
    const url = phase 
      ? `${API_BASE}/auto-research/tier3/rejections?phase=${phase}`
      : `${API_BASE}/auto-research/tier3/rejections`;
    const response = await fetch(url);
    if (!response.ok) throw new Error('Failed to get Tier 3 rejections');
    return response.json();
  },

  // Clear Tier 3 data
  async clearTier3Data() {
    const response = await fetch(`${API_BASE}/auto-research/tier3/clear?confirm=true`, {
      method: 'POST',
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to clear Tier 3 data');
    }
    return response.json();
  },

  // ============================================================
  // API CALL LOGGING
  // ============================================================

  // Get API logs
  async getApiLogs(limit = 100, options = {}) {
    const params = new URLSearchParams({ limit: String(limit) });
    if (options.workflow) {
      params.append('workflow', options.workflow);
    }
    const response = await fetch(`${API_BASE}/auto-research/api-logs?${params.toString()}`, {
      signal: options.signal,
    });
    if (!response.ok) throw new Error('Failed to get API logs');
    return response.json();
  },

  // Get one full API log entry on demand
  async getApiLogDetail(logKey, options = {}) {
    const params = new URLSearchParams();
    if (options.workflow) {
      params.append('workflow', options.workflow);
    }
    const response = await fetch(
      `${API_BASE}/auto-research/api-logs/detail/${encodeURIComponent(logKey)}${params.toString() ? `?${params.toString()}` : ''}`,
      { signal: options.signal }
    );
    if (!response.ok) throw new Error('Failed to get API log detail');
    return response.json();
  },

  // Clear API logs
  async clearApiLogs(options = {}) {
    const params = new URLSearchParams();
    if (options.workflow) {
      params.append('workflow', options.workflow);
    }
    const response = await fetch(`${API_BASE}/auto-research/api-logs/clear${params.toString() ? `?${params.toString()}` : ''}`, {
      method: 'POST',
    });
    if (!response.ok) throw new Error('Failed to clear API logs');
    return response.json();
  },

  // Get API stats
  async getApiStats(options = {}) {
    const params = new URLSearchParams();
    if (options.workflow) {
      params.append('workflow', options.workflow);
    }
    const response = await fetch(`${API_BASE}/auto-research/api-logs/stats${params.toString() ? `?${params.toString()}` : ''}`);
    if (!response.ok) throw new Error('Failed to get API stats');
    return response.json();
  },

  // ============================================================
  // Paper Critique API (Validator Critique Feature)
  // ============================================================

  // Generate a critique for an autonomous paper
  // validatorConfig is optional - if not provided, will try to use coordinator's stored config
  async generatePaperCritique(paperId, customPrompt = null, validatorConfig = null) {
    const body = {};
    if (customPrompt) body.custom_prompt = customPrompt;
    
    // Include validator config if provided AND validator_model is non-empty
    // (allows critiques without starting research)
    if (validatorConfig && validatorConfig.validator_model) {
      body.validator_model = validatorConfig.validator_model;
      body.validator_context_window = validatorConfig.validator_context_window;
      body.validator_max_tokens = validatorConfig.validator_max_tokens;
      body.validator_provider = validatorConfig.validator_provider;
      body.validator_openrouter_provider = validatorConfig.validator_openrouter_provider;
      body.validator_openrouter_reasoning_effort = validatorConfig.validator_openrouter_reasoning_effort || 'auto';
      body.validator_supercharge_enabled = Boolean(validatorConfig.validator_supercharge_enabled);
      body.validator_supercharge_acceptance_depth = normalizeSuperchargeAcceptanceDepth(validatorConfig.validator_supercharge_acceptance_depth);
      body.validator_temperature = validatorConfig.validator_temperature ?? null;
      body.validator_max_call_seconds = validatorConfig.validator_max_call_seconds ?? null;
    }
    
    const response = await fetch(`${API_BASE}/auto-research/paper/${paperId}/critique`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to generate critique');
    }
    return response.json();
  },

  // Get all critiques for an autonomous paper
  async getPaperCritiques(paperId) {
    const response = await fetch(`${API_BASE}/auto-research/paper/${paperId}/critiques`);
    if (!response.ok) throw new Error('Failed to get paper critiques');
    return response.json();
  },

  // Clear all critiques for an autonomous paper
  async clearPaperCritiques(paperId) {
    const response = await fetch(`${API_BASE}/auto-research/paper/${paperId}/critiques?confirm=true`, {
      method: 'DELETE',
    });
    if (!response.ok) throw new Error('Failed to clear paper critiques');
    return response.json();
  },

  // Generate a critique for a Stage 2 history paper
  async generateHistoryPaperCritique(sessionId, paperId, customPrompt = null, validatorConfig = null) {
    const body = {};
    if (customPrompt) body.custom_prompt = customPrompt;

    if (validatorConfig && validatorConfig.validator_model) {
      body.validator_model = validatorConfig.validator_model;
      body.validator_context_window = validatorConfig.validator_context_window;
      body.validator_max_tokens = validatorConfig.validator_max_tokens;
      body.validator_provider = validatorConfig.validator_provider;
      body.validator_openrouter_provider = validatorConfig.validator_openrouter_provider;
      body.validator_openrouter_reasoning_effort = validatorConfig.validator_openrouter_reasoning_effort || 'auto';
      body.validator_supercharge_enabled = Boolean(validatorConfig.validator_supercharge_enabled);
      body.validator_supercharge_acceptance_depth = normalizeSuperchargeAcceptanceDepth(validatorConfig.validator_supercharge_acceptance_depth);
      body.validator_temperature = validatorConfig.validator_temperature ?? null;
      body.validator_max_call_seconds = validatorConfig.validator_max_call_seconds ?? null;
    }

    const response = await fetch(
      `${API_BASE}/auto-research/paper-history/${encodeURIComponent(sessionId)}/${encodeURIComponent(paperId)}/critique`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(body),
      }
    );
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to generate history paper critique');
    }
    return response.json();
  },

  // Get all critiques for a Stage 2 history paper
  async getHistoryPaperCritiques(sessionId, paperId) {
    const response = await fetch(
      `${API_BASE}/auto-research/paper-history/${encodeURIComponent(sessionId)}/${encodeURIComponent(paperId)}/critiques`
    );
    if (!response.ok) throw new Error('Failed to get history paper critiques');
    return response.json();
  },

  // Generate a critique for a final answer
  // validatorConfig is optional - if not provided, will try to use coordinator's stored config
  async generateFinalAnswerCritique(answerId, customPrompt = null, validatorConfig = null) {
    const body = {};
    if (customPrompt) body.custom_prompt = customPrompt;
    
    // Include validator config if provided AND validator_model is non-empty
    // (allows critiques without starting research)
    if (validatorConfig && validatorConfig.validator_model) {
      body.validator_model = validatorConfig.validator_model;
      body.validator_context_window = validatorConfig.validator_context_window;
      body.validator_max_tokens = validatorConfig.validator_max_tokens;
      body.validator_provider = validatorConfig.validator_provider;
      body.validator_openrouter_provider = validatorConfig.validator_openrouter_provider;
      body.validator_openrouter_reasoning_effort = validatorConfig.validator_openrouter_reasoning_effort || 'auto';
      body.validator_supercharge_enabled = Boolean(validatorConfig.validator_supercharge_enabled);
      body.validator_supercharge_acceptance_depth = normalizeSuperchargeAcceptanceDepth(validatorConfig.validator_supercharge_acceptance_depth);
      body.validator_temperature = validatorConfig.validator_temperature ?? null;
      body.validator_max_call_seconds = validatorConfig.validator_max_call_seconds ?? null;
    }
    
    const response = await fetch(`${API_BASE}/auto-research/final-answer-library/${answerId}/critique`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to generate critique');
    }
    return response.json();
  },

  // Get all critiques for a final answer
  async getFinalAnswerCritiques(answerId) {
    const response = await fetch(`${API_BASE}/auto-research/final-answer-library/${answerId}/critiques`);
    if (!response.ok) throw new Error('Failed to get final answer critiques');
    return response.json();
  },

  // Clear all critiques for a final answer
  async clearFinalAnswerCritiques(answerId) {
    const response = await fetch(`${API_BASE}/auto-research/final-answer-library/${answerId}/critiques?confirm=true`, {
      method: 'DELETE',
    });
    if (!response.ok) throw new Error('Failed to clear final answer critiques');
    return response.json();
  },

  // Get default critique prompt
  async getDefaultCritiquePrompt() {
    const response = await fetch(`${API_BASE}/auto-research/default-critique-prompt`);
    if (!response.ok) throw new Error('Failed to get default critique prompt');
    return response.json();
  },
};

// Boost API
export const boostAPI = {
  // Enable boost
  async enable(config) {
    const response = await fetch(`${API_BASE}/boost/enable`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to enable boost');
    }
    return response.json();
  },

  // Update boost model/config without clearing boost state
  async updateModel(config) {
    const response = await fetch(`${API_BASE}/boost/update-model`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to update boost model');
    }
    return response.json();
  },

  // Disable boost
  async disable() {
    const response = await fetch(`${API_BASE}/boost/disable`, {
      method: 'POST',
    });
    if (!response.ok) throw new Error('Failed to disable boost');
    return response.json();
  },

  // Get boost status
  async getStatus() {
    const response = await fetch(`${API_BASE}/boost/status`);
    if (!response.ok) throw new Error('Failed to get boost status');
    return response.json();
  },

  // Toggle task boost (per-task mode - legacy)
  async toggleTask(taskId) {
    const response = await fetch(`${API_BASE}/boost/toggle-task/${taskId}`, {
      method: 'POST',
    });
    if (!response.ok) throw new Error('Failed to toggle task boost');
    return response.json();
  },

  // Get OpenRouter models
  async getOpenRouterModels(apiKey) {
    const response = await fetch(`${API_BASE}/boost/openrouter-models`, {
      headers: apiKey ? { 'Authorization': `Bearer ${apiKey}` } : {}
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to fetch OpenRouter models');
    }
    return response.json();
  },

  // Get providers for a specific model
  async getModelProviders(apiKey, modelId) {
    const response = await fetch(
      `${API_BASE}/boost/model-providers?model_id=${encodeURIComponent(modelId)}`,
      { headers: apiKey ? { 'Authorization': `Bearer ${apiKey}` } : {} }
    );
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to fetch model providers');
    }
    return response.json();
  },

  // ============================================================
  // NEW: Boost Next X Calls (Counter-based mode)
  // ============================================================
  
  // Enable or disable always-prefer-boost mode
  async setAlwaysPrefer(enabled) {
    const response = await fetch(`${API_BASE}/boost/set-always-prefer`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled }),
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to set always-prefer boost');
    }
    return response.json();
  },

  // Set the number of next API calls to boost
  async setNextCount(count) {    const response = await fetch(`${API_BASE}/boost/set-next-count`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ count }),
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to set boost count');
    }
    return response.json();
  },

  // ============================================================
  // NEW: Category Boost (Role-based mode)
  // ============================================================

  // Toggle boost for a category (role prefix)
  async toggleCategory(category) {
    const response = await fetch(`${API_BASE}/boost/toggle-category/${category}`, {
      method: 'POST',
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || 'Failed to toggle category boost');
    }
    return response.json();
  },

  // Get available categories for the current mode
  async getCategories(mode = 'all') {
    const response = await fetch(`${API_BASE}/boost/categories?mode=${mode}`);
    if (!response.ok) throw new Error('Failed to get boost categories');
    return response.json();
  },
};

// LeanOJ Proof Solver API
export const leanojAPI = {
  async start(config) {
    return requestJson(`${API_BASE}/leanoj/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    }, 'Failed to start Proof Solver');
  },

  async stop() {
    return requestJson(`${API_BASE}/leanoj/stop`, { method: 'POST' }, 'Failed to stop Proof Solver');
  },

  async clear() {
    const response = await fetch(`${API_BASE}/leanoj/clear?confirm=true`, { method: 'POST' });
    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || 'Failed to clear Proof Solver progress');
    }
    return response.json();
  },

  async getStatus() {
    return requestJson(`${API_BASE}/leanoj/status`, {}, 'Failed to get Proof Solver status');
  },

  async getMasterProof() {
    const response = await fetch(`${API_BASE}/leanoj/master-proof`);
    if (!response.ok) throw new Error('Failed to get Proof Solver master proof');
    return response.json();
  },

  async getMasterProofEdits(limit = 50) {
    const response = await fetch(`${API_BASE}/leanoj/master-proof/edits?limit=${encodeURIComponent(limit)}`);
    if (!response.ok) throw new Error('Failed to get Proof Solver master proof edit history');
    return response.json();
  },

  async getProofs() {
    const response = await fetch(`${API_BASE}/leanoj/proofs`);
    if (response.status === 204) {
      return { proofs: [], counts: { total: 0, final: 0, subproof: 0 } };
    }
    if (!response.ok) await throwFromResponse(response, 'Failed to get Proof Solver proofs');
    return response.json();
  },

  async getProofLibrary(includeSubproofs = true) {
    const response = await fetch(`${API_BASE}/leanoj/library?include_subproofs=${includeSubproofs}`);
    if (response.status === 204) {
      return { proofs: [], sessions: [] };
    }
    if (!response.ok) await throwFromResponse(response, 'Failed to get Proof Solver proof works library');
    return response.json();
  },

  async getLibraryProof(sessionId, proofId) {
    const response = await fetch(`${API_BASE}/leanoj/library/${encodeURIComponent(sessionId)}/${encodeURIComponent(proofId)}`);
    if (!response.ok) throw new Error(`Failed to get Proof Solver proof work ${proofId}`);
    return response.json();
  },

  async getProofNoveltyGroup(proofId) {
    const response = await fetch(`${API_BASE}/leanoj/proofs/${encodeURIComponent(proofId)}/novelty-group`);
    if (!response.ok) {
      await throwFromResponse(response, `Failed to get Proof Solver novelty group for ${proofId}`);
    }
    return response.json();
  },

  async getLibraryProofNoveltyGroup(sessionId, proofId) {
    const response = await fetch(
      `${API_BASE}/leanoj/library/${encodeURIComponent(sessionId)}/${encodeURIComponent(proofId)}/novelty-group`
    );
    if (!response.ok) {
      await throwFromResponse(response, `Failed to get archived Proof Solver novelty group for ${proofId}`);
    }
    return response.json();
  },

  async skipBrainstorm() {
    const response = await fetch(`${API_BASE}/leanoj/skip-brainstorm`, { method: 'POST' });
    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || 'Failed to skip Proof Solver brainstorming');
    }
    return response.json();
  },

  async forceBrainstorm() {
    const response = await fetch(`${API_BASE}/leanoj/force-brainstorm`, { method: 'POST' });
    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || 'Failed to force Proof Solver recursive brainstorming');
    }
    return response.json();
  },
};

// Workflow API
export const workflowAPI = {
  // Get workflow predictions
  async getPredictions() {
    const response = await fetch(`${API_BASE}/workflow/predictions`);
    if (!response.ok) throw new Error('Failed to get workflow predictions');
    return response.json();
  },

  async getSolutionPath() {
    const response = await fetch(`${API_BASE}/workflow/solution-path`);
    if (!response.ok) throw new Error('Failed to get solution path');
    return response.json();
  },

  async resumeSolutionPathProposal({ runId, proposalId, lifecycleGeneration }) {
    const response = await fetch(`${API_BASE}/workflow/solution-path/resume`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        run_id: runId,
        proposal_id: proposalId,
        lifecycle_generation: lifecycleGeneration,
      }),
    });
    if (!response.ok) {
      await throwFromResponse(response, 'Failed to retry solution-path proposal');
    }
    return response.json();
  },

  // Get cumulative token usage stats and elapsed time
  async getTokenStats() {
    const response = await fetch(`${API_BASE}/token-stats`);
    if (!response.ok) throw new Error('Failed to get token stats');
    return response.json();
  },

  // Each model's measured token-count ratio against MOTO's estimate
  async getTokenCalibration() {
    const response = await fetch(`${API_BASE}/token-calibration`);
    if (!response.ok) throw new Error('Failed to get token count checks');
    return response.json();
  },

  async setTokenCalibrationAdjustEnabled(enabled) {
    const response = await fetch(`${API_BASE}/token-calibration/settings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ adjust_enabled: Boolean(enabled) }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to update token count checks');
    return response.json();
  },

  async resetTokenCalibration(provider = null, model = null) {
    const response = await fetch(`${API_BASE}/token-calibration/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(provider && model ? { provider, model } : {}),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to reset token count checks');
    return response.json();
  },
};

// Estimated spend at the user's own prices (reporting only, never a limit)
export const spendAPI = {
  async getSpend() {
    return requestJson(`${API_BASE}/spend`, { cache: 'no-store' }, 'Failed to get spend');
  },

  async setSpendSettings(body) {
    return requestJson(`${API_BASE}/spend/settings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {}),
    }, 'Failed to save spend settings');
  },

  async resetSpend() {
    return requestJson(`${API_BASE}/spend/reset`, { method: 'POST' }, 'Failed to reset spend');
  },
};

// Desktop-only Save & Restart: save progress, restart the backend, resume what was running.
export const systemAPI = {
  async getRestartStatus() {
    return requestJson(`${API_BASE}/system/restart`, { cache: 'no-store' }, 'Failed to load the restart status');
  },

  async requestRestart() {
    return requestJson(`${API_BASE}/system/restart`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ confirm: true }),
    }, 'Failed to restart MOTO');
  },
};

export const connectivityAPI = {
  async getStatus() {
    const response = await fetch(`${API_BASE}/connectivity/status`);
    if (!response.ok) await throwFromResponse(response, 'Failed to get connectivity status');
    return response.json();
  },

  async updateToggles(toggles) {
    const response = await fetch(`${API_BASE}/connectivity/toggles`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(toggles),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to update connectivity toggles');
    return response.json();
  },
};

// Desktop-only Save chat logs: the setting, saved runs, and submission export.
export const chatLogsAPI = {
  async getSettings() {
    const response = await fetch(`${API_BASE}/chat-logs/settings`);
    if (!response.ok) await throwFromResponse(response, 'Failed to load the Save chat logs setting');
    return response.json();
  },

  async setCaptureEnabled(captureEnabled) {
    const response = await fetch(`${API_BASE}/chat-logs/settings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ capture_enabled: Boolean(captureEnabled) }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to save the Save chat logs setting');
    return response.json();
  },

  async listRuns() {
    const response = await fetch(`${API_BASE}/chat-logs/runs`);
    if (!response.ok) await throwFromResponse(response, 'Failed to list saved chat logs');
    return response.json();
  },

  async exportRuns(request) {
    const response = await fetch(`${API_BASE}/chat-logs/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to build the chat-log package');
    return response.json();
  },

  async downloadExport(fileName) {
    const response = await fetch(`${API_BASE}/chat-logs/exports/${encodeURIComponent(fileName)}`);
    if (!response.ok) await throwFromResponse(response, 'Failed to download the chat-log package');
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = fileName;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  },
};

// Accepts viewer documents ({ docKey, kind, title, profile, parts: { name: text } })
// or the backend shape, and sends only non-empty text parts.
function toTranslationDocumentPayload(document) {
  const rawParts = Array.isArray(document?.parts)
    ? document.parts.map((part) => [part?.name, part?.text])
    : Object.entries(document?.parts || {});
  return {
    doc_key: String(document?.doc_key ?? document?.docKey ?? ''),
    kind: document?.kind || 'other',
    title: String(document?.title || '').slice(0, 300),
    profile: document?.profile === 'fields' ? 'fields' : 'document',
    parts: rawParts
      .filter(([name, text]) => typeof name === 'string' && name && typeof text === 'string' && text.trim())
      .map(([name, text]) => ({ name, text })),
  };
}

export const translationAPI = {
  async getStatus() {
    return requestJson(
      `${API_BASE}/translation/status`,
      { cache: 'no-store' },
      `Failed to get ${AUTO_TRANSLATE_NAME} status`,
    );
  },

  async getSettings() {
    return requestJson(
      `${API_BASE}/translation/settings`,
      { cache: 'no-store' },
      `Failed to get ${AUTO_TRANSLATE_NAME} settings`,
    );
  },

  async saveSettings(settings) {
    return requestJson(`${API_BASE}/translation/settings`, {
      method: 'PUT',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    }, `Failed to save ${AUTO_TRANSLATE_NAME} settings`);
  },

  async control(action) {
    return requestJson(`${API_BASE}/translation/control`, {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action }),
    }, `Failed to update ${AUTO_TRANSLATE_NAME}`);
  },

  async getLanguages() {
    return requestJson(
      `${API_BASE}/translation/languages`,
      { cache: 'no-store' },
      'Failed to get translation languages',
    );
  },

  async probeLanguages() {
    return requestJson(`${API_BASE}/translation/languages/probe`, {
      method: 'POST',
      cache: 'no-store',
    }, 'Failed to check translator model languages');
  },

  // `request` saves the user's request: the documents keep translating after the viewer closes.
  // It is sent only when set, so plain registrations stay valid for backends without it.
  async registerDocuments({ language, viewing = true, request = false, documents = [] } = {}) {
    return requestJson(`${API_BASE}/translation/documents`, {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        language: language ?? null,
        viewing: Boolean(viewing),
        ...(request ? { request: true } : {}),
        documents: documents.map(toTranslationDocumentPayload),
      }),
    }, 'Failed to register documents for translation');
  },

  // `viewing` refreshes the looked-up documents' viewing priority.
  async lookupDocuments({ language, docHashes = [], viewing = false } = {}) {
    return requestJson(`${API_BASE}/translation/documents/lookup`, {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ language, doc_hashes: docHashes, viewing: Boolean(viewing) }),
    }, 'Failed to look up translations');
  },

  // Read-only: each document's progress in every selected language. Never registers,
  // views, or requests a document.
  async documentProgress({ documents = [] } = {}) {
    return requestJson(`${API_BASE}/translation/documents/progress`, {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ documents: documents.map(toTranslationDocumentPayload) }),
    }, 'Failed to read translation progress');
  },

  async clearCache() {
    return requestJson(`${API_BASE}/translation/cache?confirm=true`, {
      method: 'DELETE',
      cache: 'no-store',
    }, 'Failed to clear stored translations');
  },
};

// OpenRouter API (for per-role model selection)
export const openRouterAPI = {
  // Check if LM Studio is available
  async checkLMStudioAvailability() {
    const response = await fetch(`${API_BASE}/openrouter/lm-studio-availability`);
    if (!response.ok) throw new Error('Failed to check LM Studio availability');
    return response.json();
  },

  // Get API key status (has_key, enabled)
  async getApiKeyStatus() {
    const response = await fetch(`${API_BASE}/openrouter/api-key-status`);
    if (!response.ok) await throwFromResponse(response, 'Failed to get API key status');
    return response.json();
  },

  async validateCurrentApiKey() {
    const response = await fetch(`${API_BASE}/openrouter/validate-current-key`, {
      method: 'POST',
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to validate current API key');
    return response.json();
  },

  // Set the global OpenRouter API key
  async setApiKey(apiKey) {
    const response = await fetch(`${API_BASE}/openrouter/set-api-key`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ api_key: apiKey }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to set API key');
    return response.json();
  },

  // Clear the global OpenRouter API key
  async clearApiKey() {
    const response = await fetch(`${API_BASE}/openrouter/api-key`, {
      method: 'DELETE',
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to clear API key');
    return response.json();
  },

  // Test connection with an API key (doesn't save it)
  async testConnection(apiKey) {
    const response = await fetch(`${API_BASE}/openrouter/test-connection`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ api_key: apiKey }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to test connection');
    return response.json();
  },

  // Get available OpenRouter models (uses stored key or provided key)
  async getModels(apiKey = null, freeOnly = false) {
    const params = new URLSearchParams();
    if (freeOnly) params.append('free_only', 'true');
    
    const url = `${API_BASE}/openrouter/models${params.toString() ? '?' + params.toString() : ''}`;
    const response = await fetch(url, {
      headers: apiKey ? { 'Authorization': `Bearer ${apiKey}` } : {}
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to fetch models');
    return response.json();
  },

  // Get providers for a specific model
  async getProviders(modelId, apiKey = null) {
    const url = `${API_BASE}/openrouter/providers/${encodeURIComponent(modelId)}`;
    const response = await fetch(url, {
      headers: apiKey ? { 'Authorization': `Bearer ${apiKey}` } : {}
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to fetch providers');
    return response.json();
  },

  async getFreeModelSettings() {
    const response = await fetch(`${API_BASE}/openrouter/free-model-settings`);
    if (!response.ok) await throwFromResponse(response, 'Failed to fetch free model settings');
    return response.json();
  },

  async setFreeModelSettings(loopingEnabled, autoSelectorEnabled) {
    const response = await fetch(`${API_BASE}/openrouter/free-model-settings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        looping_enabled: loopingEnabled,
        auto_selector_enabled: autoSelectorEnabled,
      }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to update free model settings');
    return response.json();
  },

  async resetCreditExhaustion() {
    const response = await fetch(`${API_BASE}/openrouter/reset-exhaustion`, {
      method: 'POST',
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to reset credit exhaustion');
    return response.json();
  },
};

function requireCloudProvider(providerId) {
  const provider = getCloudAccessProvider(providerId);
  if (!provider) {
    throw new Error(`Unknown cloud provider: ${providerId}`);
  }
  return provider;
}

export const cloudAccessAPI = {
  async getStatus() {
    const response = await fetch(`${API_BASE}/cloud-access/status`);
    if (!response.ok) await throwFromResponse(response, 'Failed to get cloud access status');
    return response.json();
  },

  async getProviderNotifications() {
    const response = await fetch(`${API_BASE}/cloud-access/provider-notifications`);
    if (!response.ok) await throwFromResponse(response, 'Failed to get provider notifications');
    return response.json();
  },

  async getProviderRecoveryEvents() {
    const response = await fetch(`${API_BASE}/cloud-access/provider-recovery/events`);
    if (!response.ok) await throwFromResponse(response, 'Failed to get provider recovery events');
    return response.json();
  },

  async startOpenAICodexLogin(redirectUri = null) {
    const response = await fetch(`${API_BASE}/cloud-access/openai-codex/oauth/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ redirect_uri: redirectUri }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to start OpenAI Codex login');
    return response.json();
  },

  async exchangeOpenAICodexCode({ code = '', state = '', redirectUrl = '', redirectUri = null } = {}) {
    const response = await fetch(`${API_BASE}/cloud-access/openai-codex/oauth/exchange`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        code,
        state,
        redirect_url: redirectUrl,
        redirect_uri: redirectUri,
      }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to complete OpenAI Codex login');
    return response.json();
  },

  async getOpenAICodexStatus() {
    const response = await fetch(`${API_BASE}/cloud-access/openai-codex/status`);
    if (!response.ok) await throwFromResponse(response, 'Failed to get OpenAI Codex status');
    return response.json();
  },

  async getOpenAICodexModels() {
    const response = await fetch(`${API_BASE}/cloud-access/openai-codex/models`);
    if (!response.ok) await throwFromResponse(response, 'Failed to fetch OpenAI Codex models');
    return response.json();
  },

  async clearOpenAICodexLogin() {
    const response = await fetch(`${API_BASE}/cloud-access/openai-codex`, {
      method: 'DELETE',
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to clear OpenAI Codex login');
    return response.json();
  },

  async startXAIGrokLogin(redirectUri = null) {
    const response = await fetch(`${API_BASE}/cloud-access/xai-grok/oauth/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ redirect_uri: redirectUri }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to start xAI Grok login');
    return response.json();
  },

  async exchangeXAIGrokCode({ code = '', state = '', redirectUrl = '', redirectUri = null } = {}) {
    const response = await fetch(`${API_BASE}/cloud-access/xai-grok/oauth/exchange`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        code,
        state,
        redirect_url: redirectUrl,
        redirect_uri: redirectUri,
      }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to complete xAI Grok login');
    return response.json();
  },

  async getXAIGrokStatus() {
    const response = await fetch(`${API_BASE}/cloud-access/xai-grok/status`);
    if (!response.ok) await throwFromResponse(response, 'Failed to get xAI Grok status');
    return response.json();
  },

  async getXAIGrokModels() {
    const response = await fetch(`${API_BASE}/cloud-access/xai-grok/models`);
    if (!response.ok) await throwFromResponse(response, 'Failed to fetch xAI Grok models');
    return response.json();
  },

  async clearXAIGrokLogin() {
    const response = await fetch(`${API_BASE}/cloud-access/xai-grok`, {
      method: 'DELETE',
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to clear xAI Grok login');
    return response.json();
  },

  // Registry-driven routes shared by every cloud subscription provider.
  async getProviderStatus(providerId) {
    const provider = requireCloudProvider(providerId);
    const response = await fetch(`${API_BASE}/cloud-access/${provider.apiSlug}/status`);
    if (!response.ok) await throwFromResponse(response, `Failed to get ${provider.label} status`);
    return response.json();
  },

  async getProviderModels(providerId) {
    const provider = requireCloudProvider(providerId);
    const response = await fetch(`${API_BASE}/cloud-access/${provider.apiSlug}/models`);
    if (!response.ok) await throwFromResponse(response, `Failed to fetch ${provider.label} models`);
    return response.json();
  },

  // `region` applies only to providers whose endpoint region the user chooses.
  async setProviderApiKey(providerId, apiKey, region = '') {
    const provider = requireCloudProvider(providerId);
    const response = await fetch(`${API_BASE}/cloud-access/${provider.apiSlug}/api-key`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(region ? { api_key: apiKey, region } : { api_key: apiKey }),
    });
    if (!response.ok) await throwFromResponse(response, `Failed to save ${provider.label} API key`);
    return response.json();
  },

  async clearProviderApiKey(providerId) {
    const provider = requireCloudProvider(providerId);
    const response = await fetch(`${API_BASE}/cloud-access/${provider.apiSlug}`, {
      method: 'DELETE',
    });
    if (!response.ok) await throwFromResponse(response, `Failed to clear ${provider.label} API key`);
    return response.json();
  },

  async getProviderUsage(providerId) {
    const provider = requireCloudProvider(providerId);
    const response = await fetch(`${API_BASE}/cloud-access/${provider.apiSlug}/usage`);
    if (!response.ok) await throwFromResponse(response, `Failed to get ${provider.label} usage`);
    return response.json();
  },
};

// vLLM local-server setup (Inference Connectivity). The API key travels only in
// request bodies and is never returned by any of these routes.
async function postVllm(path, body, fallbackMessage) {
  const response = await fetch(`${API_BASE}/cloud-access/vllm/${path}`, {
    method: 'POST',
    cache: 'no-store',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) await throwFromResponse(response, fallbackMessage);
  return response.json();
}

function vllmRequestBody({ servers = [], apiKey = '', embeddingModel = '' } = {}) {
  return {
    servers,
    embedding_model: embeddingModel || '',
    ...(apiKey ? { api_key: apiKey } : {}),
  };
}

export const vllmAPI = {
  async getStatus() {
    const response = await fetch(`${API_BASE}/cloud-access/vllm/status`, { cache: 'no-store' });
    if (!response.ok) await throwFromResponse(response, 'Failed to get vLLM status');
    return response.json();
  },

  async getAvailability({ refresh = false } = {}) {
    const response = await fetch(
      `${API_BASE}/cloud-access/vllm/availability${refresh ? '?refresh=true' : ''}`,
      { cache: 'no-store' },
    );
    if (!response.ok) await throwFromResponse(response, 'Failed to check the vLLM servers');
    return response.json();
  },

  async test(options) {
    return postVllm('test', vllmRequestBody(options), 'Failed to check the vLLM servers');
  },

  // modelSettings (per-model reasoning) is sent only when given; omitted keeps the saved ones.
  async saveConfig({ clearApiKey = false, modelSettings, ...options } = {}) {
    return postVllm(
      'config',
      {
        ...vllmRequestBody(options),
        clear_api_key: Boolean(clearApiKey),
        ...(Array.isArray(modelSettings) ? { model_settings: modelSettings } : {}),
      },
      'Failed to save the vLLM setup',
    );
  },

  async clear() {
    const response = await fetch(`${API_BASE}/cloud-access/vllm`, { method: 'DELETE' });
    if (!response.ok) await throwFromResponse(response, 'Failed to remove the vLLM setup');
    return response.json();
  },
};

// OpenAI-compatible endpoints (manual setup in OpenRouter & Cloud Subscriptions). Keys travel only in
// request bodies and are never returned by any of these routes.
const OPENAI_COMPATIBLE_BASE = `${API_BASE}/cloud-access/openai-compatible`;

export const openAICompatibleAPI = {
  async getStatus() {
    const response = await fetch(`${OPENAI_COMPATIBLE_BASE}/status`, { cache: 'no-store' });
    if (!response.ok) await throwFromResponse(response, 'Failed to get the OpenAI-compatible endpoints');
    return response.json();
  },

  async getModels() {
    const response = await fetch(`${OPENAI_COMPATIBLE_BASE}/models`, { cache: 'no-store' });
    if (!response.ok) await throwFromResponse(response, 'Failed to get the OpenAI-compatible models');
    return response.json();
  },

  // Reads an endpoint's model list; stores nothing. Without apiKey the saved key
  // of endpointId (if any) is used.
  async getCatalog({ baseUrl, apiKey = '', endpointId = '' } = {}) {
    const response = await fetch(`${OPENAI_COMPATIBLE_BASE}/catalog`, {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        base_url: baseUrl,
        ...(apiKey ? { api_key: apiKey } : {}),
        ...(endpointId ? { endpoint_id: endpointId } : {}),
      }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to load the endpoint model list');
    return response.json();
  },

  async saveConfig({ endpoints = [], keys = {}, clearKeys = [] } = {}) {
    const response = await fetch(`${OPENAI_COMPATIBLE_BASE}/config`, {
      method: 'PUT',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ endpoints, keys, clear_keys: clearKeys }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to save the OpenAI-compatible endpoints');
    return response.json();
  },

  async clear() {
    const response = await fetch(OPENAI_COMPATIBLE_BASE, { method: 'DELETE' });
    if (!response.ok) await throwFromResponse(response, 'Failed to remove the OpenAI-compatible endpoints');
    return response.json();
  },
};

// Developer-only proof-trade ledger controls; IDs travel in JSON bodies only.
async function postTradeLedgerControl(path, body, fallbackMessage) {
  const response = await fetch(`${API_BASE}/syntheticlib4/developer/trade-ledger/${path}`, {
    method: 'POST',
    cache: 'no-store',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) await throwFromResponse(response, fallbackMessage);
  return response.json();
}

export const syntheticLib4API = {
  async getStatus() {
    const response = await fetch(`${API_BASE}/syntheticlib4/status`);
    if (!response.ok) await throwFromResponse(response, 'Failed to get SyntheticLib4 status');
    return response.json();
  },

  async getTradeEvidenceDiagnostics() {
    const response = await fetch(`${API_BASE}/syntheticlib4/developer/trade-evidence`, {
      cache: 'no-store',
    });
    if (!response.ok) {
      await throwFromResponse(response, 'Failed to run the local proof-trade evidence audit');
    }
    return response.json();
  },

  async getTradeLedgerStatus() {
    const response = await fetch(`${API_BASE}/syntheticlib4/developer/trade-ledger`, {
      cache: 'no-store',
    });
    if (!response.ok) {
      await throwFromResponse(response, 'Failed to read the local proof-trade ledger');
    }
    return response.json();
  },

  async getTradeAuthorizationReadiness() {
    const response = await fetch(`${API_BASE}/syntheticlib4/developer/trade-authorization`, {
      cache: 'no-store',
    });
    if (!response.ok) {
      await throwFromResponse(response, 'Failed to read proof-trade authorization readiness');
    }
    return response.json();
  },

  async listTradeLedgerEntries() {
    const response = await fetch(`${API_BASE}/syntheticlib4/developer/trade-ledger/entries`, {
      cache: 'no-store',
    });
    if (!response.ok) {
      await throwFromResponse(response, 'Failed to list local proof-trade ledger entries');
    }
    return response.json();
  },

  async createTradeSelectionSnapshot(clientProofIds) {
    return postTradeLedgerControl('snapshots', { client_proof_ids: clientProofIds }, 'Failed to create the local selection snapshot');
  },

  async reconcileTradeSelectionSnapshot(snapshotId) {
    return postTradeLedgerControl('snapshots/reconcile', { snapshot_id: snapshotId }, 'Failed to reconcile the local selection snapshot');
  },

  async cancelTradeSelectionSnapshot(snapshotId) {
    return postTradeLedgerControl('snapshots/cancel', { snapshot_id: snapshotId }, 'Failed to cancel the local selection snapshot');
  },

  async prepareTradeBatch(snapshotId) {
    return postTradeLedgerControl('batches/prepare', { snapshot_id: snapshotId }, 'Failed to prepare the local batch');
  },

  async cancelTradeBatch(clientBatchId) {
    return postTradeLedgerControl('batches/cancel', { client_batch_id: clientBatchId }, 'Failed to cancel the local batch');
  },

  async archiveResetTradeLedger() {
    return postTradeLedgerControl('archive-reset', { confirm: true }, 'Failed to archive and reset the local trade ledger');
  },

  async migrateLegacyProofs(dryRun) {
    const response = await fetch(`${API_BASE}/syntheticlib4/developer/legacy-port/migrate`, {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ confirm: true, dry_run: Boolean(dryRun) }),
    });
    if (!response.ok) {
      await throwFromResponse(response, 'Failed to prepare existing proofs');
    }
    return response.json();
  },

  async deleteArchivedTradeLedgers() {
    return postTradeLedgerControl('archive/delete', { confirm: true }, 'Failed to delete archived local trade ledgers');
  },

  async startAuth(redirectUri = null) {
    const response = await fetch(`${API_BASE}/syntheticlib4/auth/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ redirect_uri: redirectUri }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to start SyntheticLib4 auth');
    return response.json();
  },

  async exchangeAuth({ code = '', state = '', redirectUrl = '', redirectUri = null } = {}) {
    const response = await fetch(`${API_BASE}/syntheticlib4/auth/exchange`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        code,
        state,
        redirect_url: redirectUrl,
        redirect_uri: redirectUri,
      }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to complete SyntheticLib4 auth');
    return response.json();
  },

  async setApiKey(apiKey) {
    const response = await fetch(`${API_BASE}/syntheticlib4/api-key`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ api_key: apiKey }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to set SyntheticLib4 API key');
    return response.json();
  },

  async clearAuth() {
    const response = await fetch(`${API_BASE}/syntheticlib4/auth`, {
      method: 'DELETE',
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to clear SyntheticLib4 auth');
    return response.json();
  },

  async getReleases(channel = null) {
    const params = new URLSearchParams();
    if (channel) params.append('channel', channel);
    const response = await fetch(`${API_BASE}/syntheticlib4/releases${params.toString() ? '?' + params.toString() : ''}`);
    if (!response.ok) await throwFromResponse(response, 'Failed to fetch SyntheticLib4 releases');
    return response.json();
  },

  async refresh() {
    const response = await fetch(`${API_BASE}/syntheticlib4/refresh`, {
      method: 'POST',
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to refresh SyntheticLib4 snapshot');
    return response.json();
  },

  async importLocalSnapshot({ sourceName, channel = 'stable' } = {}) {
    const response = await fetch(`${API_BASE}/syntheticlib4/import-local-snapshot`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source_name: sourceName, channel }),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to import SyntheticLib4 local snapshot');
    return response.json();
  },

  async reindex() {
    const response = await fetch(`${API_BASE}/syntheticlib4/reindex`, {
      method: 'POST',
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to rebuild SyntheticLib4 proof index');
    return response.json();
  },

  async retrieveBatch(request = {}) {
    const response = await fetch(`${API_BASE}/syntheticlib4/retrieve-batch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to retrieve SyntheticLib4 proof batch');
    return response.json();
  },

  async listAccountProofs({ cursor = null, limit = 50, releaseId = null, channel = null } = {}) {
    const params = new URLSearchParams();
    if (cursor) params.append('cursor', cursor);
    if (limit) params.append('limit', String(limit));
    if (releaseId) params.append('release_id', releaseId);
    if (channel) params.append('channel', channel);
    const response = await fetch(`${API_BASE}/syntheticlib4/account/proofs${params.toString() ? '?' + params.toString() : ''}`);
    if (!response.ok) await throwFromResponse(response, 'Failed to list SyntheticLib4 account proofs');
    return response.json();
  },

  async searchAccountProofs({ query = '', module = '', noveltyRank = '', cursor = null, limit = 50 } = {}) {
    const params = new URLSearchParams();
    if (query) params.append('q', query);
    if (module) params.append('module', module);
    if (noveltyRank) params.append('novelty_rank', noveltyRank);
    if (cursor) params.append('cursor', cursor);
    if (limit) params.append('limit', String(limit));
    const response = await fetch(`${API_BASE}/syntheticlib4/account/proofs/search${params.toString() ? '?' + params.toString() : ''}`);
    if (!response.ok) await throwFromResponse(response, 'Failed to search SyntheticLib4 account proofs');
    return response.json();
  },
};

export const proofSearchAPI = {
  async getOverview() {
    const response = await fetch(`${API_BASE}/proof-search/overview`);
    if (!response.ok) await throwFromResponse(response, 'Failed to load proof-search overview');
    return response.json();
  },

  async getAssistantLatestPack() {
    const response = await fetch(`${API_BASE}/proof-search/assistant/latest-pack`);
    if (!response.ok) await throwFromResponse(response, 'Failed to load Assistant proof pack');
    return response.json();
  },

  async search(request) {
    const response = await fetch(`${API_BASE}/proof-search/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request || {}),
    });
    if (!response.ok) await throwFromResponse(response, 'Proof search failed');
    return response.json();
  },

  async getProof(source, proofId, { searchId = null, runId = null, sessionId = null } = {}) {
    const params = new URLSearchParams();
    if (searchId) params.append('search_id', searchId);
    if (runId) params.append('run_id', runId);
    if (sessionId) params.append('session_id', sessionId);
    const response = await fetch(
      `${API_BASE}/proof-search/proofs/${encodeURIComponent(source)}/${encodeURIComponent(proofId)}${params.toString() ? '?' + params.toString() : ''}`
    );
    if (!response.ok) await throwFromResponse(response, 'Failed to hydrate proof-search record');
    return response.json();
  },

  async getAssistantSupportLineage(targetHash, supportSearchId, { offset = 0, limit = 50 } = {}) {
    const params = new URLSearchParams({
      offset: String(offset),
      limit: String(limit),
    });
    const response = await fetch(
      `${API_BASE}/proof-search/assistant/targets/${encodeURIComponent(targetHash)}/supports/${encodeURIComponent(supportSearchId)}/lineage?${params.toString()}`
    );
    if (!response.ok) await throwFromResponse(response, 'Failed to load Assistant support lineage');
    return response.json();
  },

  async reindex() {
    const response = await fetch(`${API_BASE}/proof-search/reindex`, {
      method: 'POST',
    });
    if (!response.ok) await throwFromResponse(response, 'Failed to rebuild proof-search index');
    return response.json();
  },
};

// Add helper methods to main api object
api.post = async (url, data) => {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: data ? JSON.stringify(data) : undefined,
  });
  if (!response.ok) await throwFromResponse(response, 'Request failed');
  return response.json();
};

api.get = async (url) => {
  const response = await fetch(url);
  if (!response.ok) await throwFromResponse(response, 'Request failed');
  return response.json();
};

