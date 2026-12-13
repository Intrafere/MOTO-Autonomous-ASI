import React, { useEffect, useRef, useState } from 'react';
import './settings-common.css';
import SecretInput from './SecretInput';
import { openAICompatibleAPI } from '../services/api';

export const EFFORT_LEVELS = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'];
const DEFAULT_EFFORTS = ['low', 'medium', 'high'];
const REASONING_STYLES = [
  { value: 'none', label: 'None (no reasoning setting)' },
  { value: 'reasoning_effort', label: 'reasoning_effort field' },
  { value: 'reasoning_object', label: 'reasoning object ({"effort": ...})' },
];
const OUTPUT_LIMIT_FIELDS = ['max_tokens', 'max_completion_tokens'];

let uidCounter = 0;
const nextUid = () => {
  uidCounter += 1;
  return `oc-${uidCounter}`;
};

// Mirrors slugify_endpoint_id in backend/shared/subscription_providers/openai_compatible.py.
export function slugifyEndpointId(name) {
  const slug = String(name || '').trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
  return slug.slice(0, 40).replace(/-+$/, '') || 'endpoint';
}

function optionalNumber(value) {
  if (value === '' || value === null || value === undefined) return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : value;
}

function modelDraft(model = {}) {
  return {
    uid: nextUid(),
    model_id: model.model_id || '',
    context_length: model.context_length ? String(model.context_length) : '',
    max_output_tokens: model.max_output_tokens ? String(model.max_output_tokens) : '',
    reasoning_style: model.reasoning_style || 'none',
    reasoning_efforts: Array.isArray(model.reasoning_efforts) && model.reasoning_efforts.length
      ? [...model.reasoning_efforts]
      : [...DEFAULT_EFFORTS],
    supports_temperature: model.supports_temperature !== false,
    supports_tools: model.supports_tools !== false,
    input_price_per_million: model.input_price_per_million ?? '',
    output_price_per_million: model.output_price_per_million ?? '',
  };
}

function endpointDraft(endpoint = {}) {
  return {
    uid: nextUid(),
    endpoint_id: endpoint.endpoint_id || '',
    label: endpoint.label || '',
    base_url: endpoint.base_url || '',
    output_limit_field: endpoint.output_limit_field || 'max_tokens',
    stream_usage: endpoint.stream_usage !== false,
    has_api_key: Boolean(endpoint.has_api_key),
    key_source: endpoint.key_source || '',
    apiKey: '',
    clearKey: false,
    models: (endpoint.models || []).map(modelDraft),
    catalog: null,
    catalogChoice: '',
  };
}

// Builds the PUT /config body from the drafts. New endpoints get an id derived
// from their name (made unique); saved endpoints keep theirs.
export function buildOpenAICompatibleConfig(drafts) {
  const used = new Set(drafts.filter((item) => item.endpoint_id).map((item) => item.endpoint_id));
  const keys = {};
  const clearKeys = [];
  const endpoints = drafts.map((draft) => {
    let endpointId = draft.endpoint_id;
    if (!endpointId) {
      const base = slugifyEndpointId(draft.label || draft.base_url);
      endpointId = base;
      let suffix = 2;
      while (used.has(endpointId)) {
        endpointId = `${base.slice(0, 36)}-${suffix}`;
        suffix += 1;
      }
      used.add(endpointId);
    }
    if (draft.apiKey.trim()) {
      keys[endpointId] = draft.apiKey.trim();
    } else if (draft.clearKey && draft.endpoint_id) {
      clearKeys.push(endpointId);
    }
    return {
      endpoint_id: endpointId,
      label: draft.label.trim() || endpointId,
      base_url: draft.base_url.trim(),
      output_limit_field: draft.output_limit_field,
      stream_usage: draft.stream_usage,
      models: draft.models.map((model) => ({
        model_id: model.model_id.trim(),
        context_length: optionalNumber(model.context_length),
        max_output_tokens: optionalNumber(model.max_output_tokens),
        reasoning_style: model.reasoning_style,
        reasoning_efforts: model.reasoning_style === 'none' ? [] : model.reasoning_efforts,
        supports_temperature: model.supports_temperature,
        supports_tools: model.supports_tools,
        input_price_per_million: optionalNumber(model.input_price_per_million),
        output_price_per_million: optionalNumber(model.output_price_per_million),
      })),
    };
  });
  return { endpoints, keys, clearKeys };
}

const fieldStyle = { width: '100%' };
const labelStyle = { display: 'block', margin: '0.6rem 0 0.3rem' };

function ModelEditor({ endpointUid, model, disabled, onChange, onRemove }) {
  const id = (field) => `oc-${endpointUid}-${model.uid}-${field}`;
  const update = (patch) => onChange({ ...model, ...patch });
  const toggleEffort = (level, checked) => {
    const next = checked
      ? EFFORT_LEVELS.filter((item) => item === level || model.reasoning_efforts.includes(item))
      : model.reasoning_efforts.filter((item) => item !== level);
    update({ reasoning_efforts: next });
  };
  return (
    <fieldset className="submitter-config-section" style={{ margin: '0.6rem 0', padding: '0.7rem' }}>
      <legend className="settings-hint">{model.model_id || 'New model'}</legend>
      <label htmlFor={id('model')} className="settings-hint" style={labelStyle}>Model id (as the endpoint names it)</label>
      <input
        id={id('model')}
        className="input-dark"
        value={model.model_id}
        disabled={disabled}
        onChange={(event) => update({ model_id: event.target.value })}
        spellCheck={false}
        style={fieldStyle}
      />
      <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap' }}>
        <div style={{ flex: '1 1 140px' }}>
          <label htmlFor={id('context')} className="settings-hint" style={labelStyle}>Context window (tokens)</label>
          <input
            id={id('context')}
            className="input-dark"
            type="number"
            min="1"
            required
            value={model.context_length}
            disabled={disabled}
            onChange={(event) => update({ context_length: event.target.value })}
            style={fieldStyle}
          />
        </div>
        <div style={{ flex: '1 1 140px' }}>
          <label htmlFor={id('output')} className="settings-hint" style={labelStyle}>Max output tokens</label>
          <input
            id={id('output')}
            className="input-dark"
            type="number"
            min="1"
            required
            value={model.max_output_tokens}
            disabled={disabled}
            onChange={(event) => update({ max_output_tokens: event.target.value })}
            style={fieldStyle}
          />
        </div>
      </div>
      <label htmlFor={id('reasoning')} className="settings-hint" style={labelStyle}>How the endpoint takes reasoning effort</label>
      <select
        id={id('reasoning')}
        className="input-dark"
        value={model.reasoning_style}
        disabled={disabled}
        onChange={(event) => update({ reasoning_style: event.target.value })}
        style={fieldStyle}
      >
        {REASONING_STYLES.map((style) => (
          <option key={style.value} value={style.value}>{style.label}</option>
        ))}
      </select>
      {model.reasoning_style !== 'none' && (
        <div role="group" aria-label={`Effort levels for ${model.model_id || 'this model'}`} style={{ display: 'flex', gap: '0.7rem', flexWrap: 'wrap', marginTop: '0.4rem' }}>
          {EFFORT_LEVELS.map((level) => (
            <label key={level} className="settings-hint" style={{ display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
              <input
                type="checkbox"
                checked={model.reasoning_efforts.includes(level)}
                disabled={disabled}
                onChange={(event) => toggleEffort(level, event.target.checked)}
              />
              {level}
            </label>
          ))}
        </div>
      )}
      <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', marginTop: '0.5rem' }}>
        <label className="settings-hint" style={{ display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
          <input
            type="checkbox"
            checked={model.supports_temperature}
            disabled={disabled}
            onChange={(event) => update({ supports_temperature: event.target.checked })}
          />
          Accepts a temperature
        </label>
        <label className="settings-hint" style={{ display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
          <input
            type="checkbox"
            checked={model.supports_tools}
            disabled={disabled}
            onChange={(event) => update({ supports_tools: event.target.checked })}
          />
          Tool calling
        </label>
      </div>
      <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap' }}>
        <div style={{ flex: '1 1 140px' }}>
          <label htmlFor={id('input-price')} className="settings-hint" style={labelStyle}>Input price, USD per million tokens (optional)</label>
          <input
            id={id('input-price')}
            className="input-dark"
            type="number"
            min="0"
            step="any"
            value={model.input_price_per_million}
            disabled={disabled}
            onChange={(event) => update({ input_price_per_million: event.target.value })}
            style={fieldStyle}
          />
        </div>
        <div style={{ flex: '1 1 140px' }}>
          <label htmlFor={id('output-price')} className="settings-hint" style={labelStyle}>Output price, USD per million tokens (optional)</label>
          <input
            id={id('output-price')}
            className="input-dark"
            type="number"
            min="0"
            step="any"
            value={model.output_price_per_million}
            disabled={disabled}
            onChange={(event) => update({ output_price_per_million: event.target.value })}
            style={fieldStyle}
          />
        </div>
      </div>
      <button type="button" className="btn-ghost" style={{ marginTop: '0.6rem' }} onClick={onRemove} disabled={disabled}>
        Remove model
      </button>
    </fieldset>
  );
}

// Setup window for OpenAI-compatible endpoints: any hosted or self-run API that
// speaks Chat Completions. The user names each endpoint, gives its base URL and
// optional key, and adds the models to use with their limits. MOTO never guesses
// a limit: it is prefilled only when the endpoint's model list publishes it.
export default function OpenAICompatibleModal({ isOpen, onClose, capabilities, onChanged }) {
  const [drafts, setDrafts] = useState([]);
  const [busy, setBusy] = useState('');
  const [message, setMessage] = useState({ kind: '', text: '' });
  const [confirmRemove, setConfirmRemove] = useState(false);
  const [configured, setConfigured] = useState(false);
  const requestRef = useRef(0);
  const genericMode = Boolean(capabilities?.genericMode);

  useEffect(() => {
    if (!isOpen || genericMode) return undefined;
    const requestId = requestRef.current + 1;
    requestRef.current = requestId;
    setConfirmRemove(false);
    setMessage({ kind: '', text: '' });
    openAICompatibleAPI.getStatus()
      .then((result) => {
        if (requestRef.current !== requestId) return;
        const status = result.status || {};
        setConfigured(Boolean(status.configured));
        setDrafts((status.endpoints || []).map(endpointDraft));
      })
      .catch((error) => {
        if (requestRef.current !== requestId) return;
        setMessage({ kind: 'error', text: error.message || 'The saved endpoints could not be loaded.' });
      });
    return () => {
      requestRef.current += 1;
    };
  }, [isOpen, genericMode]);

  if (!isOpen) return null;

  const disabled = Boolean(busy);
  const updateDraft = (uid, patch) => setDrafts((current) => current.map((item) => (
    item.uid === uid ? { ...item, ...(typeof patch === 'function' ? patch(item) : patch) } : item
  )));

  const run = async (action, work) => {
    const requestId = requestRef.current + 1;
    requestRef.current = requestId;
    setBusy(action);
    setMessage({ kind: '', text: '' });
    try {
      await work(() => requestRef.current === requestId);
    } catch (error) {
      if (requestRef.current === requestId) {
        setMessage({ kind: 'error', text: error.message || 'The request failed.' });
      }
    } finally {
      if (requestRef.current === requestId) setBusy('');
    }
  };

  const handleLoadCatalog = (draft) => run(`catalog-${draft.uid}`, async (isCurrent) => {
    if (!draft.base_url.trim()) throw new Error('Enter the endpoint base URL first.');
    const result = await openAICompatibleAPI.getCatalog({
      baseUrl: draft.base_url.trim(),
      apiKey: draft.apiKey.trim(),
      endpointId: draft.clearKey ? '' : draft.endpoint_id,
    });
    if (!isCurrent()) return;
    const catalog = result.models || [];
    updateDraft(draft.uid, { catalog, catalogChoice: catalog.find((item) => item.kind === 'chat')?.model_id || '' });
    setMessage({
      kind: 'success',
      text: catalog.length
        ? `${catalog.length} model${catalog.length === 1 ? '' : 's'} listed by the endpoint. Nothing was saved.`
        : 'The endpoint did not list any models. Add models by their id instead.',
    });
  });

  const addCatalogModel = (draft) => {
    const entry = (draft.catalog || []).find((item) => item.model_id === draft.catalogChoice);
    if (!entry || draft.models.some((model) => model.model_id === entry.model_id)) return;
    updateDraft(draft.uid, (item) => ({ models: [...item.models, modelDraft(entry)] }));
  };

  const handleSave = () => run('save', async (isCurrent) => {
    const result = await openAICompatibleAPI.saveConfig(buildOpenAICompatibleConfig(drafts));
    if (!isCurrent()) return;
    const status = result.status || {};
    setConfigured(Boolean(status.configured));
    setDrafts((status.endpoints || []).map(endpointDraft));
    const count = (result.models || []).length;
    setMessage({ kind: 'success', text: `Endpoints saved with ${count} model${count === 1 ? '' : 's'}.` });
    onChanged?.(Boolean(status.configured), result);
  });

  const handleRemove = () => run('remove', async (isCurrent) => {
    await openAICompatibleAPI.clear();
    if (!isCurrent()) return;
    setDrafts([]);
    setConfigured(false);
    setConfirmRemove(false);
    setMessage({ kind: 'success', text: 'All OpenAI-compatible endpoints were removed.' });
    onChanged?.(false, null);
  });

  return (
    <div
      className="inline-modal-overlay"
      style={{ zIndex: 10000 }}
      onClick={(event) => event.target === event.currentTarget && onClose()}
      onKeyDown={(event) => event.key === 'Escape' && onClose()}
    >
      <div
        className="inline-modal-content"
        role="dialog"
        aria-modal="true"
        aria-labelledby="openai-compatible-title"
        style={{ width: '760px', maxWidth: '94vw', maxHeight: '90vh', overflowY: 'auto', backgroundColor: '#1a1a2e', borderRadius: '12px' }}
      >
        <div className="settings-header-row" style={{ marginBottom: '1rem' }}>
          <h2 id="openai-compatible-title" style={{ margin: 0, color: '#fff', fontSize: '1.4rem' }}>Manual OpenAI-Compatible Endpoint Setup</h2>
          <button type="button" onClick={onClose} className="modal-close-btn" aria-label="Close OpenAI-compatible endpoints">×</button>
        </div>

        {genericMode ? (
          <div className="test-result-banner test-result-banner--error">
            OpenAI-compatible endpoints are disabled in hosted/generic mode. Use OpenRouter for inference.
          </div>
        ) : (
          <>
            <p className="settings-hint" style={{ marginTop: 0 }}>
              Add any API that speaks the OpenAI Chat Completions format, hosted or self-run. Give each
              endpoint its base URL (for example <code>https://api.example.com/v1</code>) and optional API key,
              then add the models to use. Enter each model&apos;s context window and output cap from the
              provider&apos;s documentation; MOTO fills them in only when the endpoint&apos;s model list
              publishes them. These endpoints supply chat models only; RAG embeddings keep using LM Studio,
              vLLM, or OpenRouter.
            </p>

            {drafts.map((draft) => (
              <section key={draft.uid} className="submitter-config-section" style={{ marginBottom: '1rem' }} aria-label={`Endpoint ${draft.label || draft.endpoint_id || 'new'}`}>
                <label htmlFor={`oc-${draft.uid}-label`} className="settings-hint" style={labelStyle}>Name</label>
                <input
                  id={`oc-${draft.uid}-label`}
                  className="input-dark"
                  value={draft.label}
                  disabled={disabled}
                  placeholder="My endpoint"
                  onChange={(event) => updateDraft(draft.uid, { label: event.target.value })}
                  style={fieldStyle}
                />
                {draft.endpoint_id && (
                  <small className="settings-hint">Endpoint id: <code>{draft.endpoint_id}</code></small>
                )}
                <label htmlFor={`oc-${draft.uid}-url`} className="settings-hint" style={labelStyle}>Base URL</label>
                <input
                  id={`oc-${draft.uid}-url`}
                  className="input-dark"
                  value={draft.base_url}
                  disabled={disabled}
                  placeholder="https://api.example.com/v1"
                  onChange={(event) => updateDraft(draft.uid, { base_url: event.target.value, catalog: null })}
                  spellCheck={false}
                  style={fieldStyle}
                />
                <label htmlFor={`oc-${draft.uid}-key`} className="settings-hint" style={labelStyle}>
                  API key (optional)
                  {draft.has_api_key && (draft.key_source === 'environment'
                    ? ' A key is set by an environment variable.'
                    : ' A key is saved; leave this empty to keep it.')}
                </label>
                <SecretInput
                  id={`oc-${draft.uid}-key`}
                  name={`moto-openai-compatible-key-${draft.uid}`}
                  className="input-dark"
                  value={draft.apiKey}
                  disabled={disabled || draft.clearKey}
                  placeholder={draft.has_api_key ? 'Saved key is kept' : 'No key'}
                  onChange={(event) => updateDraft(draft.uid, { apiKey: event.target.value })}
                  style={fieldStyle}
                />
                {draft.has_api_key && draft.key_source !== 'environment' && (
                  <label className="settings-hint" style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', marginTop: '0.4rem' }}>
                    <input
                      type="checkbox"
                      checked={draft.clearKey}
                      disabled={disabled}
                      onChange={(event) => updateDraft(draft.uid, { clearKey: event.target.checked, apiKey: '' })}
                    />
                    Remove the saved key when saving
                  </label>
                )}
                <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap' }}>
                  <div style={{ flex: '1 1 200px' }}>
                    <label htmlFor={`oc-${draft.uid}-output-field`} className="settings-hint" style={labelStyle}>Output limit field</label>
                    <select
                      id={`oc-${draft.uid}-output-field`}
                      className="input-dark"
                      value={draft.output_limit_field}
                      disabled={disabled}
                      onChange={(event) => updateDraft(draft.uid, { output_limit_field: event.target.value })}
                      style={fieldStyle}
                    >
                      {OUTPUT_LIMIT_FIELDS.map((field) => (
                        <option key={field} value={field}>{field}</option>
                      ))}
                    </select>
                  </div>
                  <label className="settings-hint" style={{ display: 'flex', alignItems: 'center', gap: '0.3rem', marginTop: '1.6rem' }}>
                    <input
                      type="checkbox"
                      checked={draft.stream_usage}
                      disabled={disabled}
                      onChange={(event) => updateDraft(draft.uid, { stream_usage: event.target.checked })}
                    />
                    Ask for token usage in streamed replies
                  </label>
                </div>

                <h3 style={{ color: '#fff', fontSize: '0.95rem', margin: '1rem 0 0.3rem' }}>Models</h3>
                {draft.models.length === 0 && <p className="settings-hint">No models added yet.</p>}
                {draft.models.map((model) => (
                  <ModelEditor
                    key={model.uid}
                    endpointUid={draft.uid}
                    model={model}
                    disabled={disabled}
                    onChange={(next) => updateDraft(draft.uid, (item) => ({
                      models: item.models.map((entry) => (entry.uid === model.uid ? next : entry)),
                    }))}
                    onRemove={() => updateDraft(draft.uid, (item) => ({
                      models: item.models.filter((entry) => entry.uid !== model.uid),
                    }))}
                  />
                ))}
                <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap', alignItems: 'center' }}>
                  <button type="button" className="btn-ghost" onClick={() => handleLoadCatalog(draft)} disabled={disabled}>
                    {busy === `catalog-${draft.uid}` ? 'Loading...' : 'Load model list'}
                  </button>
                  <button
                    type="button"
                    className="btn-ghost"
                    onClick={() => updateDraft(draft.uid, (item) => ({ models: [...item.models, modelDraft()] }))}
                    disabled={disabled}
                  >
                    Add model by id
                  </button>
                </div>
                {Array.isArray(draft.catalog) && draft.catalog.length > 0 && (
                  <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap', alignItems: 'center', marginTop: '0.5rem' }}>
                    <label htmlFor={`oc-${draft.uid}-catalog`} className="settings-hint">Listed models</label>
                    <select
                      id={`oc-${draft.uid}-catalog`}
                      className="input-dark"
                      value={draft.catalogChoice}
                      disabled={disabled}
                      onChange={(event) => updateDraft(draft.uid, { catalogChoice: event.target.value })}
                    >
                      {draft.catalog.map((item) => (
                        <option key={item.model_id} value={item.model_id}>
                          {item.model_id}{item.kind && item.kind !== 'chat' ? ` (${item.kind})` : ''}
                        </option>
                      ))}
                    </select>
                    <button type="button" className="btn-ghost" onClick={() => addCatalogModel(draft)} disabled={disabled || !draft.catalogChoice}>
                      Add selected model
                    </button>
                  </div>
                )}
                <button
                  type="button"
                  className="btn-ghost"
                  style={{ marginTop: '0.8rem' }}
                  onClick={() => setDrafts((current) => current.filter((item) => item.uid !== draft.uid))}
                  disabled={disabled}
                >
                  Remove endpoint
                </button>
              </section>
            ))}

            <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap' }}>
              <button type="button" className="btn-ghost" onClick={() => setDrafts((current) => [...current, endpointDraft()])} disabled={disabled}>
                Add endpoint
              </button>
              <button type="button" className="btn-success-sm" onClick={handleSave} disabled={disabled}>
                {busy === 'save' ? 'Saving...' : 'Save endpoints'}
              </button>
              {configured && !confirmRemove && (
                <button type="button" className="btn-ghost" onClick={() => setConfirmRemove(true)} disabled={disabled}>
                  Remove all endpoints
                </button>
              )}
              {configured && confirmRemove && (
                <>
                  <button type="button" className="btn-danger" onClick={handleRemove} disabled={disabled}>
                    {busy === 'remove' ? 'Removing...' : 'Confirm remove'}
                  </button>
                  <button type="button" className="btn-ghost" onClick={() => setConfirmRemove(false)} disabled={disabled}>
                    Keep
                  </button>
                </>
              )}
            </div>

            {message.text && (
              <div
                className={`test-result-banner ${message.kind === 'error' ? 'test-result-banner--error' : 'test-result-banner--success'}`}
                style={{ marginTop: '1rem' }}
                role={message.kind === 'error' ? 'alert' : 'status'}
              >
                {message.text}
              </div>
            )}
            <p className="settings-hint" style={{ marginTop: '1rem' }}>
              After saving, choose <strong>OpenAI-Compatible</strong> as the provider for any role in Settings.
              Saving replaces the saved list; an endpoint removed here loses its saved key.
            </p>
          </>
        )}
      </div>
    </div>
  );
}
