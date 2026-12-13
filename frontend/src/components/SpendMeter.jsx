import React, { useCallback, useEffect, useRef, useState } from 'react';
import { spendAPI } from '../services/api';
import './SpendMeter.css';

export const formatUsd = (value) => {
  const amount = Number(value);
  if (!Number.isFinite(amount)) return '$0.00';
  if (amount > 0 && amount < 0.01) return `$${amount.toFixed(4)}`;
  return `$${amount.toFixed(2)}`;
};

const priceDraft = (price) => ({
  input: price && price.source === 'user' ? String(price.input_per_million ?? '') : '',
  output: price && price.source === 'user' ? String(price.output_per_million ?? '') : '',
});

const buildDrafts = (models = []) => Object.fromEntries(
  models.map((entry) => [entry.model, priceDraft(entry.price)]),
);

const parsePrice = (text) => {
  const trimmed = String(text ?? '').trim();
  if (!trimmed) return null;
  const value = Number(trimmed);
  return Number.isFinite(value) && value >= 0 ? value : NaN;
};

const formatDate = (iso) => {
  const time = Date.parse(iso || '');
  return Number.isFinite(time) ? new Date(time).toLocaleDateString() : '';
};

/**
 * Estimated spend in the workflow panel. Live totals arrive with every token
 * update (`summary`); the full snapshot (models, prices) loads from /api/spend.
 */
export default function SpendMeter({ summary }) {
  const [spend, setSpend] = useState(summary || null);
  const [editing, setEditing] = useState(false);
  const [drafts, setDrafts] = useState({});
  const [targetDraft, setTargetDraft] = useState('');
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [confirmReset, setConfirmReset] = useState(false);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  useEffect(() => {
    if (summary && typeof summary === 'object') {
      setSpend((prev) => ({ ...(prev || {}), ...summary }));
    }
  }, [summary]);

  const loadSnapshot = useCallback(async () => {
    try {
      const snapshot = await spendAPI.getSpend();
      if (!mountedRef.current || !snapshot) return null;
      const { success, ...rest } = snapshot;
      setSpend(rest);
      return rest;
    } catch {
      return null;
    }
  }, []);

  useEffect(() => { loadSnapshot(); }, [loadSnapshot]);

  const openEditor = async () => {
    if (editing) {
      setEditing(false);
      setConfirmReset(false);
      return;
    }
    setMessage('');
    const snapshot = (await loadSnapshot()) || spend || {};
    if (!mountedRef.current) return;
    setDrafts(buildDrafts(snapshot.models));
    setTargetDraft(snapshot.daily_target_usd ? String(snapshot.daily_target_usd) : '');
    setEditing(true);
  };

  const handleSave = async () => {
    const prices = {};
    const models = spend?.models || [];
    for (const entry of models) {
      const draft = drafts[entry.model] || { input: '', output: '' };
      const original = priceDraft(entry.price);
      if (draft.input === original.input && draft.output === original.output) continue;
      const input = parsePrice(draft.input);
      const output = parsePrice(draft.output);
      if (input === null && output === null) {
        prices[entry.model] = null;
      } else if (Number.isNaN(input) || Number.isNaN(output) || input === null || output === null) {
        setMessage(`Enter both prices for ${entry.model}, or leave both empty.`);
        return;
      } else {
        prices[entry.model] = { input_per_million: input, output_per_million: output };
      }
    }
    const target = parsePrice(targetDraft);
    if (Number.isNaN(target) || target === 0) {
      setMessage('The daily target must be a positive amount, or empty for none.');
      return;
    }
    const targetChanged = (target ?? null) !== (spend?.daily_target_usd ?? null);
    setBusy(true);
    setMessage('');
    try {
      await spendAPI.setSpendSettings({
        prices,
        daily_target_usd: target,
        update_daily_target: targetChanged,
      });
      const snapshot = await loadSnapshot();
      if (!mountedRef.current) return;
      if (snapshot) setDrafts(buildDrafts(snapshot.models));
      setMessage('Saved.');
    } catch (err) {
      if (mountedRef.current) setMessage(err?.message || 'Could not save spend settings.');
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  };

  const handleReset = async () => {
    setBusy(true);
    setMessage('');
    try {
      await spendAPI.resetSpend();
      await loadSnapshot();
      if (mountedRef.current) {
        setConfirmReset(false);
        setMessage('Spend counts reset.');
      }
    } catch (err) {
      if (mountedRef.current) setMessage(err?.message || 'Could not reset spend counts.');
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  };

  if (!spend) return null;

  const target = Number(spend.daily_target_usd) || 0;
  const today = Number(spend.today_cost_usd) || 0;
  const expected = Number(spend.expected_by_now_usd) || 0;
  const unpriced = Array.isArray(spend.unpriced_models) ? spend.unpriced_models.length : 0;
  const progress = target ? Math.min(1, today / target) : 0;
  const models = spend.models || [];

  return (
    <div className="spend-meter" role="group" aria-label="Estimated spend">
      <div className="token-stats-heading">Spend</div>
      <div className="token-row">
        <span className="token-label">Today</span>
        <span className="token-value">{formatUsd(today)}</span>
      </div>
      {target > 0 && (
        <>
          <div className="token-row">
            <span className="token-label">Daily target</span>
            <span className="token-value">{formatUsd(target)}</span>
          </div>
          <div
            className={`spend-meter__bar ${today > expected ? 'is-ahead' : ''}`}
            role="progressbar"
            aria-label="Today's spend against the daily target"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(progress * 100)}
          >
            <span style={{ width: `${progress * 100}%` }} />
          </div>
          <div className="spend-meter__note">
            {today > expected
              ? `Ahead of pace (expected ${formatUsd(expected)} by now)`
              : `On pace (expected ${formatUsd(expected)} by now)`}
          </div>
        </>
      )}
      <div className="token-row">
        <span className="token-label">
          Total{spend.tracking_since ? ` since ${formatDate(spend.tracking_since)}` : ''}
        </span>
        <span className="token-value">{formatUsd(spend.total_cost_usd)}</span>
      </div>
      {unpriced > 0 && (
        <div className="spend-meter__note">
          {unpriced} model{unpriced === 1 ? ' has' : 's have'} no price yet and {unpriced === 1 ? 'is' : 'are'} not counted.
        </div>
      )}
      <div className="spend-meter__note">An estimate for your information only; it never stops a run.</div>

      <button type="button" className="per-model-toggle" onClick={openEditor} aria-expanded={editing}>
        {editing ? '▾' : '▸'} Prices and target
      </button>
      {editing && (
        <div className="spend-meter__editor">
          {models.length === 0 && (
            <div className="spend-meter__note">Models appear here after their first call.</div>
          )}
          {models.map((entry) => {
            const draft = drafts[entry.model] || { input: '', output: '' };
            const known = entry.price && entry.price.source !== 'user' ? entry.price : null;
            return (
              <div key={entry.model} className="spend-meter__model">
                <div className="model-name" title={entry.model}>{entry.model}</div>
                <div className="spend-meter__fields">
                  <label>
                    <span>Input $/M</span>
                    <input
                      type="number"
                      min="0"
                      step="any"
                      value={draft.input}
                      placeholder={known ? String(known.input_per_million) : ''}
                      aria-label={`Input price per million tokens for ${entry.model}`}
                      onChange={(e) => {
                        const { value } = e.target;
                        setDrafts((prev) => ({ ...prev, [entry.model]: { ...(prev[entry.model] || draft), input: value } }));
                      }}
                    />
                  </label>
                  <label>
                    <span>Output $/M</span>
                    <input
                      type="number"
                      min="0"
                      step="any"
                      value={draft.output}
                      placeholder={known ? String(known.output_per_million) : ''}
                      aria-label={`Output price per million tokens for ${entry.model}`}
                      onChange={(e) => {
                        const { value } = e.target;
                        setDrafts((prev) => ({ ...prev, [entry.model]: { ...(prev[entry.model] || draft), output: value } }));
                      }}
                    />
                  </label>
                </div>
                {known && <div className="spend-meter__note">Using the provider's listed price unless you set one.</div>}
              </div>
            );
          })}
          <label className="spend-meter__target">
            <span>Daily target (USD, empty for none)</span>
            <input
              type="number"
              min="0"
              step="any"
              value={targetDraft}
              aria-label="Daily spend target in US dollars"
              onChange={(e) => setTargetDraft(e.target.value)}
            />
          </label>
          <div className="spend-meter__actions">
            <button type="button" onClick={handleSave} disabled={busy}>Save</button>
            {!confirmReset ? (
              <button type="button" onClick={() => setConfirmReset(true)} disabled={busy}>Reset counts</button>
            ) : (
              <>
                <span className="spend-meter__note">Reset all spend counts?</span>
                <button type="button" onClick={handleReset} disabled={busy}>Yes, reset</button>
                <button type="button" onClick={() => setConfirmReset(false)} disabled={busy}>Cancel</button>
              </>
            )}
          </div>
        </div>
      )}
      {message && <div className="spend-meter__note" role="status">{message}</div>}
    </div>
  );
}
