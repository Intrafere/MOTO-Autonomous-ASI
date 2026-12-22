import React, { useCallback, useEffect, useRef, useState } from 'react';
import { chatLogsAPI } from '../services/api';

function formatBytes(bytes) {
  const value = Number(bytes) || 0;
  if (value < 1024) return `${value} B`;
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KB`;
  if (value < 1024 ** 3) return `${(value / 1024 ** 2).toFixed(1)} MB`;
  return `${(value / 1024 ** 3).toFixed(2)} GB`;
}

const EMPTY_EXPORT = {
  taskId: '',
  taskBundleSha256: '',
  finalProofSha256: '',
  submissionId: '',
  finalProofText: '',
};

/**
 * Advanced Settings section for the desktop-only Save chat logs option.
 *
 * Turning it on saves every model call and Lean check of every run under the
 * data root, so the original chats behind a proof can be packaged for a
 * submission that requires them. The export builds that package.
 */
export default function ChatLogSettingsSection({ capabilities }) {
  const available = capabilities?.chatLogCaptureAvailable === true;
  // null until the backend says what is saved: never show the box unchecked
  // while the saved choice is still loading.
  const [enabled, setEnabled] = useState(null);
  const [saving, setSaving] = useState(false);
  const [runs, setRuns] = useState([]);
  const [selected, setSelected] = useState([]);
  const [form, setForm] = useState(EMPTY_EXPORT);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  // Bumped by every toggle, so a settings read that started earlier cannot
  // overwrite the choice the user just saved.
  const settingVersion = useRef(0);

  const loadSetting = useCallback(async () => {
    const version = settingVersion.current;
    try {
      const data = await chatLogsAPI.getSettings();
      if (version === settingVersion.current) setEnabled(Boolean(data.capture_enabled));
    } catch (err) {
      if (version === settingVersion.current) setError(err?.message || 'Could not load the Save chat logs setting.');
    }
  }, []);

  // The run list reads every saved log and can take a while; the checkbox never
  // depends on it.
  const refresh = useCallback(async () => {
    try {
      const data = await chatLogsAPI.listRuns();
      setRuns(Array.isArray(data.runs) ? data.runs : []);
    } catch (err) {
      setError(err?.message || 'Could not load saved chat logs.');
    }
  }, []);

  useEffect(() => {
    if (!available) return;
    loadSetting();
    refresh();
  }, [available, loadSetting, refresh]);

  if (!available) return null;

  const toggle = async (next) => {
    settingVersion.current += 1;
    const version = settingVersion.current;
    setError('');
    setSaving(true);
    try {
      const data = await chatLogsAPI.setCaptureEnabled(next);
      if (version === settingVersion.current) setEnabled(Boolean(data.capture_enabled));
    } catch (err) {
      if (version === settingVersion.current) setError(err?.message || 'Could not save the setting.');
    } finally {
      if (version === settingVersion.current) setSaving(false);
    }
  };

  const toggleRun = (folder) => {
    setSelected(current => (current.includes(folder)
      ? current.filter(item => item !== folder)
      : [...current, folder]));
  };

  const buildPackage = async () => {
    setBusy(true);
    setError('');
    setResult(null);
    try {
      const data = await chatLogsAPI.exportRuns({
        run_folders: selected,
        task_id: form.taskId.trim(),
        task_bundle_sha256: form.taskBundleSha256.trim(),
        final_proof_sha256: form.finalProofSha256.trim() || null,
        submission_id: form.submissionId.trim() || null,
        final_proof_text: form.finalProofText ? form.finalProofText : null,
      });
      setResult(data);
    } catch (err) {
      setError(err?.message || 'Could not build the package.');
    } finally {
      setBusy(false);
    }
  };

  const update = (field) => (event) => setForm(current => ({ ...current, [field]: event.target.value }));
  const canExport = selected.length > 0 && form.taskId.trim() && form.taskBundleSha256.trim() && !busy;

  return (
    <div className="settings-subsection">
      <div className="settings-subsection-header">
        <h5 className="settings-subsection-title">Chat Logs</h5>
        <p className="settings-subsection-description">
          Save every model call (full prompts, full replies and any readable reasoning the provider returns)
          and every Lean check, in a folder for each run. Prize sites such as conjectures.io require the original
          chats behind a proof, and only calls made while this is on are saved. Logs can grow large, and are
          kept on this computer under the data folder's chat_logs directory.
        </p>
      </div>

      <label className="settings-checkbox-label settings-checkbox-label--stacked">
        <input
          type="checkbox"
          checked={enabled === true}
          disabled={enabled === null || saving}
          onChange={(event) => toggle(event.target.checked)}
        />
        Save chat logs
        {enabled === null && <span className="settings-subsection-description"> (loading…)</span>}
      </label>

      <div style={{ marginTop: '1rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <strong>Saved runs</strong>
          <button type="button" className="secondary-button" onClick={() => { loadSetting(); refresh(); }}>Refresh</button>
        </div>
        {runs.length === 0 ? (
          <p className="settings-subsection-description">No saved runs yet.</p>
        ) : (
          <ul style={{ listStyle: 'none', padding: 0, maxHeight: '14rem', overflowY: 'auto' }}>
            {runs.map(run => (
              <li key={run.folder}>
                <label className="settings-checkbox-label">
                  <input
                    type="checkbox"
                    checked={selected.includes(run.folder)}
                    onChange={() => toggleRun(run.folder)}
                  />
                  {run.workflow_mode} · {run.run_id} · {run.model_calls} model calls · {run.lean_checks} Lean checks
                  {' · '}{formatBytes(run.size_bytes)}
                  {run.last_event_at ? ` · last ${new Date(run.last_event_at).toLocaleString()}` : ''}
                </label>
              </li>
            ))}
          </ul>
        )}
      </div>

      <div style={{ marginTop: '1rem' }}>
        <strong>Build a submission package</strong>
        <p className="settings-subsection-description">
          Copy these values from the problem's page. Paste the exact final proof file so the package can point to
          the reply that produced it.
        </p>
        <div className="settings-row">
          <label htmlFor="chat-log-task-id">Task ID</label>
          <input id="chat-log-task-id" type="text" value={form.taskId} onChange={update('taskId')} />
        </div>
        <div className="settings-row">
          <label htmlFor="chat-log-bundle">Task bundle SHA-256</label>
          <input id="chat-log-bundle" type="text" value={form.taskBundleSha256} onChange={update('taskBundleSha256')} />
        </div>
        <div className="settings-row">
          <label htmlFor="chat-log-proof-sha">Final proof SHA-256</label>
          <input id="chat-log-proof-sha" type="text" value={form.finalProofSha256} onChange={update('finalProofSha256')} />
        </div>
        <div className="settings-row">
          <label htmlFor="chat-log-submission">Submission ID (blank for a new bounty)</label>
          <input id="chat-log-submission" type="text" value={form.submissionId} onChange={update('submissionId')} />
        </div>
        <div className="settings-row">
          <label htmlFor="chat-log-proof">Final proof file</label>
          <textarea id="chat-log-proof" rows={6} value={form.finalProofText} onChange={update('finalProofText')} />
        </div>
        <button type="button" className="primary-button" disabled={!canExport} onClick={buildPackage}>
          {busy ? 'Building…' : 'Build package'}
        </button>
      </div>

      {error && <div className="settings-notice" role="alert">{error}</div>}

      {result && (
        <div className="settings-notice" role="status" style={{ marginTop: '1rem' }}>
          <div><strong>{result.file_name}</strong> ({formatBytes(result.size_bytes)})</div>
          <div>SHA-256: <code>{result.sha256}</code></div>
          <div>{result.events} events · {result.artifacts} files</div>
          <div>{result.ready_for_submission ? 'All package checks passed.' : 'Not ready: see the failed checks below.'}</div>
          <ul>
            {result.checks.filter(check => check.result !== 'passed').map(check => (
              <li key={check.name}>{check.name}: {check.result}</li>
            ))}
            {result.missing_evidence.map(gap => <li key={gap}>{gap}</li>)}
          </ul>
          <button type="button" className="secondary-button" onClick={() => chatLogsAPI.downloadExport(result.file_name)}>
            Download package
          </button>
        </div>
      )}
    </div>
  );
}
