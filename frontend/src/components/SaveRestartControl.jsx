import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import useModalDialogFocus from '../hooks/useModalDialogFocus';
import { systemAPI } from '../services/api';
import { websocket } from '../services/websocket';
import './settings-common.css';
import './SaveRestartControl.css';

export const RESTART_POLL_INTERVAL_MS = 1500;
export const RESTART_TIMEOUT_MS = 5 * 60 * 1000;

function reloadCurrentPage() {
  window.location.reload();
}

const PHASES = [
  { key: 'closing', label: 'Saving progress and closing' },
  { key: 'starting', label: 'Starting again' },
  { key: 'resuming', label: 'Resuming your work' },
];

function describeProofRun(run) {
  const title = run.source_title || run.source_id || 'Proof check';
  const mode = run.run_mode_label || run.run_mode || '';
  const round = Number(run.last_completed_round) > 0 ? `, round ${run.last_completed_round}` : '';
  return `${title}${mode ? ` (${mode}${round})` : round}`;
}

function RestartPlanSummary({ plan }) {
  if (!plan) return null;
  const proofRuns = Array.isArray(plan.proof_runs) ? plan.proof_runs : [];
  const notes = Array.isArray(plan.notes) ? plan.notes : [];
  const nothingRunning = plan.nothing_running || (!plan.workflow && proofRuns.length === 0);
  return (
    <div className="save-restart-plan">
      {nothingRunning ? (
        <p>Nothing is running, so MOTO simply restarts.</p>
      ) : (
        <>
          <p>After the restart, MOTO resumes:</p>
          <ul aria-label="Work that will resume">
            {plan.workflow && <li>{plan.workflow.label || plan.workflow.mode}</li>}
            {proofRuns.map((run) => (
              <li key={`${run.source_type}:${run.source_id}`}>{describeProofRun(run)}</li>
            ))}
          </ul>
        </>
      )}
      {notes.length > 0 && (
        <ul className="save-restart-notes" aria-label="Notes">
          {notes.map((note) => <li key={note}>{note}</li>)}
        </ul>
      )}
    </div>
  );
}

// The frontend proxy answers these when the backend connection drops mid-request.
const BACKEND_GONE_STATUSES = new Set([502, 503, 504]);

const planHasWork = (plan) => Boolean(plan && (plan.workflow || (plan.proof_runs || []).length));

function SaveRestartConfirmModal({ onCancel, onConfirm }) {
  const dialogRef = useRef(null);
  const cancelRef = useRef(null);
  const [status, setStatus] = useState(null);
  const [loadError, setLoadError] = useState('');
  const [submitError, setSubmitError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  useModalDialogFocus({ dialogRef, initialFocusRef: cancelRef, onEscape: submitting ? undefined : onCancel });

  useEffect(() => {
    let cancelled = false;
    systemAPI.getRestartStatus()
      .then((result) => { if (!cancelled) setStatus(result); })
      .catch((error) => { if (!cancelled) setLoadError(error?.message || 'Could not load what will resume.'); });
    return () => { cancelled = true; };
  }, []);

  const available = Boolean(status?.available) && !status?.restart_pending;
  const unavailableReason = status?.restart_pending
    ? 'A restart is already in progress.'
    : (status && !status.available ? (status.unavailable_reason || 'Save & Restart is not available right now.') : '');

  const handleConfirm = async () => {
    setSubmitting(true);
    setSubmitError('');
    let bootId = status?.boot_id || null;
    let plan = status?.plan || null;
    try {
      const result = await systemAPI.requestRestart();
      bootId = result?.boot_id || bootId;
      plan = result?.plan || plan;
    } catch (error) {
      if (error?.status && !BACKEND_GONE_STATUSES.has(error.status)) {
        setSubmitError(error.message || 'MOTO could not restart.');
        setSubmitting(false);
        return;
      }
      // No answer (or the frontend proxy saying the backend went away): the
      // backend may already be closing, so treat it as started. If it is not,
      // the progress view times out and says so.
    }
    onConfirm(bootId, planHasWork(plan));
  };

  return (
    <div className="inline-modal-overlay save-restart-overlay" onClick={(event) => !submitting && event.target === event.currentTarget && onCancel()}>
      <section ref={dialogRef} className="inline-modal-content save-restart-modal" role="dialog" aria-modal="true" aria-labelledby="save-restart-title" aria-describedby="save-restart-summary">
        <h2 id="save-restart-title">Save &amp; Restart MOTO?</h2>
        <div id="save-restart-summary">
          <p>Your progress is saved. MOTO&apos;s backend closes and opens again; this page reloads by itself when it is back, usually within a minute.</p>
          {!status && !loadError && <p role="status">Checking what is running…</p>}
          {loadError && <p className="save-restart-error" role="alert">{loadError}</p>}
          <RestartPlanSummary plan={status?.plan} />
          <p>Model calls that were in progress are sent again after the restart. A call that was cut off may still be billed.</p>
          {unavailableReason && <p className="save-restart-error" role="alert">{unavailableReason}</p>}
          {submitError && <p className="save-restart-error" role="alert">{submitError}</p>}
        </div>
        <footer className="save-restart-footer">
          <button ref={cancelRef} type="button" className="save-restart-secondary" onClick={onCancel} disabled={submitting}>Cancel</button>
          <button type="button" className="save-restart-primary" onClick={handleConfirm} disabled={!available || submitting}>
            {submitting ? 'Restarting…' : 'Save & Restart'}
          </button>
        </footer>
      </section>
    </div>
  );
}

export function SaveRestartProgress({ previousBootId, expectedWork = false, reloadPage = reloadCurrentPage }) {
  const reloadRef = useRef(null);
  const [phase, setPhase] = useState('closing');
  const [failedItems, setFailedItems] = useState(null);
  const [timedOut, setTimedOut] = useState(false);

  useEffect(() => {
    let stopped = false;
    let timer = null;
    const startedAt = Date.now();
    const poll = async () => {
      if (stopped) return;
      if (Date.now() - startedAt >= RESTART_TIMEOUT_MS) {
        setTimedOut(true);
        return;
      }
      try {
        const status = await systemAPI.getRestartStatus();
        if (stopped) return;
        const isNewBackend = status?.boot_id && status.boot_id !== previousBootId;
        if (!isNewBackend) {
          setPhase('closing');
        } else {
          const restoreState = status?.restore?.state;
          if (restoreState === 'done' || restoreState === 'none') {
            const items = Array.isArray(status.restore?.items) ? status.restore.items : [];
            const failed = items.filter((item) => item.status !== 'resumed');
            if (restoreState === 'none' && expectedWork) {
              // The new backend applied no restart plan, so nothing was resumed.
              failed.push({
                label: 'Your running work',
                detail: 'MOTO restarted but did not find its saved restart plan, so nothing was resumed. Its progress is saved: press Start to continue.',
              });
            }
            if (failed.length === 0) {
              reloadPage();
            } else {
              setFailedItems(failed);
            }
            return;
          }
          setPhase('resuming');
        }
      } catch {
        if (!stopped) setPhase((current) => (current === 'closing' ? 'starting' : current));
      }
      if (!stopped) timer = setTimeout(poll, RESTART_POLL_INTERVAL_MS);
    };
    timer = setTimeout(poll, RESTART_POLL_INTERVAL_MS);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [previousBootId, expectedWork, reloadPage]);

  const finished = Boolean(failedItems) || timedOut;
  useEffect(() => {
    if (finished) reloadRef.current?.focus();
  }, [finished]);

  const phaseIndex = PHASES.findIndex((entry) => entry.key === phase);
  return (
    <div className="save-restart-progress-overlay">
      <section className="save-restart-progress" role="alertdialog" aria-modal="true" aria-labelledby="save-restart-progress-title" aria-describedby="save-restart-progress-status">
        <h2 id="save-restart-progress-title">{finished ? 'MOTO restarted' : 'Restarting MOTO…'}</h2>
        <div id="save-restart-progress-status" aria-live="polite">
          {!finished && (
            <ol className="save-restart-phases">
              {PHASES.map((entry, index) => (
                <li key={entry.key} className={index < phaseIndex ? 'is-done' : (index === phaseIndex ? 'is-current' : '')} aria-current={index === phaseIndex ? 'step' : undefined}>
                  {entry.label}
                </li>
              ))}
            </ol>
          )}
          {failedItems && (
            <>
              <p>MOTO is back, but some work did not resume or needs you:</p>
              <ul className="save-restart-failed">
                {failedItems.map((item, index) => (
                  <li key={`${item.label}-${index}`}><strong>{item.label}</strong>{item.detail ? `: ${item.detail}` : ''}</li>
                ))}
              </ul>
            </>
          )}
          {timedOut && (
            <p className="save-restart-error">
              MOTO did not come back within 5 minutes. Check the MOTO backend window, and restart_helper.log in MOTO&apos;s log folder, for what went wrong.
            </p>
          )}
        </div>
        {finished && (
          <footer className="save-restart-footer">
            <button ref={reloadRef} type="button" className="save-restart-primary" onClick={reloadPage}>Reload page</button>
          </footer>
        )}
      </section>
    </div>
  );
}

export default function SaveRestartControl() {
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [restartBootId, setRestartBootId] = useState(undefined);
  const [expectedWork, setExpectedWork] = useState(false);

  const handleConfirmed = useCallback((bootId, hasWork) => {
    setConfirmOpen(false);
    websocket.disconnect();
    setExpectedWork(Boolean(hasWork));
    setRestartBootId(bootId);
  }, []);

  return (
    <>
      <button
        type="button"
        className="moto-version-button save-restart-button"
        onClick={() => setConfirmOpen(true)}
        aria-haspopup="dialog"
        disabled={restartBootId !== undefined}
      >
        Save &amp; Restart
      </button>
      {/* Rendered on the page body: the header's transform would otherwise
          confine these full-screen layers to the header box. */}
      {confirmOpen && createPortal(
        <SaveRestartConfirmModal onCancel={() => setConfirmOpen(false)} onConfirm={handleConfirmed} />,
        document.body,
      )}
      {restartBootId !== undefined && createPortal(
        <SaveRestartProgress previousBootId={restartBootId} expectedWork={expectedWork} />,
        document.body,
      )}
    </>
  );
}
