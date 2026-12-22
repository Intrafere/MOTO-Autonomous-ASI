import React, { useEffect, useId, useRef, useState } from 'react';
import { autonomousAPI } from '../services/api';
import { formatDirectorDecisionLabel } from '../utils/activityStyles';
import HelpTooltip from './HelpTooltip';
import {
  DIRECTOR_DEFAULT_NO_PROGRESS_HOURS,
  DIRECTOR_MAX_HOURS,
  DIRECTOR_MIN_HOURS,
} from '../utils/autonomousProfiles';
import './DirectorCard.css';

const STATUS_LABELS = {
  idle: 'Ready',
  running: 'Researching',
  consulting: 'Reviewing progress',
  waiting: 'Next episode starting soon',
  solved: 'Goal solved',
  stopped: 'Stopped',
};

export const PROMPTS_STARTED_HELP = (
  'New prompts started: how many new research episodes have started from a prompt the '
  + 'Director wrote. Each new prompt keeps your goal first and adds the focus or notes '
  + 'the Director chose. Episode 1 runs your goal as written and is not counted, and '
  + 'neither are restarts of the same episode or fresh sessions that rerun your goal unchanged.'
);

const ERROR_SHOW_MS = 6000;
const FOCUS_MAX_CHARS = 160;
const ASSESSMENT_MAX_CHARS = 220;

const shorten = (text, max) => {
  const value = String(text || '').replace(/\s+/g, ' ').trim();
  return value.length > max ? `${value.slice(0, max - 1).trimEnd()}…` : value;
};

const secondsUntil = (iso) => {
  const time = Date.parse(iso || '');
  if (!Number.isFinite(time)) return null;
  return Math.max(0, Math.round((time - Date.now()) / 1000));
};

const secondsToHours = (seconds, fallback) => {
  const value = Number(seconds);
  if (!Number.isFinite(value) || value <= 0) return fallback;
  return Math.round((value / 3600) * 100) / 100;
};

// Hours typed into the timing editor, or null when outside 0.5 h to 168 h.
export const parseDirectorHours = (raw) => {
  const text = String(raw ?? '').trim();
  if (!text) return null;
  const value = Number(text);
  if (!Number.isFinite(value) || value < DIRECTOR_MIN_HOURS || value > DIRECTOR_MAX_HOURS) return null;
  return value;
};

export const formatCountdown = (seconds) => {
  const value = Math.max(0, Math.round(Number(seconds) || 0));
  const hours = Math.floor(value / 3600);
  const minutes = Math.floor((value % 3600) / 60);
  const secs = value % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${secs}s`;
  return `${secs}s`;
};

/**
 * Workflow panel card for the 24/7 Autonomous Director. Its state comes from
 * the Autonomous status App already polls; control replies show at once until
 * the next status arrives.
 */
export default function DirectorCard({ director, onOpenSolution }) {
  const [latest, setLatest] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [remaining, setRemaining] = useState(null);
  const [timingOpen, setTimingOpen] = useState(false);
  const [noProgressDraft, setNoProgressDraft] = useState('');
  const mountedRef = useRef(true);
  const baseId = useId();
  const timingPanelId = `${baseId}-timing`;
  const noProgressInputId = `${baseId}-no-progress-hours`;

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  useEffect(() => { setLatest(null); }, [director]);

  useEffect(() => {
    if (!error) return undefined;
    const timer = setTimeout(() => setError(''), ERROR_SHOW_MS);
    return () => clearTimeout(timer);
  }, [error]);

  const state = latest || director;
  const waitingUntil = state?.waiting_until;
  const waiting = state?.status === 'waiting';

  useEffect(() => {
    if (!waiting || !waitingUntil) {
      setRemaining(null);
      return undefined;
    }
    setRemaining(secondsUntil(waitingUntil));
    const timer = setInterval(() => setRemaining(secondsUntil(waitingUntil)), 1000);
    return () => clearInterval(timer);
  }, [waiting, waitingUntil]);

  // A Director that stopped for the user's repair stays visible so its next step is clear.
  const stoppedForRepair = state?.status === 'stopped' && state?.stopped_reason === 'repair_required';
  if (!state || (!state.enabled && !state.solved && !stoppedForRepair)) return null;

  const solved = Boolean(state.solved);
  const controllable = state.enabled && !solved && state.status !== 'stopped';
  const decision = state.last_decision;
  const assessment = shorten(decision?.progress_assessment, ASSESSMENT_MAX_CHARS);
  const focus = shorten(state.sub_goal, FOCUS_MAX_CHARS);

  const promptsStarted = Math.max(0, Math.floor(Number(state.prompts_started) || 0));
  const noProgressHours = secondsToHours(state.no_progress_seconds, DIRECTOR_DEFAULT_NO_PROGRESS_HOURS);

  const toggleTiming = () => {
    if (!timingOpen) {
      setNoProgressDraft(String(noProgressHours));
    }
    setTimingOpen((open) => !open);
  };

  const saveTiming = async (event) => {
    event.preventDefault();
    const noProgress = parseDirectorHours(noProgressDraft);
    if (noProgress === null) {
      setError(`Enter hours from ${DIRECTOR_MIN_HOURS} to ${DIRECTOR_MAX_HOURS}.`);
      return;
    }
    setBusy(true);
    setError('');
    try {
      const reply = await autonomousAPI.setDirectorOptions({
        no_progress_seconds: Math.round(noProgress * 3600),
      });
      if (!mountedRef.current) return;
      if (reply?.director) setLatest(reply.director);
      setTimingOpen(false);
    } catch (err) {
      if (mountedRef.current) setError(err?.message || 'The Director did not accept that time.');
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  };

  const runControl = async (action) => {
    setBusy(true);
    setError('');
    try {
      const reply = await autonomousAPI.controlDirector(action);
      if (mountedRef.current && reply?.director) setLatest(reply.director);
    } catch (err) {
      if (mountedRef.current) setError(err?.message || 'The Director did not accept that request.');
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  };

  return (
    <section className={`director-card ${solved ? 'is-solved' : ''}`} aria-label="Autonomous Director">
      <div className="director-card__header">
        <strong>24/7 Director</strong>
        <span className="director-card__status">
          {STATUS_LABELS[state.status] || state.status}
          <HelpTooltip
            label={`New prompts started by the Director: ${promptsStarted}. What is this?`}
            buttonContent={promptsStarted}
            anchorClassName="director-card__prompts"
            buttonClassName="director-card__prompts-count"
            popupClassName="help-tooltip-popup--fixed"
            useFixedPosition
          >
            {PROMPTS_STARTED_HELP}
          </HelpTooltip>
        </span>
      </div>
      <div className="director-card__line">Episode {state.episode || 1}</div>
      {focus && (
        <div className="director-card__line" title={state.sub_goal}>Current focus: {focus}</div>
      )}
      {decision && (
        <div className="director-card__line">
          Last review: {formatDirectorDecisionLabel(decision.decision)}
          {assessment ? ` - ${assessment}` : ''}
        </div>
      )}
      {remaining !== null && (
        <div className="director-card__line" role="timer">
          Next episode in {formatCountdown(remaining)}
        </div>
      )}
      {stoppedForRepair && (
        <div className="director-card__line" role="status">
          Stopped for your repair: fix the failing model or setting in Settings, then press
          Start with the 24/7 Director on to continue this episode.
        </div>
      )}
      {state.stop_after_episode && controllable && (
        <div className="director-card__line">Stops when this episode ends.</div>
      )}
      {solved && (
        <div className="director-card__solved">
          <span>★ Goal solved</span>
          <button type="button" onClick={() => onOpenSolution?.()}>View solution</button>
        </div>
      )}
      {controllable && (
        <div className="director-card__actions">
          <button
            type="button"
            disabled={busy || state.review_requested}
            onClick={() => runControl('review_now')}
          >
            {state.review_requested ? 'Review requested' : 'Review now'}
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => runControl(state.stop_after_episode ? 'cancel_stop_after_episode' : 'stop_after_episode')}
          >
            {state.stop_after_episode ? 'Keep going' : 'Stop after this episode'}
          </button>
          <button
            type="button"
            aria-expanded={timingOpen}
            aria-controls={timingPanelId}
            onClick={toggleTiming}
          >
            Timing
          </button>
        </div>
      )}
      {controllable && !timingOpen && (
        <div className="director-card__line">
          Steps in after {noProgressHours} h without a new verified proof or paper, or when a run ends.
        </div>
      )}
      {controllable && timingOpen && (
        <form id={timingPanelId} className="director-card__timing" noValidate onSubmit={saveTiming}>
          <label htmlFor={noProgressInputId}>Step in after no progress for (hours)</label>
          <input
            id={noProgressInputId}
            type="number"
            min={DIRECTOR_MIN_HOURS}
            max={DIRECTOR_MAX_HOURS}
            step="0.5"
            value={noProgressDraft}
            disabled={busy}
            onChange={(event) => setNoProgressDraft(event.target.value)}
          />
          <div className="director-card__actions">
            <button type="submit" disabled={busy}>Save</button>
            <button type="button" disabled={busy} onClick={() => setTimingOpen(false)}>Cancel</button>
          </div>
        </form>
      )}
      {error && <div className="director-card__error" role="alert">{error}</div>}
    </section>
  );
}
