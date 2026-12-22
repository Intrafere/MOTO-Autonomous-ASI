import React, { useEffect, useId, useRef, useState } from 'react';
import AllowedOutputOption from './AllowedOutputOption';
import { OptionExpandToggle, OptionPanel } from './AllowedOutputsRow';
import {
  DIRECTOR_DEFAULT_NO_PROGRESS_HOURS,
  DIRECTOR_MAX_HOURS,
  DIRECTOR_MIN_HOURS,
  normalizeDirectorHours,
} from '../utils/autonomousProfiles';
import './AllowedOutputsRow.css';
import './AdditionalModalitiesRow.css';

// Additional Modalities pill shown above Allowed Outputs in Autonomous
// Research: the Autonomous Director (with its no-progress option card) and the
// developer-only Creativity Emphasis Boost. It sits on its own line so its
// options card never moves the Allowed Outputs pill or the buttons after it.
// Hover text for the Director option. The Director has no model setting of its own.
const DIRECTOR_TITLE = 'Autonomous Director keeps starting new research runs toward your goal until it is verified solved. '
  + 'It uses your existing roles: Main Submitter 1 steps in only when progress stalls or a run ends (for example on a '
  + 'context overflow), decides what to do next, and writes the solution; the Validator checks a solved claim against every requirement of the goal; and the '
  + 'Rigor & Proofs Submitter tries to break it.';

export default function AdditionalModalitiesRow({
  config,
  onConfigChange,
  directorAvailable = true,
  developerModeEnabled = false,
  locked = false,
}) {
  const baseId = useId();
  const panelId = `${baseId}-director-options`;
  const headingId = `${baseId}-director-options-heading`;
  const toggleRef = useRef(null);
  const [panelOpen, setPanelOpen] = useState(false);

  useEffect(() => {
    if (!directorAvailable) setPanelOpen(false);
  }, [directorAvailable]);

  if (!directorAvailable && !developerModeEnabled) return null;

  const update = (changes) => onConfigChange?.({ ...config, ...changes });
  const closePanel = () => {
    setPanelOpen(false);
    toggleRef.current?.focus();
  };

  return (
    <div className="additional-modalities">
      <div
        className="allowed-outputs-row allowed-outputs-row--with-options additional-modalities-row"
        title="Extra ways this run can work, beyond the outputs it produces."
      >
        <span className="allowed-outputs-label">Additional Modalities:</span>
        {directorAvailable && (
          <span className="allowed-output-group">
            <AllowedOutputOption
              usageFeatureId="modalities.autonomous_director"
              title={DIRECTOR_TITLE}
              checked={Boolean(config?.autonomous_director_enabled)}
              onChange={(event) => update({ autonomous_director_enabled: event.target.checked })}
              disabled={locked}
              badgeSuffix="(24/7 Autonomous)"
            >
              Autonomous Director
            </AllowedOutputOption>
            <OptionExpandToggle
              label="Director options"
              expanded={panelOpen}
              panelId={panelId}
              buttonRef={(node) => { toggleRef.current = node; }}
              onToggle={() => setPanelOpen((open) => !open)}
            />
          </span>
        )}
        {directorAvailable && developerModeEnabled && (
          <span className="allowed-outputs-divider" aria-hidden="true" />
        )}
        {developerModeEnabled && (
          <span className="allowed-output-group">
            <AllowedOutputOption
              usageFeatureId="modalities.creativity_emphasis_boost"
              title="Adds extra creativity pressure to some brainstorm submissions. Developer mode only."
              checked={Boolean(config?.creativity_emphasis_boost_enabled)}
              onChange={(event) => update({ creativity_emphasis_boost_enabled: event.target.checked })}
              disabled={locked}
            >
              Creativity Emphasis Boost
            </AllowedOutputOption>
          </span>
        )}
      </div>

      {directorAvailable && panelOpen && (
        <OptionPanel
          id={panelId}
          anchor={toggleRef.current}
          className={`proof-options-panel director-options-panel${config?.autonomous_director_enabled ? '' : ' is-inactive'}`}
          labelledBy={headingId}
          onClose={closePanel}
        >
          <header className="proof-options-panel__header">
            <h4 id={headingId} className="proof-options-panel__title">Director options</h4>
          </header>
          <DirectorHoursField
            label="Step in after no progress for (hours)"
            description="The research runs on its own. The Director steps in when nothing new has been accepted, written, or proved for this long, or when a run ends (for example on a context overflow)."
            value={config?.director_no_progress_hours}
            fallback={DIRECTOR_DEFAULT_NO_PROGRESS_HOURS}
            disabled={locked}
            onCommit={(hours) => update({ director_no_progress_hours: hours })}
          />
          <label className="director-options-panel__checkbox">
            <input
              type="checkbox"
              checked={Boolean(config?.director_resume_on_restart)}
              disabled={locked}
              aria-describedby={`${panelId}-resume-description`}
              onChange={(event) => update({ director_resume_on_restart: event.target.checked })}
            />
            <span className="proof-options-panel__concurrency-copy">
              <span className="proof-options-panel__option-title">Resume after MOTO restarts</span>
              <span id={`${panelId}-resume-description`} className="proof-options-panel__option-description">
                Off: if MOTO closes or restarts, the Director's run stays stopped until you press Start.
                On: the Director starts it again by itself about 20 seconds after MOTO comes back.
                Save &amp; Restart always continues the run, whichever you choose.
              </span>
            </span>
          </label>
          <p className="proof-options-panel__note director-options-panel__warning">
            Open-ended goals may never stop, and the run uses your provider the whole time. It stops
            only when an independent verification and an adversarial check agree the whole goal is solved.
          </p>
          {locked && <p className="proof-options-panel__note">Stop the run to change these options.</p>}
        </OptionPanel>
      )}
    </div>
  );
}

function DirectorHoursField({ label, description, value, fallback, disabled, onCommit }) {
  const inputId = useId();
  const descriptionId = `${inputId}-description`;
  const saved = normalizeDirectorHours(value, fallback);
  const [draft, setDraft] = useState(String(saved));

  useEffect(() => { setDraft(String(saved)); }, [saved]);

  const commit = (raw) => {
    const next = normalizeDirectorHours(raw, saved);
    setDraft(String(next));
    if (next !== saved || value === undefined || value === null) onCommit(next);
  };

  return (
    <div className="director-options-panel__field">
      <div className="proof-options-panel__concurrency-copy">
        <label htmlFor={inputId} className="proof-options-panel__option-title">{label}</label>
        <span id={descriptionId} className="proof-options-panel__option-description">{description}</span>
      </div>
      <input
        id={inputId}
        className="director-options-panel__input"
        type="number"
        min={DIRECTOR_MIN_HOURS}
        max={DIRECTOR_MAX_HOURS}
        step="0.5"
        aria-describedby={descriptionId}
        value={draft}
        disabled={disabled}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={(event) => commit(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter') {
            event.preventDefault();
            commit(event.currentTarget.value);
          }
        }}
      />
    </div>
  );
}
