import React, { useEffect, useId, useState } from 'react';
import HelpTooltip from './HelpTooltip';
import {
  defaultTemperatureDescription,
  formatTemperature,
  normalizeRoleTemperature,
  ROLE_TEMPERATURE_FALLBACK_START,
  ROLE_TEMPERATURE_MAX,
  ROLE_TEMPERATURE_MIN,
  ROLE_TEMPERATURE_STEP,
  roleTemperatureSupport,
  spreadTemperature,
} from '../utils/roleTemperature';
import {
  formatMaxCallSeconds,
  normalizeRoleMaxCallSeconds,
  ROLE_MAX_CALL_SECONDS_MAX,
  ROLE_MAX_CALL_SECONDS_MIN,
  ROLE_MAX_CALL_SECONDS_START,
} from '../utils/roleMaxCallTime';

const DUPLICATE_NOTE = 'Duplicate submitters running this same model step away from this value (or from the published default, else 1.0) by 0.1 at a time: +0.1, −0.1, +0.2, −0.2 and so on.';

export function RoleTemperatureControl({
  temperature,
  onTemperatureChange,
  provider,
  modelId,
  openRouterModel = null,
  disabled = false,
  showDuplicateNote = false,
  temperatureVariant = 0,
  localFallbackAvailable = true,
}) {
  const controlId = useId();
  const hintId = `${controlId}-hint`;
  const support = roleTemperatureSupport(provider, modelId, openRouterModel);
  const stored = normalizeRoleTemperature(temperature);
  const custom = support.supported && stored !== null;
  const [draft, setDraft] = useState(custom ? String(stored) : '');

  // Follow a stored value changed from outside the field, but never rewrite text
  // the user is still typing that already reads as that value ("1.0" for 1).
  // Leaving the field writes it in its plain form.
  useEffect(() => {
    if (stored !== null) {
      setDraft((current) => (normalizeRoleTemperature(current) === stored ? current : String(stored)));
    }
  }, [stored]);

  const modelName = openRouterModel?.name || modelId;
  const defaultHint = support.publishedDefault !== null
    ? `Default: sends nothing, so ${modelName || 'the model'} uses its own default temperature, ${formatTemperature(support.publishedDefault)}.`
    : `Default: sends nothing, so the provider uses the model's own default. No default temperature was found for this model; the standard is ${formatTemperature(ROLE_TEMPERATURE_FALLBACK_START)}.`;

  // A duplicate copy of the same model runs at a spread value, not at its setting.
  const spreadAnchor = stored ?? support.publishedDefault ?? ROLE_TEMPERATURE_FALLBACK_START;
  const spreadValue = temperatureVariant > 0 ? spreadTemperature(spreadAnchor, temperatureVariant) : null;
  const spreadOffset = spreadValue === null ? 0 : Math.round((spreadValue - spreadAnchor) * 100) / 100;
  const spreadNote = spreadValue === null ? '' : (
    `This submitter is copy ${temperatureVariant + 1} of this same model, so it runs at temperature ${formatTemperature(spreadValue)} `
    + `(${spreadOffset >= 0 ? '+' : '−'}${formatTemperature(Math.abs(spreadOffset))} from `
    + `${stored !== null ? 'its setting' : (support.publishedDefault !== null ? 'the model default' : 'the standard')} ${formatTemperature(spreadAnchor)}).`
  );

  const changeMode = (mode) => {
    if (mode === 'default') {
      onTemperatureChange(null);
      return;
    }
    const start = support.publishedDefault ?? ROLE_TEMPERATURE_FALLBACK_START;
    setDraft(String(start));
    onTemperatureChange(start);
  };

  const changeValue = (raw) => {
    setDraft(raw);
    const next = normalizeRoleTemperature(raw);
    if (next !== null) {
      onTemperatureChange(next);
    }
  };

  const settleValue = () => {
    const next = normalizeRoleTemperature(draft);
    if (next === null) {
      onTemperatureChange(null);
      setDraft('');
    } else {
      setDraft(String(next));
    }
  };

  return (
    <div className="settings-row role-temperature-control">
      <div className="role-temperature-label-row">
        <label htmlFor={`${controlId}-mode`}>Temperature</label>
        {!support.supported && (
          <HelpTooltip
            label="Why temperature is unavailable"
            buttonContent="Why?"
            buttonClassName="help-tooltip-btn--text"
            popupClassName="help-tooltip-popup--fixed"
            useFixedPosition
          >
            {support.reason}
          </HelpTooltip>
        )}
      </div>
      <div
        className="role-temperature-inputs"
        title={support.supported ? undefined : support.reason}
      >
        <select
          id={`${controlId}-mode`}
          value={custom ? 'custom' : 'default'}
          onChange={(event) => changeMode(event.target.value)}
          disabled={disabled || !support.supported}
          aria-describedby={hintId}
        >
          <option value="default">{`Default (${defaultTemperatureDescription(support.publishedDefault)})`}</option>
          <option value="custom">Custom</option>
        </select>
        {custom && (
          <input
            type="number"
            aria-label="Custom temperature"
            min={ROLE_TEMPERATURE_MIN}
            max={ROLE_TEMPERATURE_MAX}
            step={ROLE_TEMPERATURE_STEP}
            value={draft}
            disabled={disabled}
            onChange={(event) => changeValue(event.target.value)}
            onBlur={settleValue}
          />
        )}
      </div>
      <small id={hintId} className="settings-hint">
        {support.supported
          ? (custom
            ? `Sends temperature ${formatTemperature(stored)} for this role.`
            : defaultHint)
          : support.reason}
      </small>
      {!support.supported && stored !== null && (
        <div className="role-temperature-saved">
          <small className="settings-hint">
            {`Your saved temperature ${formatTemperature(stored)} is kept but not sent to this model. It is used ${localFallbackAvailable ? 'if this role falls back to a local model, or ' : ''}if you switch to a model that accepts one.`}
          </small>
          <button
            type="button"
            className="role-temperature-clear"
            onClick={() => onTemperatureChange(null)}
            disabled={disabled}
          >
            Clear saved temperature
          </button>
        </div>
      )}
      {spreadNote && support.supported && (
        <small className="settings-hint role-temperature-spread">{spreadNote}</small>
      )}
      {showDuplicateNote && support.supported && (
        <small className="settings-hint">{DUPLICATE_NOTE}</small>
      )}
    </div>
  );
}

// Optional per-role Max call time: Off (default) never stops a call; a custom
// number of seconds stops one role call that runs longer and retries it.
export function RoleMaxCallTimeControl({ maxCallSeconds, onMaxCallSecondsChange, disabled = false }) {
  const controlId = useId();
  const hintId = `${controlId}-hint`;
  const stored = normalizeRoleMaxCallSeconds(maxCallSeconds);
  const custom = stored !== null;
  const [draft, setDraft] = useState(custom ? String(stored) : '');
  const [invalid, setInvalid] = useState(false);

  useEffect(() => {
    if (stored !== null) {
      setDraft((current) => (normalizeRoleMaxCallSeconds(current) === stored ? current : String(stored)));
      setInvalid(false);
    }
  }, [stored]);

  const changeMode = (mode) => {
    setInvalid(false);
    if (mode === 'off') {
      onMaxCallSecondsChange(null);
      return;
    }
    setDraft(String(ROLE_MAX_CALL_SECONDS_START));
    onMaxCallSecondsChange(ROLE_MAX_CALL_SECONDS_START);
  };

  const changeValue = (raw) => {
    setDraft(raw);
    const next = normalizeRoleMaxCallSeconds(raw);
    setInvalid(next === null);
    if (next !== null) {
      onMaxCallSecondsChange(next);
    }
  };

  // Leaving the field with text that is not a valid limit restores the saved value.
  const settleValue = () => {
    setInvalid(false);
    setDraft(stored === null ? '' : String(stored));
  };

  return (
    <div className="settings-row role-temperature-control role-max-call-time-control">
      <div className="role-temperature-label-row">
        <label htmlFor={`${controlId}-mode`}>Max call time</label>
      </div>
      <div className="role-temperature-inputs">
        <select
          id={`${controlId}-mode`}
          value={custom ? 'custom' : 'off'}
          onChange={(event) => changeMode(event.target.value)}
          disabled={disabled || !onMaxCallSecondsChange}
          aria-describedby={hintId}
        >
          <option value="off">Off</option>
          <option value="custom">Custom</option>
        </select>
        {custom && (
          <input
            type="number"
            aria-label="Max call time in seconds"
            min={ROLE_MAX_CALL_SECONDS_MIN}
            max={ROLE_MAX_CALL_SECONDS_MAX}
            step={1}
            value={draft}
            disabled={disabled}
            aria-invalid={invalid || undefined}
            onChange={(event) => changeValue(event.target.value)}
            onBlur={settleValue}
          />
        )}
      </div>
      <small id={hintId} className="settings-hint">
        {custom
          ? `Stops one call of this role after ${formatMaxCallSeconds(stored)} (${stored} s) and retries it. Most providers still bill a stopped call.`
          : 'Off: a call of this role is never stopped for taking long.'}
      </small>
      {invalid && (
        <small className="settings-hint" role="alert">
          {`Enter a whole number of seconds from ${ROLE_MAX_CALL_SECONDS_MIN} to ${ROLE_MAX_CALL_SECONDS_MAX}.`}
        </small>
      )}
    </div>
  );
}

// Collapsed "Advanced" section on a role card: the role's reasoning-effort
// control (passed as children), its temperature, and its Max call time.
export default function RoleAdvancedSettings({
  children,
  temperature,
  onTemperatureChange,
  maxCallSeconds = null,
  onMaxCallSecondsChange,
  provider,
  modelId,
  openRouterModel = null,
  disabled = false,
  showDuplicateNote = false,
  temperatureVariant = 0,
  localFallbackAvailable = true,
  roleName = '',
}) {
  const [open, setOpen] = useState(false);
  const bodyId = useId();
  return (
    <div className="role-advanced-settings">
      <button
        type="button"
        className="role-advanced-trigger"
        aria-expanded={open}
        aria-controls={open ? bodyId : undefined}
        aria-label={roleName ? `Advanced settings for ${roleName}` : undefined}
        onClick={() => setOpen((value) => !value)}
      >
        <span>Advanced</span>
        <span className={`collapse-chevron${open ? ' collapse-chevron--open' : ''}`} aria-hidden="true">▾</span>
      </button>
      {open && (
        <div id={bodyId} className="role-advanced-body">
          {children}
          <RoleTemperatureControl
            temperature={temperature}
            onTemperatureChange={onTemperatureChange}
            provider={provider}
            modelId={modelId}
            openRouterModel={openRouterModel}
            disabled={disabled}
            showDuplicateNote={showDuplicateNote}
            temperatureVariant={temperatureVariant}
            localFallbackAvailable={localFallbackAvailable}
          />
          {onMaxCallSecondsChange && (
            <RoleMaxCallTimeControl
              maxCallSeconds={maxCallSeconds}
              onMaxCallSecondsChange={onMaxCallSecondsChange}
              disabled={disabled}
            />
          )}
        </div>
      )}
    </div>
  );
}

// Renders a role's model selector, then the card's remaining rows (children),
// then that selector's Advanced section, so Advanced is always the card's last
// row, below Supercharge. The selector must accept a `section` prop.
export function AdvancedLast({ selector, children }) {
  return (
    <>
      {React.cloneElement(selector, { section: 'main' })}
      {children}
      {React.cloneElement(selector, { section: 'advanced' })}
    </>
  );
}
