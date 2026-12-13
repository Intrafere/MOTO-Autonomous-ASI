import React, { useEffect, useId, useState } from 'react';
import HelpTooltip from './HelpTooltip';
import UsageLevelBadge from './UsageLevelBadge';
import {
  normalizeSuperchargeAcceptanceDepth,
  parseSuperchargeAcceptanceDepthInput,
} from '../utils/superchargeDepth';

export const SUPERCHARGE_TOOLTIP = 'Supercharge makes this role answer several times in a row. Each answer is checked by the workflow\'s Validator, which accepts or rejects it with feedback. The role then tries to improve on its accepted answer, or asks to keep it, until Acceptance Depth answers are accepted (default 3). This explores further than one answer but uses many more API calls: at least Acceptance Depth role calls plus as many Validator calls, and more when answers are rejected. It is slower and costs more.';

// Supercharge checkbox for one role, plus its Acceptance Depth field while checked.
export function SuperchargeControl({
  enabled = false,
  depth,
  onEnabledChange,
  onDepthChange,
  disabled = false,
  idPrefix,
}) {
  const generatedId = useId();
  const baseId = idPrefix || `supercharge-${generatedId.replace(/:/g, '')}`;
  const depthId = `${baseId}-acceptance-depth`;
  const committedDepth = normalizeSuperchargeAcceptanceDepth(depth);
  const [draft, setDraft] = useState(String(committedDepth));

  useEffect(() => {
    setDraft(String(committedDepth));
  }, [committedDepth]);

  const handleDepthChange = (event) => {
    const text = event.target.value;
    setDraft(text);
    const parsed = parseSuperchargeAcceptanceDepthInput(text);
    if (parsed !== null && parsed !== committedDepth) {
      onDepthChange?.(parsed);
    }
  };

  const handleDepthBlur = () => {
    if (parseSuperchargeAcceptanceDepthInput(draft) === null) {
      setDraft(String(committedDepth));
    }
  };

  return (
    <div className="settings-row settings-row--inline-checkbox">
      <label className="settings-checkbox-label settings-checkbox-label--supercharge">
        <input
          type="checkbox"
          checked={Boolean(enabled)}
          disabled={disabled}
          onChange={(event) => onEnabledChange?.(event.target.checked)}
        />
        <HelpTooltip
          label="Learn about Supercharge"
          buttonContent="Supercharge"
          buttonClassName="help-tooltip-btn--text"
          popupClassName="help-tooltip-popup--fixed"
          useFixedPosition
        >
          {SUPERCHARGE_TOOLTIP}
        </HelpTooltip>
      </label>
      <UsageLevelBadge featureId="roles.supercharge" />
      {enabled && (
        <span className="supercharge-acceptance-depth">
          <label htmlFor={depthId}>Acceptance Depth</label>
          <input
            id={depthId}
            type="number"
            min={1}
            step={1}
            inputMode="numeric"
            value={draft}
            disabled={disabled}
            onChange={handleDepthChange}
            onBlur={handleDepthBlur}
          />
        </span>
      )}
    </div>
  );
}

export default SuperchargeControl;
