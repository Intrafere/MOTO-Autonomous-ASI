import React, { useCallback, useId } from 'react';
import HelpTooltip from '../HelpTooltip';
import { ProofRunModelEditor } from './ProofCheckAdvancedOptions';
import {
  editorConfigToProofRole,
  normalizeProofSelection,
  PROOF_SELECTION_TITLE,
  proofSelectionToEditorConfig,
} from '../../utils/proofRunOverrides';

// Saved "model that selects proofs" for Autonomous proof checks. Stored in the
// Autonomous localConfig as `proof_selection: { enabled, role }`, where `role` is a
// snake_case proof role. Off (the default): Rigor & Proofs both selects and solves.

export const PROOF_SELECTION_HELP = 'Lets one model choose the proofs and another solve them. The model chosen here '
  + 'proposes which theorems and master proofs to attempt, both in the proof checks Autonomous runs on its own '
  + '(from the next Start) and in "Try to prove" checks on Autonomous items. Your Rigor & Proofs Submitter still '
  + 'writes every Lean proof, and the Validator still reviews each proposed list. Off: Rigor & Proofs does both, '
  + 'as before.';

export default function ProofSelectionSettings({
  value,
  onChange,
  capabilities,
  fallbackRole,
  isRunning = false,
}) {
  const fieldId = useId();
  const selection = normalizeProofSelection(value);
  const lmStudioEnabled = capabilities?.lmStudioEnabled !== false;
  const editorConfig = proofSelectionToEditorConfig(selection.role || fallbackRole || null, { lmStudioEnabled });
  const ignoreLimitsLoading = useCallback(() => {}, []);

  const setEnabled = (enabled) => {
    onChange({
      enabled,
      // First use starts from the Rigor & Proofs model.
      role: selection.role || (enabled && fallbackRole ? { ...fallbackRole } : selection.role),
    });
  };

  return (
    <div className="role-config proof-selection-settings">
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
        <label
          htmlFor={`${fieldId}-enabled`}
          style={{ display: 'inline-flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}
        >
          <input
            id={`${fieldId}-enabled`}
            type="checkbox"
            checked={selection.enabled}
            disabled={isRunning}
            onChange={(event) => setEnabled(event.target.checked)}
            style={{ width: 'auto', margin: 0 }}
          />
          <span>Use a different model to select proofs</span>
        </label>
        <HelpTooltip
          label="About the proof selection model"
          anchorClassName="help-tooltip-anchor--inline"
          useFixedPosition
        >
          {PROOF_SELECTION_HELP}
        </HelpTooltip>
      </div>
      {selection.enabled && (
        <ProofRunModelEditor
          title={PROOF_SELECTION_TITLE}
          logContext="autonomous proof selection model"
          capabilities={capabilities}
          config={editorConfig}
          onChange={(next) => onChange({
            enabled: true,
            role: editorConfigToProofRole(next, { lmStudioEnabled }),
          })}
          onLimitsLoadingChange={ignoreLimitsLoading}
          disabled={isRunning}
        />
      )}
    </div>
  );
}
