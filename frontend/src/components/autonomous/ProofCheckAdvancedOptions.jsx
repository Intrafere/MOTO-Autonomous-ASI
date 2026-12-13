import React, { useEffect, useId, useRef, useState } from 'react';
import HelpTooltip from '../HelpTooltip';
import CloudProviderModelErrors from '../CloudProviderModelErrors';
import { RoleModelEditor } from '../RoleModelEditor';
import useRoleModelChoices, { sameModelRoute, shouldAutoFillRole } from '../../hooks/useRoleModelChoices';
import {
  DEFAULT_EMPTY_ROUND_LIMIT,
  PROOF_RUN_MODEL_TITLE,
  PROOF_RUN_VALIDATOR_TITLE,
} from '../../utils/proofRunOverrides';
import '../settings-common.css';

const LOG_CONTEXT = 'proof check model';
const VALIDATOR_LOG_CONTEXT = 'proof check validator model';

export const DIFFERENT_MODEL_HELP = 'Runs this proof check with the model you choose here instead of your '
  + 'Rigor & Proofs model. It writes the proof candidates and the Lean proofs, and proposes any pruning, for '
  + 'every round of this run only; your saved settings do not change. The Assistant and any backup proof models keep '
  + 'their usual settings, and so does the Validator unless you change it below. The card starts from your current proof model.';

export const DIFFERENT_VALIDATOR_HELP = 'Runs this proof check with the Validator model you choose here instead of '
  + 'your usual Validator. It reviews each candidate list before Lean runs, checks verified proofs for integrity '
  + 'and novelty, reviews master proof scaffold changes, and approves or rejects any pruning, for every round of '
  + 'this run only; your saved settings do not change. The card starts from your current Validator model.';

export const EMPTY_ROUND_LIMIT_HELP = 'A continuous run ends on its own after this many rounds in a row find no '
  + `new proof candidates (default ${DEFAULT_EMPTY_ROUND_LIMIT}). Any round that finds a candidate starts the `
  + 'count again. Enter 0 for no limit: the loop then keeps searching until you press Stop. '
  + 'It only applies to Run Rounds on Loop With Pruning, so changing it selects that mode.';

// Model card for this run's proof model: same RoleModelEditor and model lists as the
// settings panels; choosing an OpenRouter or cloud model fills its limits from metadata.
function ProofRunModelEditor({
  title,
  logContext,
  capabilities,
  config,
  onChange,
  onLimitsLoadingChange,
  disabled,
}) {
  const choices = useRoleModelChoices({ capabilities, logContext });
  const { computeAutoSettings } = choices;
  const tokenRef = useRef(0);
  const configRef = useRef(config);
  configRef.current = config;

  useEffect(() => () => {
    tokenRef.current += 1;
    onLimitsLoadingChange(false);
  }, [onLimitsLoadingChange]);

  const autoFill = async (nextConfig) => {
    const token = tokenRef.current + 1;
    tokenRef.current = token;
    onLimitsLoadingChange(true);
    let auto = null;
    try {
      auto = await computeAutoSettings(nextConfig);
    } catch (error) {
      console.error(`Failed to compute model limits for ${logContext}:`, error);
    }
    if (tokenRef.current !== token) return;
    onLimitsLoadingChange(false);
    if (!auto || (!auto.contextWindowKnown && !auto.outputCapKnown)) return;
    const current = configRef.current;
    if (!sameModelRoute(current, nextConfig)) return;
    onChange({
      ...current,
      ...(auto.contextWindowKnown ? { contextWindow: auto.contextWindow } : {}),
      ...(auto.outputCapKnown ? { maxOutputTokens: auto.maxOutputTokens } : {}),
    });
  };

  const handleChange = (nextConfig) => {
    const previous = configRef.current;
    configRef.current = nextConfig;
    onChange(nextConfig);
    if (shouldAutoFillRole(previous, nextConfig)) {
      autoFill(nextConfig);
    } else if (!sameModelRoute(previous, nextConfig)) {
      tokenRef.current += 1;
      onLimitsLoadingChange(false);
    }
  };

  return (
    <>
      <CloudProviderModelErrors modelErrors={choices.cloudProviders.modelErrors} />
      <RoleModelEditor
        title={title}
        config={config}
        onChange={handleChange}
        lmStudioModels={choices.lmStudioModels}
        openRouterModels={choices.openRouterModels}
        cloudProviders={choices.cloudProviders}
        modelProviders={choices.modelProviders}
        hasOpenRouterKey={choices.hasOpenRouterKey}
        lmStudioEnabled={choices.lmStudioEnabled}
        isRunning={disabled}
      />
    </>
  );
}

export default function ProofCheckAdvancedOptions({
  mode,
  capabilities,
  useDifferentModel,
  onUseDifferentModelChange,
  modelConfig,
  onModelConfigChange,
  onLimitsLoadingChange,
  useDifferentValidator,
  onUseDifferentValidatorChange,
  validatorConfig,
  onValidatorConfigChange,
  onValidatorLimitsLoadingChange,
  emptyRoundText,
  onEmptyRoundTextChange,
  disabled = false,
}) {
  const fieldId = useId();
  const [editorLoaded, setEditorLoaded] = useState(useDifferentModel);
  useEffect(() => {
    if (useDifferentModel) setEditorLoaded(true);
  }, [useDifferentModel]);
  const [validatorEditorLoaded, setValidatorEditorLoaded] = useState(useDifferentValidator);
  useEffect(() => {
    if (useDifferentValidator) setValidatorEditorLoaded(true);
  }, [useDifferentValidator]);
  const loopMode = mode === 'loop_with_pruning';
  const emptyRoundHintId = `${fieldId}-empty-rounds-hint`;

  return (
    <div className="proof-check-mode-modal__advanced-body">
      <div className="proof-check-mode-modal__advanced-row">
        <label className="proof-check-mode-modal__advanced-check" htmlFor={`${fieldId}-different-model`}>
          <input
            id={`${fieldId}-different-model`}
            type="checkbox"
            checked={useDifferentModel}
            disabled={disabled}
            onChange={(event) => onUseDifferentModelChange(event.target.checked)}
          />
          <span>Use a different proof model for this run</span>
        </label>
        <HelpTooltip
          label="About using a different proof model"
          anchorClassName="help-tooltip-anchor--inline"
          useFixedPosition
        >
          {DIFFERENT_MODEL_HELP}
        </HelpTooltip>
      </div>
      {/* Loaded on first use, then kept mounted (hidden when unticked) so a limit
          lookup still running for a newly chosen model is never dropped. */}
      {editorLoaded && (
        <div hidden={!useDifferentModel}>
          <ProofRunModelEditor
            title={PROOF_RUN_MODEL_TITLE}
            logContext={LOG_CONTEXT}
            capabilities={capabilities}
            config={modelConfig}
            onChange={onModelConfigChange}
            onLimitsLoadingChange={onLimitsLoadingChange}
            disabled={disabled}
          />
        </div>
      )}

      <div className="proof-check-mode-modal__advanced-row">
        <label className="proof-check-mode-modal__advanced-check" htmlFor={`${fieldId}-different-validator`}>
          <input
            id={`${fieldId}-different-validator`}
            type="checkbox"
            checked={useDifferentValidator}
            disabled={disabled}
            onChange={(event) => onUseDifferentValidatorChange(event.target.checked)}
          />
          <span>Use a different Validator model for this run</span>
        </label>
        <HelpTooltip
          label="About using a different Validator model"
          anchorClassName="help-tooltip-anchor--inline"
          useFixedPosition
        >
          {DIFFERENT_VALIDATOR_HELP}
        </HelpTooltip>
      </div>
      {validatorEditorLoaded && (
        <div hidden={!useDifferentValidator}>
          <ProofRunModelEditor
            title={PROOF_RUN_VALIDATOR_TITLE}
            logContext={VALIDATOR_LOG_CONTEXT}
            capabilities={capabilities}
            config={validatorConfig}
            onChange={onValidatorConfigChange}
            onLimitsLoadingChange={onValidatorLimitsLoadingChange}
            disabled={disabled}
          />
        </div>
      )}

      <div className="proof-check-mode-modal__advanced-row">
        <label htmlFor={`${fieldId}-empty-rounds`}>Stop after this many empty rounds in a row</label>
        <HelpTooltip
          label="About the empty-round limit"
          anchorClassName="help-tooltip-anchor--inline"
          useFixedPosition
        >
          {EMPTY_ROUND_LIMIT_HELP}
        </HelpTooltip>
        <input
          id={`${fieldId}-empty-rounds`}
          className="proof-check-mode-modal__empty-rounds"
          type="number"
          min={0}
          step={1}
          inputMode="numeric"
          value={emptyRoundText}
          disabled={disabled}
          aria-describedby={emptyRoundHintId}
          title={EMPTY_ROUND_LIMIT_HELP}
          onChange={(event) => onEmptyRoundTextChange(event.target.value)}
        />
      </div>
      <small id={emptyRoundHintId} className="proof-check-mode-modal__advanced-hint">
        {loopMode
          ? '0 = unlimited: the loop runs until you press Stop.'
          : 'Applies to Run Rounds on Loop With Pruning; changing it selects that mode.'}
      </small>
    </div>
  );
}
