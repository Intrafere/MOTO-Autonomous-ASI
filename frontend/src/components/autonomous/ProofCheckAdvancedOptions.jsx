import React, { useEffect, useId, useRef, useState } from 'react';
import HelpTooltip from '../HelpTooltip';
import UsageLevelBadge from '../UsageLevelBadge';
import CloudProviderModelErrors from '../CloudProviderModelErrors';
import { RoleModelEditor } from '../RoleModelEditor';
import useRoleModelChoices, { sameModelRoute, shouldAutoFillRole } from '../../hooks/useRoleModelChoices';
import { MAX_CONCURRENT_PROOF_ATTEMPTS } from '../../utils/proofRuntimeSettings';
import {
  DEFAULT_EMPTY_ROUND_LIMIT,
  parseRunConcurrencyInput,
  PROOF_RUN_MODEL_TITLE,
  PROOF_RUN_SELECTION_TITLE,
  PROOF_RUN_VALIDATOR_TITLE,
} from '../../utils/proofRunOverrides';
import '../settings-common.css';

const LOG_CONTEXT = 'proof check model';
const VALIDATOR_LOG_CONTEXT = 'proof check validator model';
const SELECTION_LOG_CONTEXT = 'proof check selection model';

export const DIFFERENT_MODEL_HELP = 'Runs this proof check with the model you choose here instead of your '
  + 'Rigor & Proofs model. It writes the proof candidates and the Lean proofs, and proposes any pruning, for '
  + 'every round of this run only; your saved settings do not change. The Assistant and any backup proof models keep '
  + 'their usual settings, and so does the Validator unless you change it below. The card starts from your current proof model with Supercharge off.';

export const RESTART_PROOF_LOOP_HELP = 'Unticked (the default), if the last check you stopped on this source left '
  + 'master proofs unfinished, this check\'s first round continues exactly those from their saved steps and proposes '
  + 'nothing new; if it loops, later rounds look for new proofs as usual. Master proofs another running check is '
  + 'working on are left to it. Tick it to start fresh instead: those unfinished master proofs are closed and not '
  + 'continued (their saved files are kept), and the check looks for new proofs right away.';

export const DIFFERENT_SELECTION_HELP = 'Lets one model choose the proofs and another solve them, for every round '
  + 'of this run only. The model you choose here proposes which theorems and master proofs to attempt; the proof '
  + 'model (your Rigor & Proofs model, or the one chosen above) writes the Lean proofs. The Validator still reviews '
  + 'each proposed list. Your saved settings do not change. The card starts from your saved proof selection model, '
  + 'or your proof model when none is set, with Supercharge off.';

export const DIFFERENT_VALIDATOR_HELP = 'Runs this proof check with the Validator model you choose here instead of '
  + 'your usual Validator. It reviews each candidate list before Lean runs, checks verified proofs for integrity '
  + 'and novelty, reviews master proof scaffold changes, and approves or rejects any pruning, for every round of '
  + 'this run only; your saved settings do not change. The card starts from your current Validator model with Supercharge off.';

export const EMPTY_ROUND_LIMIT_HELP = 'A continuous run ends on its own after this many rounds in a row find no '
  + `new proof candidates (default ${DEFAULT_EMPTY_ROUND_LIMIT}). Any round that finds a candidate starts the `
  + 'count again. Enter 0 for no limit: the loop then keeps searching until you press Stop. '
  + 'It only applies to Run Rounds on Loop With Pruning, so changing it selects that mode.';

export const RUN_CONCURRENCY_HELP = 'How many proof candidates this run attempts at once, in every round, '
  + 'instead of your saved Concurrent Proof Attempts setting. Leave it blank to use the saved setting; '
  + 'enter 0 for no limit (every approved candidate starts together). Master proof steps use the same limit. '
  + 'More at once finishes rounds sooner but uses more model calls and memory at the same time. '
  + 'Your saved setting does not change.';

// Model card for this run's proof model: same RoleModelEditor and model lists as the
// settings panels; choosing an OpenRouter or cloud model fills its limits from metadata.
export function ProofRunModelEditor({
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
  restartMasterProofs = false,
  onRestartMasterProofsChange,
  useDifferentModel,
  onUseDifferentModelChange,
  modelConfig,
  onModelConfigChange,
  onLimitsLoadingChange,
  useDifferentSelection = false,
  onUseDifferentSelectionChange,
  selectionConfig,
  onSelectionConfigChange,
  onSelectionLimitsLoadingChange,
  useDifferentValidator,
  onUseDifferentValidatorChange,
  validatorConfig,
  onValidatorConfigChange,
  onValidatorLimitsLoadingChange,
  emptyRoundText,
  onEmptyRoundTextChange,
  concurrencyText = '',
  savedConcurrency = null,
  onConcurrencyTextChange,
  disabled = false,
}) {
  const fieldId = useId();
  const [editorLoaded, setEditorLoaded] = useState(useDifferentModel);
  useEffect(() => {
    if (useDifferentModel) setEditorLoaded(true);
  }, [useDifferentModel]);
  const [selectionEditorLoaded, setSelectionEditorLoaded] = useState(useDifferentSelection);
  useEffect(() => {
    if (useDifferentSelection) setSelectionEditorLoaded(true);
  }, [useDifferentSelection]);
  const [validatorEditorLoaded, setValidatorEditorLoaded] = useState(useDifferentValidator);
  useEffect(() => {
    if (useDifferentValidator) setValidatorEditorLoaded(true);
  }, [useDifferentValidator]);
  const loopMode = mode === 'loop_with_pruning';
  const emptyRoundHintId = `${fieldId}-empty-rounds-hint`;
  const concurrencyHintId = `${fieldId}-concurrency-hint`;
  const concurrencyUsageId = `${fieldId}-concurrency-usage`;
  const runConcurrency = parseRunConcurrencyInput(concurrencyText);
  const effectiveConcurrency = runConcurrency === null ? savedConcurrency : runConcurrency;
  const savedLabel = savedConcurrency === null
    ? 'your saved setting'
    : `your saved setting (${savedConcurrency === 0 ? 'no limit' : savedConcurrency})`;

  return (
    <div className="proof-check-mode-modal__advanced-body">
      <div className="proof-check-mode-modal__advanced-row">
        <label className="proof-check-mode-modal__advanced-check" htmlFor={`${fieldId}-restart`}>
          <input
            id={`${fieldId}-restart`}
            type="checkbox"
            checked={restartMasterProofs}
            disabled={disabled}
            onChange={(event) => onRestartMasterProofsChange?.(event.target.checked)}
          />
          <span>Restart proof loop</span>
        </label>
        <HelpTooltip
          label="About restarting the proof loop"
          anchorClassName="help-tooltip-anchor--inline"
          useFixedPosition
        >
          {RESTART_PROOF_LOOP_HELP}
        </HelpTooltip>
      </div>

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
        <label className="proof-check-mode-modal__advanced-check" htmlFor={`${fieldId}-different-selection`}>
          <input
            id={`${fieldId}-different-selection`}
            type="checkbox"
            checked={useDifferentSelection}
            disabled={disabled}
            onChange={(event) => onUseDifferentSelectionChange?.(event.target.checked)}
          />
          <span>Use a different model to select proofs for this run</span>
        </label>
        <HelpTooltip
          label="About using a different model to select proofs"
          anchorClassName="help-tooltip-anchor--inline"
          useFixedPosition
        >
          {DIFFERENT_SELECTION_HELP}
        </HelpTooltip>
      </div>
      {selectionEditorLoaded && (
        <div hidden={!useDifferentSelection}>
          <ProofRunModelEditor
            title={PROOF_RUN_SELECTION_TITLE}
            logContext={SELECTION_LOG_CONTEXT}
            capabilities={capabilities}
            config={selectionConfig}
            onChange={onSelectionConfigChange}
            onLimitsLoadingChange={onSelectionLimitsLoadingChange}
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

      <div className="proof-check-mode-modal__advanced-row">
        <label htmlFor={`${fieldId}-concurrency`}>Concurrent proof attempts for this run</label>
        <HelpTooltip
          label="About concurrent proof attempts for this run"
          anchorClassName="help-tooltip-anchor--inline"
          useFixedPosition
        >
          {RUN_CONCURRENCY_HELP}
        </HelpTooltip>
        {Number.isInteger(effectiveConcurrency) && (
          <UsageLevelBadge
            id={concurrencyUsageId}
            featureId="proofs.concurrent_attempts"
            context={{ count: effectiveConcurrency }}
          />
        )}
        <input
          id={`${fieldId}-concurrency`}
          className="proof-check-mode-modal__empty-rounds"
          type="number"
          min={0}
          max={MAX_CONCURRENT_PROOF_ATTEMPTS}
          step={1}
          inputMode="numeric"
          value={concurrencyText}
          placeholder={savedConcurrency === null ? 'Saved' : String(savedConcurrency)}
          disabled={disabled}
          aria-describedby={`${concurrencyHintId}${Number.isInteger(effectiveConcurrency) ? ` ${concurrencyUsageId}` : ''}`}
          title={RUN_CONCURRENCY_HELP}
          onChange={(event) => onConcurrencyTextChange?.(event.target.value)}
        />
      </div>
      <small id={concurrencyHintId} className="proof-check-mode-modal__advanced-hint">
        {`Blank uses ${savedLabel}. 0 = no limit.`}
      </small>
    </div>
  );
}
