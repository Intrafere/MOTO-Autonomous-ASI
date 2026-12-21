import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import HelpTooltip from '../HelpTooltip';
import UsageLevelBadge from '../UsageLevelBadge';
import ProofCheckAdvancedOptions from './ProofCheckAdvancedOptions';
import { api, autonomousAPI } from '../../services/api';
import { buildProofRuntimeConfigForSource } from '../../hooks/useProofCheckRuntime';
import { normalizeFeaturesPayload } from '../../utils/featureCapabilities';
import { MAX_CONCURRENT_PROOF_ATTEMPTS } from '../../utils/proofRuntimeSettings';
import {
  DEFAULT_EMPTY_ROUND_LIMIT,
  editorConfigToProofRole,
  parseEmptyRoundLimitInput,
  parseRunConcurrencyInput,
  proofRoleToEditorConfig,
  proofRunModelProblem,
} from '../../utils/proofRunOverrides';
import './ProofCheckModeModal.css';

const MODE_OPTIONS = [
  {
    value: 'one_round',
    title: 'Run One Round',
    description: 'Identify and attempt prompt-relevant candidates once, verify with Lean, store verified proofs, then finish without automatic pruning.',
    help: 'Runs one candidate-identification and Lean-verification round, stores verified proofs, then finishes. Automatic pruning does not run.',
  },
  {
    value: 'loop_with_pruning',
    title: 'Run Rounds on Loop With Pruning',
    description: 'Run proof-search rounds continuously until you press Stop, a hard repair condition ends the run, or 10 consecutive rounds find no candidates (change this under Advanced). Each empty round is reported in Live Activity.',
    help: 'Runs proof rounds continuously in the current backend process. The no-discovery streak resets whenever a round finds at least one candidate, so the total number of rounds remains unlimited while discovery makes progress. The run completes normally after 10 consecutive empty rounds; Advanced changes that number, and 0 keeps the loop going until you press Stop. Closing MOTO or a hard provider, model, source, or runtime repair condition also ends it; Save & Restart continues it with the same round count. After every three accepted novel proofs, or material proof-memory context pressure, Rigor & Proofs may propose at most one redundant occurrence and Validator must approve. Nothing is deleted; no-prune is normal.',
  },
];

const SOURCE_TITLE_PREVIEW_LIMIT = 180;

function getSourceTitlePreview(sourceTitle) {
  const normalized = String(sourceTitle || '').replace(/\s+/g, ' ').trim();
  if (normalized.length <= SOURCE_TITLE_PREVIEW_LIMIT) return normalized;
  return `${normalized.slice(0, SOURCE_TITLE_PREVIEW_LIMIT - 1).trimEnd()}…`;
}

// Confirms a user-started proof check: run mode plus optional per-run Advanced options.
// onConfirm(mode, { proofModelOverride, selectionModelOverride, validatorModelOverride, noDiscoveryRoundLimit,
// maxParallelCandidates }) receives null for
// options left at their defaults.
export default function ProofCheckModeModal({
  sourceTitle = '',
  sourceType = '',
  sourceId = '',
  initialMode = 'one_round',
  busy = false,
  error = '',
  onClose,
  onConfirm,
}) {
  const titleId = useId();
  const descriptionId = useId();
  const statusId = useId();
  const advancedId = useId();
  const dialogRef = useRef(null);
  const closeButtonRef = useRef(null);
  const busyRef = useRef(busy);
  const onCloseRef = useRef(onClose);
  busyRef.current = busy;
  onCloseRef.current = onClose;
  const [mode, setMode] = useState(
    MODE_OPTIONS.some((option) => option.value === initialMode) ? initialMode : 'one_round',
  );
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [advancedLoaded, setAdvancedLoaded] = useState(false);
  const [capabilities, setCapabilities] = useState(null);
  const [useDifferentModel, setUseDifferentModel] = useState(false);
  const [useDifferentValidator, setUseDifferentValidator] = useState(false);
  const [useDifferentSelection, setUseDifferentSelection] = useState(false);
  // Off: the run continues this source's unfinished master proofs from their saved steps.
  const [restartMasterProofs, setRestartMasterProofs] = useState(false);
  const defaultRuntimeConfig = useMemo(
    () => (sourceType ? buildProofRuntimeConfigForSource(sourceType, sourceId) : null) || null,
    [sourceType, sourceId],
  );
  const [modelConfig, setModelConfig] = useState(
    () => proofRoleToEditorConfig(defaultRuntimeConfig?.brainstorm || null),
  );
  const [validatorConfig, setValidatorConfig] = useState(
    () => proofRoleToEditorConfig(defaultRuntimeConfig?.validator || null),
  );
  // Starts from the saved proof selection model, else the proof model.
  const [selectionConfig, setSelectionConfig] = useState(
    () => proofRoleToEditorConfig(
      defaultRuntimeConfig?.selection?.model_id
        ? defaultRuntimeConfig.selection
        : defaultRuntimeConfig?.brainstorm || null,
    ),
  );
  const [selectionLimitsLoading, setSelectionLimitsLoading] = useState(false);
  const [limitsLoading, setLimitsLoading] = useState(false);
  const [validatorLimitsLoading, setValidatorLimitsLoading] = useState(false);
  const [emptyRoundText, setEmptyRoundText] = useState(String(DEFAULT_EMPTY_ROUND_LIMIT));
  // Blank keeps the saved Concurrent Proof Attempts setting for this run.
  const [concurrencyText, setConcurrencyText] = useState('');
  const [savedConcurrency, setSavedConcurrency] = useState(null);
  const [localError, setLocalError] = useState('');

  // Desktop vs hosted providers for the model cards; desktop until /api/features answers.
  const anyModelCard = useDifferentModel || useDifferentValidator || useDifferentSelection;
  useEffect(() => {
    if (!anyModelCard || capabilities) return undefined;
    let isCurrent = true;
    api.getFeatures()
      .then((payload) => {
        if (isCurrent) setCapabilities(normalizeFeaturesPayload(payload));
      })
      .catch((err) => console.error('Failed to load feature flags for the proof check model:', err));
    return () => {
      isCurrent = false;
    };
  }, [anyModelCard, capabilities]);

  // The saved Concurrent Proof Attempts setting, shown as the box's default.
  useEffect(() => {
    if (!advancedLoaded || savedConcurrency !== null) return undefined;
    let isCurrent = true;
    autonomousAPI.getProofStatus()
      .then((status) => {
        const saved = status?.proof_max_parallel_candidates;
        if (isCurrent && Number.isInteger(saved)) setSavedConcurrency(saved);
      })
      .catch((err) => console.error('Failed to load the saved concurrent proof attempts setting:', err));
    return () => {
      isCurrent = false;
    };
  }, [advancedLoaded, savedConcurrency]);

  // Mount-only: callers pass inline callbacks, and re-running on each parent render
  // would pull focus away from the Advanced fields while the user types.
  useEffect(() => {
    const previouslyFocused = document.activeElement;
    closeButtonRef.current?.focus();
    const handleKeyDown = (event) => {
      if (event.key === 'Escape' && !busyRef.current) {
        event.preventDefault();
        onCloseRef.current?.();
        return;
      }
      if (event.key !== 'Tab' || !dialogRef.current) return;
      const focusable = dialogRef.current.querySelectorAll(
        'button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [href], [tabindex]:not([tabindex="-1"])',
      );
      if (!focusable.length) {
        event.preventDefault();
        dialogRef.current.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      previouslyFocused?.focus?.();
    };
  }, []);

  if (typeof document === 'undefined') return null;

  const sourceTitlePreview = getSourceTitlePreview(sourceTitle);

  const lmStudioEnabled = capabilities?.lmStudioEnabled !== false;

  // Per-run options, or an error message when one keeps the run from starting.
  const buildRunOptions = () => {
    const options = {
      proofModelOverride: null,
      validatorModelOverride: null,
      selectionModelOverride: null,
      restartMasterProofs,
      noDiscoveryRoundLimit: null,
      maxParallelCandidates: null,
    };
    if (useDifferentModel) {
      if (limitsLoading) {
        return { error: 'Still loading the context window and max output for the chosen model…' };
      }
      const problem = proofRunModelProblem(modelConfig, { lmStudioEnabled });
      if (problem) return { error: problem };
      options.proofModelOverride = editorConfigToProofRole(modelConfig, { lmStudioEnabled });
    }
    if (useDifferentSelection) {
      if (selectionLimitsLoading) {
        return { error: 'Still loading the context window and max output for the chosen proof selection model…' };
      }
      const problem = proofRunModelProblem(selectionConfig, { lmStudioEnabled, kind: 'selection' });
      if (problem) return { error: problem };
      options.selectionModelOverride = editorConfigToProofRole(selectionConfig, { lmStudioEnabled });
    }
    if (useDifferentValidator) {
      if (validatorLimitsLoading) {
        return { error: 'Still loading the context window and max output for the chosen Validator model…' };
      }
      const problem = proofRunModelProblem(validatorConfig, { lmStudioEnabled, kind: 'validator' });
      if (problem) return { error: problem };
      options.validatorModelOverride = editorConfigToProofRole(validatorConfig, { lmStudioEnabled });
    }
    if (mode === 'loop_with_pruning') {
      const limit = parseEmptyRoundLimitInput(emptyRoundText);
      if (limit === null) {
        return { error: 'Enter a whole number of 0 or more for the empty-round limit (0 = unlimited).' };
      }
      if (limit !== DEFAULT_EMPTY_ROUND_LIMIT) options.noDiscoveryRoundLimit = limit;
    }
    const concurrency = parseRunConcurrencyInput(concurrencyText);
    if (Number.isNaN(concurrency)) {
      return {
        error: `Enter a whole number from 0 to ${MAX_CONCURRENT_PROOF_ATTEMPTS} for concurrent proof attempts `
          + '(0 = no limit), or leave it blank to use your saved setting.',
      };
    }
    options.maxParallelCandidates = concurrency;
    return { options };
  };

  const confirm = async (event) => {
    event.preventDefault();
    if (busy) return;
    const { options, error: optionsError } = buildRunOptions();
    if (optionsError) {
      setAdvancedOpen(true);
      setAdvancedLoaded(true);
      setLocalError(optionsError);
      return;
    }
    setLocalError('');
    await onConfirm?.(mode, options);
  };

  const clearLocalError = () => setLocalError('');
  // Shown beside the collapsed Advanced button, so choices made there stay visible.
  const advancedSummary = [
    useDifferentModel ? `Proof model: ${modelConfig.modelId || 'not chosen'}` : '',
    restartMasterProofs ? 'Restart proof loop' : '',
    useDifferentSelection ? `Selects proofs: ${selectionConfig.modelId || 'not chosen'}` : '',
    useDifferentValidator ? `Validator: ${validatorConfig.modelId || 'not chosen'}` : '',
    mode === 'loop_with_pruning' && emptyRoundText.trim() !== String(DEFAULT_EMPTY_ROUND_LIMIT)
      ? `Empty-round limit: ${emptyRoundText.trim() === '0' ? 'unlimited' : emptyRoundText.trim() || 'not set'}`
      : '',
    concurrencyText.trim()
      ? `Concurrent proof attempts: ${concurrencyText.trim() === '0' ? 'no limit' : concurrencyText.trim()}`
      : '',
  ].filter(Boolean).join(' · ');

  // Enter in a text or number field must not start the run (the form's only submit is the button).
  const blockImplicitSubmit = (event) => {
    const target = event.target;
    if (
      event.key === 'Enter'
      && target instanceof HTMLInputElement
      && !['checkbox', 'radio', 'submit', 'button'].includes(target.type)
    ) {
      event.preventDefault();
    }
  };
  const shownError = localError || error;

  return createPortal(
    <div
      className="proof-check-mode-modal__backdrop"
      role="presentation"
      onMouseDown={() => {
        if (!busy) onClose?.();
      }}
    >
      <form
        ref={dialogRef}
        className="proof-check-mode-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={`${descriptionId} ${statusId}`}
        tabIndex={-1}
        // The model card's number steps (e.g. Context Window in 1024s) would block
        // auto-filled limits; buildRunOptions checks every value instead.
        noValidate
        onSubmit={confirm}
        onKeyDown={blockImplicitSubmit}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <header className="proof-check-mode-modal__header">
          <div>
            <span className="proof-check-mode-modal__eyebrow">Mathematical proofs</span>
            <h2 id={titleId}>Choose proof check mode</h2>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            aria-label="Close proof check mode"
            disabled={busy}
            onClick={onClose}
          >
            ×
          </button>
        </header>

        <div id={descriptionId} className="proof-check-mode-modal__description">
          <span>Run a Lean proof search for this source:</span>
          <strong
            className="proof-check-mode-modal__source-title"
            title={sourceTitle || undefined}
          >
            {sourceTitlePreview || 'Current proof source'}
          </strong>
        </div>

        <fieldset disabled={busy}>
          <legend>
            Proof run behavior
          </legend>
          {MODE_OPTIONS.map((option) => (
            <label
              key={option.value}
              className={`proof-check-mode-modal__option ${mode === option.value ? 'is-selected' : ''}`}
            >
              <input
                type="radio"
                name="proof-check-mode"
                value={option.value}
                checked={mode === option.value}
                onChange={() => setMode(option.value)}
              />
              <span>
                <span className="proof-check-mode-modal__option-title">
                  <strong>{option.title}</strong>
                  <HelpTooltip
                    label={`About ${option.title}`}
                    anchorClassName="help-tooltip-anchor--inline"
                    useFixedPosition
                  >
                    {option.help}
                  </HelpTooltip>
                  <UsageLevelBadge featureId={`proofs.check_mode.${option.value}`} />
                </span>
                <small>{option.description}</small>
              </span>
            </label>
          ))}
        </fieldset>

        <section className="proof-check-mode-modal__advanced">
          <button
            type="button"
            className="proof-check-mode-modal__advanced-toggle"
            aria-expanded={advancedOpen}
            aria-controls={advancedId}
            onClick={() => {
              setAdvancedOpen((open) => !open);
              setAdvancedLoaded(true);
            }}
          >
            <span aria-hidden="true">{advancedOpen ? '▾' : '▸'}</span>
            Advanced
          </button>
          <HelpTooltip
            label="About the advanced proof check options"
            anchorClassName="help-tooltip-anchor--inline"
            useFixedPosition
          >
            Optional settings for this run only: restart the proof loop instead of continuing unfinished master proofs, run it with a different proof model, proof selection model, or Validator model, and choose how many
            empty rounds in a row end a continuous loop (0 = unlimited). Nothing here changes your saved settings.
          </HelpTooltip>
          {!advancedOpen && advancedSummary && (
            <small className="proof-check-mode-modal__advanced-summary">{advancedSummary}</small>
          )}
          {/* Kept mounted once opened, so collapsing never drops a limit lookup in progress. */}
          <div id={advancedId} hidden={!advancedOpen}>
            {advancedLoaded && (
              <ProofCheckAdvancedOptions
                mode={mode}
                capabilities={capabilities}
                restartMasterProofs={restartMasterProofs}
                onRestartMasterProofsChange={(checked) => {
                  setRestartMasterProofs(checked);
                  clearLocalError();
                }}
                useDifferentModel={useDifferentModel}
                onUseDifferentModelChange={(checked) => {
                  setUseDifferentModel(checked);
                  clearLocalError();
                }}
                modelConfig={modelConfig}
                onModelConfigChange={(next) => {
                  setModelConfig(next);
                  clearLocalError();
                }}
                onLimitsLoadingChange={setLimitsLoading}
                useDifferentSelection={useDifferentSelection}
                onUseDifferentSelectionChange={(checked) => {
                  setUseDifferentSelection(checked);
                  clearLocalError();
                }}
                selectionConfig={selectionConfig}
                onSelectionConfigChange={(next) => {
                  setSelectionConfig(next);
                  clearLocalError();
                }}
                onSelectionLimitsLoadingChange={setSelectionLimitsLoading}
                useDifferentValidator={useDifferentValidator}
                onUseDifferentValidatorChange={(checked) => {
                  setUseDifferentValidator(checked);
                  clearLocalError();
                }}
                validatorConfig={validatorConfig}
                onValidatorConfigChange={(next) => {
                  setValidatorConfig(next);
                  clearLocalError();
                }}
                onValidatorLimitsLoadingChange={setValidatorLimitsLoading}
                emptyRoundText={emptyRoundText}
                onEmptyRoundTextChange={(text) => {
                  setEmptyRoundText(text);
                  // A stop limit only means something for a loop run.
                  setMode('loop_with_pruning');
                  clearLocalError();
                }}
                concurrencyText={concurrencyText}
                savedConcurrency={savedConcurrency}
                onConcurrencyTextChange={(text) => {
                  setConcurrencyText(text);
                  clearLocalError();
                }}
                disabled={busy}
              />
            )}
          </div>
        </section>

        <div
          id={statusId}
          className={`proof-check-mode-modal__status ${shownError ? 'is-error' : ''}`}
          role={shownError ? 'alert' : 'status'}
          aria-live="polite"
          aria-atomic="true"
        >
          {shownError || (busy ? 'Starting proof run…' : '')}
        </div>

        <footer className="proof-check-mode-modal__actions">
          <button type="button" disabled={busy} onClick={onClose}>Cancel</button>
          <button type="submit" className="proof-check-mode-modal__confirm" disabled={busy}>
            {busy ? 'Starting…' : 'Start proof check'}
          </button>
        </footer>
      </form>
    </div>,
    document.body,
  );
}
