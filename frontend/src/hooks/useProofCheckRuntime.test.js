import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, test, vi } from 'vitest';
import {
  buildCurrentProofRuntimeConfig,
  buildManualAggregatorProofRuntimeConfig,
  buildManualCompilerProofRuntimeConfig,
  isProofRunBusy,
  mergeProofRun,
  proofCompetitionConfigProblem,
  proofRunStatusLabel,
  selectSourceProofRun,
  useProofCheckRuntime,
} from './useProofCheckRuntime';
import { API_ERROR_KINDS, autonomousAPI, MotoApiError } from '../services/api';
import { websocket } from '../services/websocket';

afterEach(() => {
  localStorage.clear();
  vi.restoreAllMocks();
});

describe('proof check runtime Assistant snapshots', () => {
  test('manual Aggregator Try to Prove snapshot includes Aggregator Assistant settings', () => {
    localStorage.setItem('aggregator_settings', JSON.stringify({
      validatorProvider: 'openrouter',
      validatorModel: 'validator-model',
      validatorContextSize: 8192,
      validatorMaxOutput: 1024,
      assistantProvider: 'openrouter',
      assistantModel: 'assistant-model',
      assistantOpenrouterProvider: 'AssistantHost',
      assistantContextSize: 7777,
      assistantMaxOutput: 777,
      submitterConfigs: [{
        provider: 'openrouter',
        modelId: 'submitter-model',
        contextWindow: 8192,
        maxOutputTokens: 1024,
      }],
    }));

    const snapshot = buildManualAggregatorProofRuntimeConfig();

    expect(snapshot.assistant.model_id).toBe('assistant-model');
    expect(snapshot.assistant.openrouter_provider).toBe('AssistantHost');
    expect(snapshot.assistant.context_window).toBe(7777);
    expect(snapshot.assistant.max_output_tokens).toBe(777);
  });

  test('manual Aggregator Try to Prove snapshot does not borrow Compiler Rigor settings', () => {
    localStorage.setItem('aggregator_settings', JSON.stringify({
      validatorProvider: 'openrouter',
      validatorModel: 'aggregator-validator',
      validatorContextSize: 400000,
      validatorMaxOutput: 85000,
      submitterConfigs: [{
        provider: 'openrouter',
        modelId: 'aggregator-submitter',
        contextWindow: 400000,
        maxOutputTokens: 85000,
      }],
    }));
    localStorage.setItem('compiler_settings', JSON.stringify({
      validatorProvider: 'openrouter',
      validatorModel: 'compiler-validator',
      validatorContextSize: 131072,
      validatorMaxOutput: 25000,
      highParamProvider: 'openrouter',
      highParamModel: 'compiler-rigor',
      highParamContextSize: 131072,
      highParamMaxOutput: 25000,
    }));

    const snapshot = buildManualAggregatorProofRuntimeConfig();

    expect(snapshot.brainstorm.model_id).toBe('aggregator-submitter');
    expect(snapshot.brainstorm.context_window).toBe(400000);
    expect(snapshot.brainstorm.max_output_tokens).toBe(85000);
    expect(snapshot.validator.model_id).toBe('aggregator-validator');
  });

  test('manual Compiler Try to Prove snapshot includes Compiler Assistant settings', () => {
    localStorage.setItem('compiler_settings', JSON.stringify({
      validatorProvider: 'openrouter',
      validatorModel: 'compiler-validator',
      validatorContextSize: 9000,
      validatorMaxOutput: 900,
      highParamProvider: 'openrouter',
      highParamModel: 'rigor-model',
      highParamContextSize: 10000,
      highParamMaxOutput: 1000,
      assistantProvider: 'openrouter',
      assistantModel: 'compiler-assistant',
      assistantOpenrouterProvider: 'CompilerAssistantHost',
      assistantContextSize: 8888,
      assistantMaxOutput: 888,
    }));

    const snapshot = buildManualCompilerProofRuntimeConfig();

    expect(snapshot.assistant.model_id).toBe('compiler-assistant');
    expect(snapshot.assistant.openrouter_provider).toBe('CompilerAssistantHost');
    expect(snapshot.assistant.context_window).toBe(8888);
    expect(snapshot.assistant.max_output_tokens).toBe(888);
  });

  test('autonomous and history Try to Prove snapshot includes Autonomous Assistant settings', () => {
    localStorage.setItem('autonomous_research_settings', JSON.stringify({
      localConfig: {
        validator_provider: 'openrouter',
        validator_model: 'auto-validator',
        validator_context_window: 9000,
        validator_max_tokens: 900,
        high_param_provider: 'openrouter',
        high_param_model: 'auto-rigor',
        high_param_context_window: 10000,
        high_param_max_tokens: 1000,
        assistant_provider: 'openrouter',
        assistant_model: 'auto-assistant',
        assistant_openrouter_provider: 'AutoAssistantHost',
        assistant_context_window: 9999,
        assistant_max_tokens: 999,
      },
    }));

    const snapshot = buildCurrentProofRuntimeConfig();

    expect(snapshot.assistant.model_id).toBe('auto-assistant');
    expect(snapshot.assistant.openrouter_provider).toBe('AutoAssistantHost');
    expect(snapshot.assistant.context_window).toBe(9999);
    expect(snapshot.assistant.max_output_tokens).toBe(999);
  });

  test('autonomous Try to Prove snapshot carries the enabled backup proof models', () => {
    const storeCompetition = (enabled, secondary) => localStorage.setItem('autonomous_research_settings', JSON.stringify({
      localConfig: {
        proof_competition: { enabled, secondaries: [secondary] },
      },
    }));
    const backup = {
      provider: 'claude_api',
      model_id: 'backup-model',
      context_window: 200000,
      max_tokens: 32000,
      supercharge_enabled: true,
      supercharge_acceptance_depth: 4,
      temperature: 0.6,
    };

    storeCompetition(true, backup);
    expect(buildCurrentProofRuntimeConfig().proof_competition).toEqual({
      enabled: true,
      secondaries: [{
        provider: 'claude_api',
        model_id: 'backup-model',
        openrouter_provider: null,
        openrouter_reasoning_effort: 'auto',
        lm_studio_fallback_id: null,
        context_window: 200000,
        max_output_tokens: 32000,
        supercharge_enabled: true,
        supercharge_acceptance_depth: 4,
        // Sent even though Claude takes none: the backend leaves it out on the
        // Claude route and uses it if the role falls back to a local model.
        temperature: 0.6,
        max_call_seconds: null,
      }],
    });
    storeCompetition(true, { ...backup, provider: 'lm_studio' });
    expect(buildCurrentProofRuntimeConfig().proof_competition.secondaries[0].temperature).toBe(0.6);
    expect(proofCompetitionConfigProblem(buildCurrentProofRuntimeConfig())).toBe('');

    storeCompetition(false, backup);
    expect(buildCurrentProofRuntimeConfig().proof_competition).toEqual({ enabled: false, secondaries: [] });

    storeCompetition(true, { ...backup, model_id: '' });
    expect(proofCompetitionConfigProblem(buildCurrentProofRuntimeConfig())).toContain('Secondary proof model 1');
    expect(buildManualAggregatorProofRuntimeConfig().proof_competition).toBeUndefined();
  });

  test('keeps persisted Supercharge without developer mode', () => {
    localStorage.setItem('aggregator_settings', JSON.stringify({
      validatorProvider: 'openrouter',
      validatorModel: 'validator',
      validatorContextSize: 8192,
      validatorMaxOutput: 1024,
      validatorSuperchargeEnabled: true,
      validatorSuperchargeAcceptanceDepth: 6,
      submitterConfigs: [{
        provider: 'openrouter',
        modelId: 'submitter',
        contextWindow: 8192,
        maxOutputTokens: 1024,
        superchargeEnabled: true,
        superchargeAcceptanceDepth: 2,
      }],
    }));

    const snapshot = buildManualAggregatorProofRuntimeConfig();
    expect(snapshot.brainstorm.supercharge_enabled).toBe(true);
    expect(snapshot.brainstorm.supercharge_acceptance_depth).toBe(2);
    expect(snapshot.validator.supercharge_enabled).toBe(true);
    expect(snapshot.validator.supercharge_acceptance_depth).toBe(6);
    // The Assistant follows the Validator's depth when it has none of its own.
    expect(snapshot.assistant.supercharge_acceptance_depth).toBe(6);
  });

  test('an Assistant using the Validator model still sends its own temperature, like Start does', () => {
    localStorage.setItem('aggregator_settings', JSON.stringify({
      validatorProvider: 'openrouter',
      validatorModel: 'validator',
      validatorContextSize: 8192,
      validatorMaxOutput: 1024,
      validatorTemperature: null,
      assistantModel: '',
      assistantTemperature: 0.2,
    }));
    localStorage.setItem('compiler_settings', JSON.stringify({
      validatorProvider: 'openrouter',
      validatorModel: 'validator',
      validatorTemperature: 0.9,
      assistantModel: '',
      assistantTemperature: null,
    }));

    const aggregator = buildManualAggregatorProofRuntimeConfig();
    expect(aggregator.assistant.model_id).toBe('validator');
    expect(aggregator.assistant.temperature).toBe(0.2);
    const compiler = buildManualCompilerProofRuntimeConfig();
    expect(compiler.assistant.model_id).toBe('validator');
    expect(compiler.assistant.temperature).toBeNull();
  });
});

describe('proof run lifecycle presentation', () => {
  test('ignores older lifecycle generations', () => {
    const current = { proof_run_id: 'run-1', lifecycle_generation: 4, status: 'running' };
    const stale = { proof_run_id: 'run-1', lifecycle_generation: 3, status: 'stopped' };
    expect(mergeProofRun(current, stale)).toBe(current);
  });

  test('a finished generation is not reopened by a stale non-terminal snapshot', () => {
    const finished = {
      proof_run_id: 'run-1',
      lifecycle_generation: 1,
      status: 'error',
      terminal_reason: 'repair_required',
    };
    const stale = {
      proof_run_id: 'run-1',
      lifecycle_generation: 1,
      status: 'stopping',
      source_key: 'autonomous:brainstorm:topic-1',
    };
    expect(mergeProofRun(finished, stale)).toEqual({
      ...finished,
      source_key: 'autonomous:brainstorm:topic-1',
    });
    const restarted = { proof_run_id: 'run-1', lifecycle_generation: 2, status: 'running' };
    expect(mergeProofRun(finished, restarted).status).toBe('running');
  });

  test('describes running and pruning states', () => {
    expect(proofRunStatusLabel({ status: 'running', pruning_status: 'idle' }))
      .toBe('Running');
    expect(proofRunStatusLabel({ status: 'running', pruning_status: 'validating' }))
      .toBe('Running · pruning validating');
  });

  test('continuous no-candidate rounds remain running', () => {
    expect(proofRunStatusLabel({
      status: 'running',
      run_mode: 'loop_with_pruning',
    })).toBe('Running');
  });

  test('ended and repair-required runs are not busy', () => {
    expect(isProofRunBusy({ status: 'stopped', resumable: true })).toBe(false);
    expect(isProofRunBusy({ status: 'repair_required' })).toBe(false);
  });

  test('source selection honors the backend preferred run and otherwise uses the latest run', () => {
    const sourceKey = 'autonomous:paper:paper-1';
    const runs = {
      old: {
        proof_run_id: 'old',
        source_key: sourceKey,
        lifecycle_generation: 9,
        status: 'completed',
        updated_at: '2026-08-03T10:00:00Z',
      },
      resumable: {
        proof_run_id: 'resumable',
        source_key: sourceKey,
        lifecycle_generation: 3,
        status: 'stopped',
        resumable: true,
        updated_at: '2026-08-03T09:00:00Z',
      },
    };
    expect(selectSourceProofRun(runs, sourceKey)?.proof_run_id).toBe('old');
    expect(selectSourceProofRun(runs, sourceKey, 'old')?.proof_run_id).toBe('old');
  });
});

describe('proof check runtime recovery', () => {
  const failedWorkspaceStatus = (overrides) => ({
    lean4_enabled: true,
    manual_check_ready: false,
    workspace_ready: false,
    workspace_state: 'failed',
    workspace_error: 'LEAN 4 WORKSPACE ERROR: Lean 4 ran out of memory while loading Mathlib.',
    lean4_version: '4.35',
    ...overrides,
  });

  test('a retryable Lean setup failure keeps proof checks usable and says a check retries setup', async () => {
    vi.spyOn(autonomousAPI, 'getProofStatus').mockResolvedValue(failedWorkspaceStatus({
      manual_check_ready: true,
      workspace_failure_kind: 'lean_out_of_memory',
      workspace_retry_available: true,
    }));
    vi.spyOn(autonomousAPI, 'listProofRuns').mockResolvedValue({ runs: [] });

    const { result } = renderHook(() => useProofCheckRuntime());

    await waitFor(() => expect(result.current.manualCheckEnabled).toBe(true));
    expect(result.current.manualCheckReason).toContain('ran out of memory');
    expect(result.current.manualCheckReason).toContain('retries Lean 4 setup first');
    expect(result.current.getManualCheckReason('brainstorm', 'topic-1')).toContain('retries Lean 4 setup first');
  });

  test('a Lean setup failure that needs a relaunch still blocks proof checks', async () => {
    vi.spyOn(autonomousAPI, 'getProofStatus').mockResolvedValue(failedWorkspaceStatus({
      workspace_error: 'LEAN 4 WORKSPACE ERROR: The MOTO folder path is too long.',
      workspace_failure_kind: 'lean_workspace_path_too_long',
      workspace_retry_available: false,
      manual_check_message: 'LEAN 4 WORKSPACE ERROR: The MOTO folder path is too long.',
    }));
    vi.spyOn(autonomousAPI, 'listProofRuns').mockResolvedValue({ runs: [] });

    const { result } = renderHook(() => useProofCheckRuntime());

    await waitFor(() => expect(result.current.proofStatus).not.toBeNull());
    expect(result.current.manualCheckEnabled).toBe(false);
    expect(result.current.manualCheckReason).toContain('path is too long');
  });

  test('a provider-repair run leaves the source free for a new check', async () => {
    const repairRun = {
      proof_run_id: 'repair-run',
      run_mode: 'one_round',
      scope: 'autonomous',
      source_type: 'brainstorm',
      source_id: 'topic-1',
      lifecycle_generation: 1,
      status: 'error',
      terminal_reason: 'repair_required',
      last_error_summary: 'OpenAI Codex OAuth is not configured.',
    };
    vi.spyOn(autonomousAPI, 'getProofStatus').mockResolvedValue({
      lean4_enabled: true,
      manual_check_ready: true,
      workspace_ready: true,
      lean4_version: '4.20',
    });
    vi.spyOn(autonomousAPI, 'listProofRuns').mockResolvedValue({ runs: [] });
    // The detail hydration races the worker's cleanup and sees a stale state.
    const getRun = vi.spyOn(autonomousAPI, 'getProofRun').mockResolvedValue({
      ...repairRun,
      status: 'stopping',
    });

    const { result } = renderHook(() => useProofCheckRuntime());
    await waitFor(() => expect(result.current.manualCheckEnabled).toBe(true));

    act(() => {
      websocket.emit('proof_run_terminal', repairRun);
    });
    await waitFor(() => expect(getRun).toHaveBeenCalledWith('repair-run'));

    await waitFor(() => {
      const state = result.current.getSourceState('brainstorm', 'topic-1', 'autonomous');
      expect(state?.status).toBe('error');
      expect(isProofRunBusy(state)).toBe(false);
    });
  });

  test('recovers a committed source run after an ambiguous queue transport failure', async () => {
    const recovered = {
      proof_run_id: 'recovered-run',
      run_mode: 'loop_with_pruning',
      scope: 'autonomous',
      source_type: 'paper',
      source_id: 'paper-1',
      source_key: 'autonomous:paper:paper-1',
      lifecycle_generation: 2,
      status: 'running',
      updated_at: '2026-08-03T10:00:00Z',
    };
    vi.spyOn(autonomousAPI, 'getProofStatus').mockResolvedValue({
      lean4_enabled: true,
      manual_check_ready: true,
      workspace_ready: true,
      lean4_version: '4.20',
    });
    vi.spyOn(autonomousAPI, 'runProofCheck').mockRejectedValue(new MotoApiError(
      'Queue response was lost',
      { kind: API_ERROR_KINDS.AMBIGUOUS_TRANSPORT },
    ));
    const listRuns = vi.spyOn(autonomousAPI, 'listProofRuns').mockImplementation(async (query = {}) => (
      query.sourceId
        ? {
            runs: [recovered],
            ambiguous: false,
            preferred_proof_run_id: 'recovered-run',
          }
        : { runs: [] }
    ));

    const { result } = renderHook(() => useProofCheckRuntime());
    await waitFor(() => expect(listRuns).toHaveBeenCalled());

    let queued;
    await act(async () => {
      queued = await result.current.queueManualProofCheck({
        sourceType: 'paper',
        sourceId: 'paper-1',
        scope: 'autonomous',
        runMode: 'loop_with_pruning',
      });
    });

    expect(queued.proof_run_id).toBe('recovered-run');
    expect(listRuns).toHaveBeenCalledWith({
      scope: 'autonomous',
      sourceType: 'paper',
      sourceId: 'paper-1',
    });
    await waitFor(() => {
      expect(result.current.getSourceState('paper', 'paper-1', 'autonomous')?.proof_run_id)
        .toBe('recovered-run');
    });
  });

  test('refreshes authoritative run state after a stale control conflict', async () => {
    const run = {
      proof_run_id: 'run-1',
      run_mode: 'loop_with_pruning',
      scope: 'manual',
      source_type: 'paper',
      source_id: 'manual_compiler_current',
      lifecycle_generation: 4,
      status: 'running',
      updated_at: '2026-08-03T10:00:00Z',
    };
    vi.spyOn(autonomousAPI, 'getProofStatus').mockResolvedValue({
      lean4_enabled: true,
      manual_check_ready: true,
      workspace_ready: true,
      lean4_version: '4.20',
    });
    vi.spyOn(autonomousAPI, 'listProofRuns').mockResolvedValue({ runs: [run] });
    vi.spyOn(autonomousAPI, 'stopProofRun').mockRejectedValue(new MotoApiError(
      'Lifecycle generation is stale',
      { kind: API_ERROR_KINDS.CONFLICT, status: 409 },
    ));
    const getRun = vi.spyOn(autonomousAPI, 'getProofRun').mockResolvedValue({
      ...run,
      lifecycle_generation: 5,
      status: 'stopped',
      resumable: true,
    });

    const { result } = renderHook(() => useProofCheckRuntime());
    await waitFor(() => expect(result.current.proofRuns).toHaveLength(1));
    let controlError;
    await act(async () => {
      try {
        await result.current.stopProofRun(run, 4);
      } catch (error) {
        controlError = error;
      }
    });
    expect(controlError?.message).toBe('Lifecycle generation is stale');
    expect(getRun).toHaveBeenCalledWith('run-1');
    await waitFor(() => {
      expect(result.current.proofRuns[0]).toEqual(expect.objectContaining({
        lifecycle_generation: 5,
        status: 'stopped',
      }));
    });
  });

  test('returns terminal source state so status controls can show completion', async () => {
    const run = {
      proof_run_id: 'completed-run',
      run_mode: 'one_round',
      scope: 'autonomous',
      source_type: 'paper',
      source_id: 'paper-1',
      source_key: 'autonomous:paper:paper-1',
      lifecycle_generation: 2,
      status: 'completed',
      terminal_reason: 'round_complete',
      updated_at: '2026-08-03T10:00:00Z',
    };
    vi.spyOn(autonomousAPI, 'getProofStatus').mockResolvedValue({
      lean4_enabled: true,
      manual_check_ready: true,
      workspace_ready: true,
      lean4_version: '4.20',
    });
    vi.spyOn(autonomousAPI, 'listProofRuns').mockResolvedValue({ runs: [run] });

    const { result } = renderHook(() => useProofCheckRuntime());

    await waitFor(() => {
      expect(result.current.getSourceState('paper', 'paper-1', 'autonomous')).toEqual(
        expect.objectContaining({
          proof_run_id: 'completed-run',
          status: 'completed',
          terminal_reason: 'round_complete',
          statusLabel: 'completed',
        }),
      );
    });
  });
});

