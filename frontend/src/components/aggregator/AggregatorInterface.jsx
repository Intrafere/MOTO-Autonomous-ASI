import React, { useState, useEffect } from 'react';
import { api } from '../../services/api';
import TextFileUploader from '../TextFileUploader';
import { normalizeOpenRouterReasoningEffort } from '../../utils/openRouterSelection';
import { normalizeRoleTemperature } from '../../utils/roleTemperature';
import { normalizeRoleMaxCallSeconds } from '../../utils/roleMaxCallTime';
import { normalizeSuperchargeAcceptanceDepth } from '../../utils/superchargeDepth';
import '../autonomous/AutonomousResearch.css';
import '../settings-common.css';

export default function AggregatorInterface({
  config,
  setConfig,
  capabilities,
  connectivityStatus,
  anyWorkflowRunning = false,
  onWorkflowRunningChange = null,
  developerModeEnabled = false,
}) {
  const [isRunning, setIsRunning] = useState(false);
  const [status, setStatus] = useState(null);
  const lmStudioEnabled = capabilities?.lmStudioEnabled !== false;
  const attachedFiles = config.uploadedFiles || [];

  useEffect(() => {
    fetchStatus();
    const interval = setInterval(fetchStatus, 2000);
    return () => clearInterval(interval);
  }, []);

  const fetchStatus = async () => {
    try {
      const data = await api.getStatus();
      setStatus(data);
      setIsRunning(data.is_running);
      if (data.is_running) {
        onWorkflowRunningChange?.(true);
      }
    } catch (error) {
      console.error('Failed to fetch status:', error);
    }
  };

  const handleFileUpload = async (event) => {
    const files = Array.from(event.target.files);
    event.target.value = '';
    
    for (const file of files) {
      try {
        const result = await api.uploadFile(file);
        setConfig(prev => ({
          ...prev,
          uploadedFiles: Array.from(new Set([...(prev.uploadedFiles || []), result.path]))
        }));
      } catch (error) {
        console.error('Failed to upload file:', error);
        alert(`Failed to upload ${file.name}: ${error.details || error.message}`);
      }
    }
  };

  const handleTextFileLoaded = (content, filename = 'uploaded-file') => {
    const isLeanFile = filename.toLowerCase().endsWith('.lean');
    const labeledContext = `[UPLOADED ${isLeanFile ? 'LEAN FILE' : 'TEXT FILE'}: ${filename}]\n${content}`;
    setConfig(prev => {
      const separator = prev.userPrompt.trim() ? '\n\n' : '';
      return {
        ...prev,
        userPrompt: prev.userPrompt + separator + labeledContext
      };
    });
  };

  const handleRemoveUploadedFile = async (filePath) => {
    setConfig(prev => ({
      ...prev,
      uploadedFiles: (prev.uploadedFiles || []).filter(path => path !== filePath)
    }));
    try {
      await api.deleteUploadedFile(filePath);
    } catch (error) {
      console.error('Failed to remove uploaded file:', error);
      alert(`Removed ${filePath} from this run, but failed to delete it from upload storage: ${error.details || error.message}`);
    }
  };

  const handleStart = async () => {
    if (anyWorkflowRunning && !isRunning) {
      alert('Another workflow is already running. Stop it before starting the Aggregator.');
      return;
    }

    if (!config.userPrompt.trim()) {
      alert('Please enter a user prompt');
      return;
    }
    
    // Validate submitter configs
    const submitterConfigs = config.submitterConfigs || [];
    if (submitterConfigs.length === 0) {
      alert('Please configure at least one submitter in Settings tab');
      return;
    }
    const hasInvalidSubmitter = submitterConfigs.some(s => !s.modelId);
    if (hasInvalidSubmitter) {
      alert('Please select a model for all submitters in Settings tab');
      return;
    }
    if (!config.validatorModel) {
      alert('Please select a validator model in Settings tab');
      return;
    }

    try {
      // Format submitter configs for backend (includes OpenRouter provider fields)
      const formattedConfigs = submitterConfigs.map(s => ({
        submitter_id: s.submitterId,
        provider: lmStudioEnabled ? (s.provider || 'lm_studio') : 'openrouter',
        model_id: s.modelId,
        openrouter_provider: s.openrouterProvider || null,
        openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(s.openrouterReasoningEffort, lmStudioEnabled ? s.provider : 'openrouter'),
        lm_studio_fallback_id: lmStudioEnabled ? (s.lmStudioFallbackId || null) : null,
        context_window: s.contextWindow,
        max_output_tokens: s.maxOutputTokens,
        supercharge_enabled: Boolean(s.superchargeEnabled),
        supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(s.superchargeAcceptanceDepth),
        temperature: normalizeRoleTemperature(s.temperature),
        max_call_seconds: normalizeRoleMaxCallSeconds(s.maxCallSeconds),
      }));

      const assistantMemoryEnabled = connectivityStatus?.skills?.agent_conversation_memory?.enabled !== false;
      await api.startAggregator({
        user_prompt: config.userPrompt,
        submitter_configs: formattedConfigs,
        creativity_emphasis_boost_enabled: developerModeEnabled && Boolean(config.creativityEmphasisBoostEnabled),
        // Validator config with OpenRouter support
        validator_provider: lmStudioEnabled ? (config.validatorProvider || 'lm_studio') : 'openrouter',
        validator_model: config.validatorModel,
        validator_openrouter_provider: config.validatorOpenrouterProvider || null,
        validator_openrouter_reasoning_effort: normalizeOpenRouterReasoningEffort(config.validatorOpenrouterReasoningEffort, lmStudioEnabled ? config.validatorProvider : 'openrouter'),
        validator_lm_studio_fallback: lmStudioEnabled ? (config.validatorLmStudioFallback || null) : null,
        validator_context_size: config.validatorContextSize,
        validator_max_output_tokens: config.validatorMaxOutput,
        validator_supercharge_enabled: Boolean(config.validatorSuperchargeEnabled),
        validator_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(config.validatorSuperchargeAcceptanceDepth),
        validator_temperature: normalizeRoleTemperature(config.validatorTemperature),
        validator_max_call_seconds: normalizeRoleMaxCallSeconds(config.validatorMaxCallSeconds),
        assistant_provider: assistantMemoryEnabled
          ? (lmStudioEnabled ? (config.assistantProvider || config.validatorProvider || 'lm_studio') : 'openrouter')
          : (lmStudioEnabled ? (config.validatorProvider || 'lm_studio') : 'openrouter'),
        assistant_model: assistantMemoryEnabled ? (config.assistantModel || config.validatorModel) : '',
        assistant_openrouter_provider: assistantMemoryEnabled
          ? (config.assistantOpenrouterProvider || null)
          : null,
        assistant_openrouter_reasoning_effort: assistantMemoryEnabled
          ? normalizeOpenRouterReasoningEffort(config.assistantOpenrouterReasoningEffort || config.validatorOpenrouterReasoningEffort, lmStudioEnabled ? (config.assistantProvider || config.validatorProvider) : 'openrouter')
          : 'auto',
        assistant_lm_studio_fallback: assistantMemoryEnabled && lmStudioEnabled
          ? (config.assistantLmStudioFallback || config.validatorLmStudioFallback || null)
          : null,
        assistant_context_size: assistantMemoryEnabled ? (config.assistantContextSize || config.validatorContextSize) : 0,
        assistant_max_output_tokens: assistantMemoryEnabled ? (config.assistantMaxOutput || config.validatorMaxOutput) : 0,
        assistant_supercharge_enabled: assistantMemoryEnabled && Boolean(config.assistantSuperchargeEnabled),
        assistant_supercharge_acceptance_depth: normalizeSuperchargeAcceptanceDepth(config.assistantSuperchargeAcceptanceDepth ?? config.validatorSuperchargeAcceptanceDepth),
        assistant_temperature: assistantMemoryEnabled
          ? normalizeRoleTemperature(config.assistantTemperature)
          : null,
        assistant_max_call_seconds: assistantMemoryEnabled
          ? normalizeRoleMaxCallSeconds(config.assistantMaxCallSeconds)
          : null,
        uploaded_files: config.uploadedFiles,
      });
      setIsRunning(true);
      onWorkflowRunningChange?.(true);
    } catch (error) {
      console.error('Failed to start aggregator:', error);
      alert(`Failed to start aggregator: ${error.details || error.message}`);
    }
  };

  const handleStop = async () => {
    try {
      await api.stopAggregator();
      setIsRunning(false);
      onWorkflowRunningChange?.(false);
    } catch (error) {
      console.error('Failed to stop aggregator:', error);
      alert('Failed to stop aggregator');
    }
  };

  return (
    <div className={`workflow-main-interface aggregator-interface ${isRunning ? 'workflow-main-interface--running' : ''}`}>
      <h1>Aggregator Interface</h1>
      
      <div className="metric-card">
        <div className="metric-label">Status</div>
        <div className="metric-value">
          <span className={`status-badge ${isRunning ? 'status-running' : 'status-stopped'}`}>
            {isRunning ? 'Running' : 'Stopped'}
          </span>
        </div>
      </div>

      <div className="form-group prompt-composer-section">
        <div className="prompt-composer">
          <label htmlFor="aggregator-user-prompt">User Prompt *</label>
          <textarea
            id="aggregator-user-prompt"
            value={config.userPrompt}
            onChange={(e) => setConfig({ ...config, userPrompt: e.target.value })}
            placeholder='Be descriptive, this prompt should direct an open-ended brainstorming question, i.e. "Tell me all of the reasons we both should or should not be able to mathematically \"square the circle\"."'
            disabled={isRunning}
            rows={5}
          />
          <div className="prompt-composer-actions">
            <TextFileUploader
              onFileLoaded={handleTextFileLoaded}
              disabled={isRunning}
              maxSizeMB={5}
              showCharCount={true}
              confirmIfNotEmpty={true}
              existingPromptLength={config.userPrompt.length}
            />
            {!isRunning ? (
              <button
                type="button"
                onClick={handleStart}
                className="btn-start prompt-composer-primary"
                disabled={anyWorkflowRunning && !isRunning}
              >
                Start Aggregator
              </button>
            ) : (
              <button type="button" onClick={handleStop} className="btn-stop">
                Stop Aggregator
              </button>
            )}
          </div>
        </div>
        {developerModeEnabled && (
          <div className="prompt-composer-options">
            <label className="settings-checkbox-label prompt-composer-option">
              <input
                type="checkbox"
                checked={Boolean(config.creativityEmphasisBoostEnabled)}
                onChange={(e) => setConfig({ ...config, creativityEmphasisBoostEnabled: e.target.checked })}
                disabled={isRunning}
              />
              Creativity Emphasis Boost
            </label>
          </div>
        )}
      </div>

      <div className="form-group">
        <label htmlFor="aggregator-context-file-upload">Attach Context Files (optional)</label>
        <input
          id="aggregator-context-file-upload"
          type="file"
          onChange={handleFileUpload}
          multiple
          accept=".txt,.lean,text/plain,text/x-lean"
          disabled={isRunning}
        />
        <small className="settings-hint">
          Attached .txt and .lean files are kept as separate context sources and use direct-first/RAG allocation.
        </small>
        {attachedFiles.length > 0 && (
          <div className="attached-file-list" aria-label="Attached context files">
            {attachedFiles.map((filePath) => (
              <span className="attached-file-chip" key={filePath}>
                <span className="attached-file-name">{filePath}</span>
                <button
                  type="button"
                  className="attached-file-remove"
                  onClick={() => handleRemoveUploadedFile(filePath)}
                  disabled={isRunning}
                  aria-label={`Remove ${filePath}`}
                >
                  ×
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      {status && (
        <div className="grid-3">
          <div className="metric-card">
            <div className="metric-label">Total Submissions</div>
            <div className="metric-value">{status.total_submissions}</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Accepted</div>
            <div className="metric-value" style={{ color: '#4CAF50' }}>
              {status.total_acceptances}
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Rejected</div>
            <div className="metric-value error-text">
              {status.total_rejections}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

