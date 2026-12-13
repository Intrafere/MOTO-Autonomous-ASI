import React, { useState, useEffect, useRef, useCallback } from 'react';
import { compilerAPI } from '../../services/api';
import { websocket } from '../../services/websocket';
import PaperProofViewer, { PaperProofMetrics } from '../PaperProofViewer';
import {
  PDF_UNAVAILABLE_MESSAGE,
  downloadRawText,
  downloadPDFViaBackend,
  isPDFDownloadAvailable,
  sanitizeFilename,
} from '../../utils/downloadHelpers';
import { prependDisclaimer } from '../../utils/disclaimerHelper';
import { viewedPdfMetadata } from '../../utils/translatedDownloads';
import useViewedTranslations from '../../hooks/useViewedTranslations';
import PaperCritiqueModal from '../PaperCritiqueModal';
import ProofCheckModeModal from '../autonomous/ProofCheckModeModal';
import ProofRunStatusControls from '../autonomous/ProofRunStatusControls';
import {
  isProofRunBusy,
  MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID,
  useProofCheckRuntime,
} from '../../hooks/useProofCheckRuntime';
import '../settings-common.css';

function LivePaper({ capabilities }) {
  const [paper, setPaper] = useState('');
  const [outline, setOutline] = useState('');
  const [wordCount, setWordCount] = useState(0);
  const [paperMetrics, setPaperMetrics] = useState({});
  const [version, setVersion] = useState(0);
  const [autoScroll, setAutoScroll] = useState(true);
  const [isSaving, setIsSaving] = useState(false);
  const [isGeneratingPDF, setIsGeneratingPDF] = useState(false);
  const { reportView, downloadFor } = useViewedTranslations();
  const [proofActionMessage, setProofActionMessage] = useState('');
  const [proofCheckModalOpen, setProofCheckModalOpen] = useState(false);
  const [proofCheckStarting, setProofCheckStarting] = useState(false);
  const paperContainerRef = useRef(null);
  const pdfDownloadAvailable = isPDFDownloadAvailable(capabilities);
  const {
    canQueueManualProofCheck,
    getManualCheckReason,
    getSourceState,
    queueManualProofCheck,
    stopProofRun,
  } = useProofCheckRuntime();
  
  // Critique modal state
  const [critiqueModalOpen, setCritiqueModalOpen] = useState(false);

  const wsDebounceRef = useRef(null);
  const loadPaperRef = useRef(null);

  // Always-current ref so the debounced WS handler never holds a stale closure.
  useEffect(() => { loadPaperRef.current = loadPaper; });

  const debouncedLoadPaper = useCallback(() => {
    if (wsDebounceRef.current) clearTimeout(wsDebounceRef.current);
    wsDebounceRef.current = setTimeout(() => loadPaperRef.current?.(), 2000);
  }, []);

  useEffect(() => {
    loadPaper();
    loadStatus();
    
    const interval = setInterval(() => {
      loadPaper();
      loadStatus();
    }, 10000);

    websocket.on('paper_updated', debouncedLoadPaper);
    websocket.on('self_review_appended', debouncedLoadPaper);

    return () => {
      clearInterval(interval);
      if (wsDebounceRef.current) clearTimeout(wsDebounceRef.current);
      websocket.off('paper_updated', debouncedLoadPaper);
      websocket.off('self_review_appended', debouncedLoadPaper);
    };
  }, []);

  useEffect(() => {
    if (autoScroll && paperContainerRef.current) {
      paperContainerRef.current.scrollTop = paperContainerRef.current.scrollHeight;
    }
  }, [paper, autoScroll]);

  const [isRunning, setIsRunning] = useState(false);

  const loadPaper = async () => {
    try {
      const response = await compilerAPI.getPaper();
      setPaper(response.data.paper);
      setWordCount(response.data.word_count);
      setPaperMetrics(response.data);
      setVersion(response.data.version);
      
      // Also load outline for downloads
      try {
        const outlineResponse = await compilerAPI.getOutline();
        setOutline(outlineResponse.data.outline || '');
      } catch (err) {
        console.error('Failed to load outline:', err);
        setOutline('');
      }
    } catch (error) {
      console.error('Failed to load paper:', error);
    }
  };

  const loadStatus = async () => {
    try {
      const response = await compilerAPI.getStatus();
      setIsRunning(response.data.is_running);
    } catch (error) {
      console.error('Failed to load status:', error);
    }
  };

  const handleSaveDraft = async () => {
    setIsSaving(true);
    try {
      const response = await compilerAPI.savePaper();
      alert(response.data.message);
    } catch (error) {
      console.error('Failed to save paper:', error);
      alert('Failed to save paper: ' + error.message);
    } finally {
      setIsSaving(false);
    }
  };

  const handleGenerateFinal = async () => {
    if (!confirm('This will stop the compiler and save the final paper. Continue?')) {
      return;
    }

    try {
      // Stop compiler
      await compilerAPI.stop();
      
      // Save paper
      await handleSaveDraft();
      
      alert('Final paper generated and saved!');
    } catch (error) {
      console.error('Failed to generate final:', error);
      alert('Failed to generate final: ' + error.message);
    }
  };

  const handleClearPaper = async () => {
    const message = 'Are you sure you want to DELETE this paper and RESTART from scratch?\n\n' +
      'This will:\n' +
      '• Delete the current paper content\n' +
      '• Delete the current outline\n' +
      '• Clear all rejection/acceptance logs\n' +
      '• Archive active manual proofs and remove them from future prompt context\n' +
      '• Restart from outline creation\n\n' +
      'This action CANNOT be undone!';
    
    if (!confirm(message)) {
      return;
    }

    try {
      await compilerAPI.clearPaper();
      localStorage.removeItem('compiler_prompt');
      alert('Paper reset successfully. Starting fresh from outline creation.');
      // Refresh paper to show empty state
      loadPaper();
      loadStatus();
    } catch (error) {
      console.error('Failed to clear paper:', error);
      alert('Failed to clear paper: ' + error.message);
    }
  };

  const handleDownloadPDF = async () => {
    if (!pdfDownloadAvailable) {
      alert(PDF_UNAVAILABLE_MESSAGE);
      return;
    }

    if (!paper) {
      alert('No paper content available to download');
      return;
    }

    const download = downloadFor(paper, sanitizeFilename('compiler_paper'));
    const metadata = viewedPdfMetadata({
      title: 'Compiler Paper',
      wordCount: wordCount,
      date: new Date().toLocaleDateString(),
      models: null,
    }, download);

    await downloadPDFViaBackend(
      download.content,
      metadata,
      download.filename,
      outline,
      () => setIsGeneratingPDF(true),
      () => setIsGeneratingPDF(false),
      (error) => {
        setIsGeneratingPDF(false);
        console.error('PDF generation error:', error);
        alert('PDF generation failed: ' + error.message);
      },
      'paper',
      { pdfDownloadAvailable },
    );
  };

  const handleDownloadRawText = () => {
    if (!paper) {
      alert('No paper content available to download');
      return;
    }
    
    const download = downloadFor(paper, sanitizeFilename('compiler_paper'));
    downloadRawText(download.content, download.filename, outline, 'paper');
  };

  const handleProofCheck = () => {
    setProofActionMessage('');
    setProofCheckModalOpen(true);
  };

  const startProofCheck = async (runMode, runOptions = {}) => {
    try {
      setProofCheckStarting(true);
      await queueManualProofCheck({
        sourceType: 'paper',
        sourceId: MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID,
        scope: 'manual',
        runMode,
        ...runOptions,
      });
      setProofActionMessage(`Queued ${runMode === 'loop_with_pruning' ? 'continuous' : 'one-round'} proof check for the current manual Compiler paper.`);
      setProofCheckModalOpen(false);
    } catch (error) {
      setProofActionMessage(`Failed to queue proof check: ${error.message}`);
    } finally {
      setProofCheckStarting(false);
    }
  };

  const proofCheckState = getSourceState('paper', MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID, 'manual');
  const proofCheckLabel = proofCheckState?.status === 'queued'
    ? 'Queueing Proof Check...'
    : proofCheckState?.status === 'running'
      ? `Proof Check Running${proofCheckState.candidateCount ? ` (${proofCheckState.candidateCount})` : '...'}`
      : 'Search For More Mathematical Proofs';
  const proofCheckEnabled = Boolean(paper) && canQueueManualProofCheck('paper', MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID);
  const proofCheckTitle = proofCheckState?.status === 'running'
    ? 'A proof verification is already running for the current manual Compiler paper.'
    : getManualCheckReason('paper', MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID) || 'Queue a manual proof check for this paper.';

  return (
    <div className="live-paper">
      <div className="paper-header">
        <h2>Live Paper</h2>
        <div className="paper-meta">
          <PaperProofMetrics content={paper} metrics={paperMetrics} />
          <span className="version">v{version}</span>
        </div>
      </div>

      <div className="paper-controls">
        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={autoScroll}
            onChange={(e) => setAutoScroll(e.target.checked)}
          />
          Auto-scroll
        </label>

        <div className="button-group">
          <button
            onClick={handleDownloadPDF}
            className="btn btn-secondary"
            disabled={!paper || isGeneratingPDF || !pdfDownloadAvailable}
            title={pdfDownloadAvailable ? 'Download as PDF' : PDF_UNAVAILABLE_MESSAGE}
          >
            {isGeneratingPDF ? 'Preparing PDF...' : 'PDF'}
          </button>

          <button
            onClick={handleDownloadRawText}
            className="btn btn-secondary"
            disabled={!paper}
            title="Download as text"
          >
            Text
          </button>

          <button
            onClick={handleProofCheck}
            className="btn btn-secondary"
            disabled={!proofCheckEnabled || isProofRunBusy(proofCheckState)}
            title={paper ? proofCheckTitle : 'No paper content to prove yet.'}
          >
            {proofCheckLabel}
          </button>

          <button
            onClick={handleSaveDraft}
            className="btn btn-secondary"
            disabled={isSaving}
          >
            {isSaving ? 'Saving...' : 'Save Draft'}
          </button>

          <button
            onClick={handleGenerateFinal}
            className="btn btn-primary"
          >
            Generate Final
          </button>

          <button
            onClick={handleClearPaper}
            className="btn btn-danger"
            disabled={isRunning}
            title="Delete paper and restart from scratch"
          >
            🗑️ Delete & Retry
          </button>

          <button
            onClick={() => setCritiqueModalOpen(true)}
            className="btn-critique"
            disabled={!paper}
            title="Ask validator to critique this paper"
            style={{
              background: 'linear-gradient(135deg, #1eff1c 0%, #0fcc0d 100%)',
              border: 'none',
              color: '#0b2e0b',
              padding: '0.5rem 1rem',
              borderRadius: '4px',
              cursor: 'pointer',
              fontWeight: '500',
              fontSize: '0.85rem'
            }}
          >
            ⭐ Ask Validator to Critique
          </button>
        </div>
      </div>

      {proofActionMessage && (
        <div className={`test-result-banner ${proofActionMessage.startsWith('Failed') ? 'test-result-banner--error' : 'test-result-banner--success'}`}>
          {proofActionMessage}
        </div>
      )}
      {proofCheckModalOpen && (
        <ProofCheckModeModal
          sourceTitle="the current manual Compiler paper"
          sourceType="paper"
          sourceId={MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID}
          busy={proofCheckStarting}
          error={proofActionMessage.startsWith('Failed') ? proofActionMessage : ''}
          onClose={() => setProofCheckModalOpen(false)}
          onConfirm={startProofCheck}
        />
      )}
      <ProofRunStatusControls
        run={proofCheckState}
        sourceLabel="Current manual Compiler paper"
        onStop={stopProofRun}
      />

      <div className="paper-container" ref={paperContainerRef}>
        {paper ? (
          <PaperProofViewer
            documentId="compiler:live-paper"
            translationKind="live_paper"
            translationTitle="Compiler Paper"
            content={prependDisclaimer(paper, 'paper')}
            metrics={paperMetrics}
            className="paper-content-renderer"
            onTranslationView={reportView}
          />
        ) : (
          <div className="paper-empty">
            {!isRunning ? (
              <>
                <h3>Compiler Not Started</h3>
                <p>The compiler has not been started yet.</p>
                <p>Go to the <strong>Compiler Interface</strong> tab to configure and start the compiler.</p>
                <p style={{marginTop: '1rem', fontSize: '0.9rem', color: '#666'}}>
                  The compiler will transform the aggregator's accepted submissions into a cohesive academic paper.
                </p>
              </>
            ) : (
              <>
                <h3>Paper Generation In Progress</h3>
                <p>The compiler is running and will begin generating paper content soon...</p>
                <p style={{marginTop: '1rem', fontSize: '0.9rem', color: '#666'}}>
                  Current mode: {wordCount === 0 ? 'Initializing outline' : 'Building paper'}
                </p>
              </>
            )}
          </div>
        )}
      </div>

      <div className="paper-footer">
        <p className="info-text">
          This paper is being constructed in real-time from the aggregator database.
          The compiler follows a sequential workflow: outline creation → paper construction → review → rigor enhancement.
        </p>
      </div>

      {/* Critique Modal */}
      <PaperCritiqueModal
        isOpen={critiqueModalOpen}
        onClose={() => setCritiqueModalOpen(false)}
        paperType="compiler_paper"
        paperId={null}
        paperTitle="Compiler Paper"
        onGenerateCritique={(customPrompt, validatorConfig) => compilerAPI.generateCritique(customPrompt, validatorConfig)}
        onGetCritiques={() => compilerAPI.getCritiques()}
      />
    </div>
  );
}

export default LivePaper;
