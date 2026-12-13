import React, { useEffect, useMemo, useState } from 'react';
import PaperProofViewer, { PaperProofMetrics } from '../PaperProofViewer';
import PaperCritiqueModal from '../PaperCritiqueModal';
import ProofCheckModeModal from './ProofCheckModeModal';
import ProofRunStatusControls from './ProofRunStatusControls';
import PaperBatchPruneControls, {
  isPaperBatchPruneEligible,
  paperTargetKey,
} from './PaperBatchPruneControls';
import { autonomousAPI } from '../../services/api';
import {
  PDF_UNAVAILABLE_MESSAGE,
  downloadRawText,
  downloadPDFViaBackend,
  isPDFDownloadAvailable,
  sanitizeFilename,
} from '../../utils/downloadHelpers';
import { buildResearchRunGroups, formatRunPromptPreview } from '../../utils/researchRunHistory';
import { isProofRunBusy, useProofCheckRuntime } from '../../hooks/useProofCheckRuntime';
import useViewedTranslations from '../../hooks/useViewedTranslations';
import { viewedPdfMetadata } from '../../utils/translatedDownloads';
import { websocket } from '../../services/websocket';
import './FinalAnswerLibrary.css';
import './AutonomousResearch.css';
import './Stage2PaperHistory.css';

function getCritiqueColor(rating) {
  if (rating >= 8) return '#10b981';
  if (rating >= 6.25) return '#18cc17';
  if (rating >= 4) return '#eab308';
  if (rating >= 2) return '#f97316';
  return '#ef4444';
}

function formatDate(dateStr) {
  if (!dateStr) return 'N/A';
  return new Date(dateStr).toLocaleString();
}

function truncateAbstract(abstract, maxLength = 220) {
  if (!abstract || abstract.length <= maxLength) return abstract;
  return `${abstract.substring(0, maxLength)}...`;
}

export default function Stage2PaperHistory({ onCurrentSessionDataChanged, capabilities }) {
  const [papers, setPapers] = useState([]);
  const [prunedPapers, setPrunedPapers] = useState([]);
  const [finalAnswers, setFinalAnswers] = useState([]);
  const [sessionsResponse, setSessionsResponse] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [expandedId, setExpandedId] = useState(null);
  const [expandedContent, setExpandedContent] = useState(null);
  const [loadingContentId, setLoadingContentId] = useState(null);
  const { reportView, downloadFor } = useViewedTranslations();
  const [searchTerm, setSearchTerm] = useState('');
  const [deleteConfirmId, setDeleteConfirmId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);
  const [deleteAllPrunedConfirm, setDeleteAllPrunedConfirm] = useState(false);
  const [deletingAllPruned, setDeletingAllPruned] = useState(false);
  const [generatingPdfId, setGeneratingPdfId] = useState(null);
  const [critiqueModalOpen, setCritiqueModalOpen] = useState(false);
  const [critiquePaper, setCritiquePaper] = useState(null);
  const [proofActionMessage, setProofActionMessage] = useState('');
  const [proofCheckTarget, setProofCheckTarget] = useState(null);
  const [proofCheckStarting, setProofCheckStarting] = useState(false);
  const [selectedPaperKeys, setSelectedPaperKeys] = useState(() => new Set());
  const [batchPruning, setBatchPruning] = useState(false);
  const [batchPruneMessage, setBatchPruneMessage] = useState('');
  const pdfDownloadAvailable = isPDFDownloadAvailable(capabilities);
  const {
    getSourceState,
    manualCheckEnabled,
    manualCheckReason,
    queueManualProofCheck,
    stopProofRun,
  } = useProofCheckRuntime();

  useEffect(() => {
    loadPaperHistory();
  }, []);

  useEffect(() => {
    const unsubscribeNovelProof = websocket.on('novel_proof_discovered', async (data) => {
      if (!expandedContent || data.source_type !== 'paper') {
        return;
      }

      const matchesExpandedPaper = (
        data.source_id === expandedId ||
        data.source_id === expandedContent.paper_id
      );
      if (!matchesExpandedPaper) {
        return;
      }

      try {
        const refreshed = await autonomousAPI.getHistoryPaper(
          expandedContent.session_id,
          expandedContent.paper_id,
        );
        setExpandedContent(refreshed);
      } catch (error) {
        console.error('Failed to refresh history paper after proof append:', error);
      }
    });

    return () => unsubscribeNovelProof();
  }, [expandedId, expandedContent]);

  const loadPaperHistory = async () => {
    try {
      setLoading(true);
      setError(null);

      const [papersResult, prunedPapersResult, sessionsResult, finalAnswersResult] = await Promise.allSettled([
        autonomousAPI.getPaperHistory(),
        autonomousAPI.getPrunedPaperHistory(),
        autonomousAPI.getSessions(),
        fetch('/api/auto-research/final-answer-library').then(async (response) => {
          if (!response.ok) {
            throw new Error('Failed to load Stage 3 final answer history');
          }
          return response.json();
        }),
      ]);

      if (papersResult.status !== 'fulfilled') {
        throw papersResult.reason;
      }

      const activePapers = papersResult.value.papers || [];
      const prunedHistoryPapers = prunedPapersResult.status === 'fulfilled'
        ? (prunedPapersResult.value.papers || [])
        : [];
      setPrunedPapers(prunedHistoryPapers);
      setPapers([...activePapers, ...prunedHistoryPapers]);

      if (prunedPapersResult.status !== 'fulfilled') {
        console.warn('Stage 2 history: failed to load pruned paper history', prunedPapersResult.reason);
      }

      if (sessionsResult.status === 'fulfilled') {
        setSessionsResponse(sessionsResult.value);
      } else {
        setSessionsResponse(null);
        console.warn('Stage 2 history: failed to load sessions metadata', sessionsResult.reason);
      }

      if (finalAnswersResult.status === 'fulfilled' && finalAnswersResult.value.success) {
        setFinalAnswers(finalAnswersResult.value.final_answers || []);
      } else {
        setFinalAnswers([]);
        if (finalAnswersResult.status === 'rejected') {
          console.warn('Stage 2 history: failed to load Stage 3 final answer metadata', finalAnswersResult.reason);
        }
      }
    } catch (err) {
      setError(`Error loading Stage 2 history: ${err.message}`);
      console.error('Failed to load Stage 2 paper history:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleProofCheck = (event, paper) => {
    event.stopPropagation();
    if (paper.is_pruned || paper.status !== 'complete') return;
    setProofActionMessage('');
    setProofCheckTarget(paper);
  };

  const startProofCheck = async (runMode, runOptions = {}) => {
    const paper = proofCheckTarget;
    if (!paper) return;
    try {
      setProofCheckStarting(true);
      await queueManualProofCheck({
        sourceType: 'paper',
        sourceId: paper.history_id,
        scope: 'autonomous',
        runMode,
        ...runOptions,
      });
      setProofActionMessage(`Queued ${runMode === 'loop_with_pruning' ? 'continuous' : 'one-round'} proof check for paper ${paper.paper_id}.`);
      setProofCheckTarget(null);
    } catch (error) {
      setProofActionMessage(`Failed to queue proof check: ${error.message}`);
    } finally {
      setProofCheckStarting(false);
    }
  };

  const runGroups = useMemo(() => (
    buildResearchRunGroups({
      sessionsResponse,
      stage2Papers: papers,
      stage3Answers: finalAnswers,
    })
  ), [sessionsResponse, papers, finalAnswers]);

  const visibleRunGroups = useMemo(() => {
    const searchLower = searchTerm.trim().toLowerCase();
    const matchesPaper = (paper) => {
      const sources = (paper.source_brainstorm_ids || []).join(' ').toLowerCase();
      return (
        paper.title?.toLowerCase().includes(searchLower) ||
        paper.abstract?.toLowerCase().includes(searchLower) ||
        paper.user_prompt?.toLowerCase().includes(searchLower) ||
        paper.paper_id?.toLowerCase().includes(searchLower) ||
        paper.session_id?.toLowerCase().includes(searchLower) ||
        sources.includes(searchLower)
      );
    };

    return runGroups
      .map((runGroup) => ({
        ...runGroup,
        visibleStage2Papers: searchLower
          ? runGroup.stage2Papers.filter(matchesPaper)
          : runGroup.stage2Papers,
      }))
      .filter((runGroup) => runGroup.visibleStage2Papers.length > 0);
  }, [runGroups, searchTerm]);

  const visibleEligibleTargets = useMemo(() => (
    visibleRunGroups.flatMap((runGroup) => (
      runGroup.visibleStage2Papers
        .filter(isPaperBatchPruneEligible)
        .map(({ session_id, paper_id }) => ({ session_id, paper_id }))
    ))
  ), [visibleRunGroups]);

  useEffect(() => {
    const eligibleKeys = new Set(visibleEligibleTargets.map(paperTargetKey));
    setSelectedPaperKeys((current) => {
      const reconciled = new Set([...current].filter((key) => eligibleKeys.has(key)));
      return reconciled.size === current.size ? current : reconciled;
    });
  }, [visibleEligibleTargets]);

  const togglePaperSelection = (event, paper) => {
    event.stopPropagation();
    const key = paperTargetKey(paper);
    setSelectedPaperKeys((current) => {
      const next = new Set(current);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
    setBatchPruneMessage('');
  };

  const handleBatchPrune = async () => {
    const targets = visibleEligibleTargets.filter((target) => selectedPaperKeys.has(paperTargetKey(target)));
    if (targets.length === 0) return false;
    setBatchPruning(true);
    setBatchPruneMessage('');
    try {
      const result = await autonomousAPI.prunePapersBatch(targets);
      setSelectedPaperKeys(new Set());
      setBatchPruneMessage(`Pruned ${result.pruned_count ?? targets.length} selected ${targets.length === 1 ? 'paper' : 'papers'}.`);
      const refreshes = [loadPaperHistory()];
      if (onCurrentSessionDataChanged) {
        refreshes.push(onCurrentSessionDataChanged());
      }
      const refreshResults = await Promise.allSettled(refreshes);
      if (refreshResults.some((entry) => entry.status === 'rejected')) {
        setBatchPruneMessage(`Pruned ${result.pruned_count ?? targets.length} selected ${targets.length === 1 ? 'paper' : 'papers'}, but refreshing history failed. Reload to reconcile current state.`);
      }
      return true;
    } catch (err) {
      console.error('Failed to prune selected papers:', err);
      const stale = err?.status === 404 || err?.status === 409;
      const unknown = err?.kind === 'ambiguous_transport';
      setBatchPruneMessage(
        unknown
          ? 'The batch outcome is unknown because no backend response was received. Refreshing current state before another attempt.'
          : `Failed to prune selected papers. ${err.message}`
      );
      if (stale || unknown) {
        setSelectedPaperKeys(new Set());
        const refreshes = [loadPaperHistory()];
        if (onCurrentSessionDataChanged) refreshes.push(onCurrentSessionDataChanged());
        await Promise.allSettled(refreshes);
      }
      return false;
    } finally {
      setBatchPruning(false);
    }
  };

  const handleCardClick = async (paper) => {
    if (expandedId === paper.history_id) {
      setExpandedId(null);
      setExpandedContent(null);
      setLoadingContentId(null);
      return;
    }

    setExpandedId(paper.history_id);
    setExpandedContent(null);
    setLoadingContentId(paper.history_id);

    try {
      const data = paper.is_pruned
        ? await autonomousAPI.getPrunedHistoryPaper(paper.session_id, paper.paper_id)
        : await autonomousAPI.getHistoryPaper(paper.session_id, paper.paper_id);
      setExpandedContent(data);
    } catch (err) {
      console.error('Failed to load history paper content:', err);
      setExpandedContent({
        history_id: paper.history_id,
        content: 'Failed to load content',
        outline: '',
        title: paper.title,
        loadFailed: true,
      });
    } finally {
      setLoadingContentId(null);
    }
  };

  const handleDownloadRaw = (e, paper) => {
    e.stopPropagation();

    if (expandedId !== paper.history_id || !expandedContent) {
      alert('Please expand the paper first.');
      return;
    }

    const filenamePrefix = paper.is_pruned ? 'pruned_' : '';
    const download = downloadFor(
      expandedContent.content || '',
      sanitizeFilename(`${filenamePrefix}${paper.session_id}_${paper.paper_id}_${paper.title}`),
    );
    downloadRawText(download.content, download.filename, expandedContent.outline || '');
  };

  const handleDownloadPDF = async (e, paper) => {
    e.stopPropagation();

    if (!pdfDownloadAvailable) {
      alert(PDF_UNAVAILABLE_MESSAGE);
      return;
    }

    if (expandedId !== paper.history_id || !expandedContent) {
      alert('Please expand the paper first.');
      return;
    }

    const filenamePrefix = paper.is_pruned ? 'pruned_' : '';
    const download = downloadFor(
      expandedContent.content || '',
      sanitizeFilename(`${filenamePrefix}${paper.session_id}_${paper.paper_id}_${paper.title}`),
    );
    const metadata = viewedPdfMetadata({
      title: expandedContent.title || paper.title,
      wordCount: paper.word_count,
      date: paper.created_at ? new Date(paper.created_at).toLocaleDateString() : new Date().toLocaleDateString(),
      models: paper.model_usage ? Object.keys(paper.model_usage).join(', ') : null,
    }, download);

    await downloadPDFViaBackend(
      download.content,
      metadata,
      download.filename,
      expandedContent.outline || null,
      () => setGeneratingPdfId(paper.history_id),
      () => setGeneratingPdfId(null),
      (downloadError) => {
        setGeneratingPdfId(null);
        console.error('PDF generation error:', downloadError);
        alert(`PDF generation failed: ${downloadError.message}`);
      },
      null,
      { pdfDownloadAvailable },
    );
  };

  const handleOpenCritique = (e, paper) => {
    e.stopPropagation();
    setCritiquePaper(paper);
    setCritiqueModalOpen(true);
  };

  const handleDeleteClick = (e, paper) => {
    e.stopPropagation();
    setDeleteConfirmId(paper.history_id);
  };

  const handleDeleteCancel = (e) => {
    e.stopPropagation();
    setDeleteConfirmId(null);
  };

  const handleDeleteConfirm = async (paper) => {
    setDeletingId(paper.history_id);
    try {
      await autonomousAPI.deleteHistoryPaper(paper.session_id, paper.paper_id);
      if (expandedId === paper.history_id) {
        setExpandedId(null);
        setExpandedContent(null);
      }
      if (critiquePaper?.history_id === paper.history_id) {
        setCritiqueModalOpen(false);
        setCritiquePaper(null);
      }
      setDeleteConfirmId(null);
      await loadPaperHistory();
      if (onCurrentSessionDataChanged) {
        await onCurrentSessionDataChanged();
      }
    } catch (err) {
      console.error('Failed to delete history paper:', err);
      alert(`Failed to delete paper: ${err.message}`);
    } finally {
      setDeletingId(null);
    }
  };

  const handleDeleteAllPrunedConfirm = async () => {
    setDeletingAllPruned(true);
    try {
      const sessionIds = Array.from(new Set(prunedPapers.map((paper) => paper.session_id)));
      await Promise.all(sessionIds.map((sessionId) => autonomousAPI.deleteAllPrunedPapers(sessionId)));
      setDeleteAllPrunedConfirm(false);
      await loadPaperHistory();
      if (onCurrentSessionDataChanged) {
        await onCurrentSessionDataChanged();
      }
    } catch (err) {
      console.error('Failed to delete pruned papers:', err);
      alert(`Failed to delete pruned papers: ${err.message}`);
    } finally {
      setDeletingAllPruned(false);
    }
  };

  if (loading) {
    return (
      <div className="final-answer-library stage2-paper-history">
        <div className="library-header">
          <h2>Stage 2 Final Answer History</h2>
          <p>Loading completed Stage 2 papers from all sessions...</p>
        </div>
        <div className="library-loading">
          <span className="library-loading__icon" aria-hidden="true">⟳</span>
          <span className="library-loading__text">Loading...</span>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="final-answer-library stage2-paper-history">
        <div className="library-header">
          <h2>Stage 2 Final Answer History</h2>
        </div>
        <div className="error-message">
          <span>⚠</span>
          <p>{error}</p>
          <button onClick={loadPaperHistory} className="retry-button">
            Retry
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="final-answer-library stage2-paper-history">
      <div className="library-header">
        <h2>Stage 2 Final Answer History</h2>
        <p>Browse completed Stage 2 papers from all autonomous research sessions. Pruned papers are preserved here for user review but are excluded from model context.</p>
        <div className="library-stats">
          <span className="stat-badge">
            {papers.filter((paper) => !paper.is_pruned).length} Active {papers.filter((paper) => !paper.is_pruned).length === 1 ? 'Paper' : 'Papers'}
          </span>
          <span className="stat-badge stat-badge--pruned">
            {prunedPapers.length} Pruned {prunedPapers.length === 1 ? 'Paper' : 'Papers'}
          </span>
          <span className="stat-badge">
            {runGroups.length} {runGroups.length === 1 ? 'Research Run' : 'Research Runs'}
          </span>
          <span className="stat-badge">
            {runGroups.filter((runGroup) => runGroup.hasStage3Answer).length} Runs With Stage 3 Answer
          </span>
        </div>
      </div>

      {proofActionMessage && (
        <div className={`test-result-banner ${proofActionMessage.startsWith('Failed') ? 'test-result-banner--error' : 'test-result-banner--success'}`}>
          {proofActionMessage}
        </div>
      )}
      {proofCheckTarget && (
        <ProofCheckModeModal
          sourceTitle={proofCheckTarget.title || proofCheckTarget.paper_id}
          sourceType="paper"
          sourceId={proofCheckTarget.history_id}
          busy={proofCheckStarting}
          error={proofActionMessage.startsWith('Failed') ? proofActionMessage : ''}
          onClose={() => setProofCheckTarget(null)}
          onConfirm={startProofCheck}
        />
      )}

      <div className="library-controls">
        <input
          type="text"
          placeholder="Search by title, prompt, session, paper ID, or source brainstorm..."
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
          className="search-input"
        />
        {prunedPapers.length > 0 && (
          <div className="pruned-delete-control">
            {deleteAllPrunedConfirm ? (
              <div className="delete-confirm-inline">
                <span>Delete all pruned papers permanently?</span>
                <button
                  className="btn-delete-confirm"
                  onClick={handleDeleteAllPrunedConfirm}
                  disabled={deletingAllPruned}
                >
                  {deletingAllPruned ? 'Deleting...' : 'Yes'}
                </button>
                <button
                  className="btn-delete-cancel"
                  onClick={() => setDeleteAllPrunedConfirm(false)}
                  disabled={deletingAllPruned}
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                className="btn-delete-paper"
                onClick={() => setDeleteAllPrunedConfirm(true)}
                title="Permanently delete all pruned paper files"
              >
                Delete All Pruned Papers
              </button>
            )}
          </div>
        )}
      </div>

      <PaperBatchPruneControls
        visibleTargets={visibleEligibleTargets}
        selectedKeys={selectedPaperKeys}
        onSelectAllVisible={() => setSelectedPaperKeys(new Set(visibleEligibleTargets.map(paperTargetKey)))}
        onClear={() => {
          setSelectedPaperKeys(new Set());
          setBatchPruneMessage('');
        }}
        onPruneSelected={handleBatchPrune}
        pruning={batchPruning}
        message={batchPruneMessage}
      />

      {visibleRunGroups.length === 0 ? (
        <div className="fal-empty-state">
          <span className="empty-icon">📭</span>
          <h3>No Stage 2 history papers found</h3>
          <p>
            {searchTerm
              ? 'Try adjusting your search.'
              : 'Completed and pruned Stage 2 papers will appear here.'}
          </p>
        </div>
      ) : (
        <div className="run-history-groups">
          {visibleRunGroups.map((runGroup) => (
            <section key={runGroup.sessionId} className="run-history-group">
              <div className="run-history-group-header">
                <div className="run-history-group-heading">
                  <h3 className="run-history-group-title">{formatRunPromptPreview(runGroup.userPrompt)}</h3>
                  <p className="run-history-group-subtitle">
                    Research Run: {runGroup.displaySessionId}
                  </p>
                  {runGroup.createdAt && (
                    <p className="run-history-group-subtitle">
                      Started: {formatDate(runGroup.createdAt)}
                    </p>
                  )}
                </div>
                <div className="run-history-group-badges">
                  {runGroup.isCurrent && (
                    <span className="run-history-group-badge run-history-group-badge--current">
                      Current Run
                    </span>
                  )}
                  <span className="run-history-group-badge">
                    Stage 2 Papers: {runGroup.stage2PaperCount}
                  </span>
                  <span
                    className={`run-history-group-badge ${runGroup.hasStage3Answer ? 'run-history-group-badge--linked' : ''}`}
                  >
                    {runGroup.hasStage3Answer ? 'Stage 3 Final Answer Available' : 'No Stage 3 Final Answer Yet'}
                  </span>
                  {runGroup.brainstormCount !== null && runGroup.brainstormCount !== undefined && (
                    <span className="run-history-group-badge">
                      Brainstorms: {runGroup.brainstormCount}
                    </span>
                  )}
                </div>
              </div>

              <div className="run-history-group-body">
                <div className="paper-grid">
                  {runGroup.visibleStage2Papers.map((paper) => (
                    <div
                      key={paper.history_id}
                      className={`paper-card stage2-history-card ${paper.is_pruned ? 'stage2-history-card--pruned' : ''} ${expandedId === paper.history_id ? 'expanded' : ''}`}
                      onClick={() => handleCardClick(paper)}
                    >
                      <div className="paper-card-header">
                        <div className="stage2-history-card-identifiers">
                          {isPaperBatchPruneEligible(paper) && (
                            <label className="paper-selection-control" onClick={(event) => event.stopPropagation()}>
                              <input
                                type="checkbox"
                                checked={selectedPaperKeys.has(paperTargetKey(paper))}
                                onChange={(event) => togglePaperSelection(event, paper)}
                                aria-label={`Select ${paper.title || paper.paper_id} for batch pruning`}
                              />
                            </label>
                          )}
                          <span className="paper-card-id">{paper.paper_id}</span>
                          <span className="stage2-history-session-badge">
                            {paper.session_id === 'legacy' ? 'Legacy' : paper.session_id}
                          </span>
                          {paper.is_pruned && (
                            <span className="stage2-history-pruned-badge">Pruned Paper</span>
                          )}
                        </div>
                        <PaperProofMetrics
                          content={expandedContent?.history_id === paper.history_id ? expandedContent.content || '' : ''}
                          metrics={paper}
                        />
                      </div>

                      <div className="paper-card-title">
                        {paper.title}
                        {paper.critique_avg !== null && paper.critique_avg !== undefined && (
                          <span
                            className="stage2-history-critique-badge"
                            style={{ backgroundColor: getCritiqueColor(paper.critique_avg) }}
                            title={`Critique rating: ${paper.critique_avg}/10`}
                          >
                            ⭐ {paper.critique_avg}
                          </span>
                        )}
                      </div>

                      <div className="paper-card-abstract">
                        {truncateAbstract(paper.abstract)}
                      </div>

                      {paper.is_pruned && (
                        <div className="stage2-history-pruned-note">
                          {paper.pruned_note || 'The system decided autonomously that this paper hurt context cumulation.'}
                        </div>
                      )}

                      <div className="stage2-history-prompt">
                        <strong>Research Question:</strong> {formatRunPromptPreview(paper.user_prompt)}
                      </div>

                      <div className="paper-card-meta">
                        <span>Source: {paper.source_brainstorm_ids?.join(', ') || 'N/A'}</span>
                        <span>{formatDate(paper.created_at)}</span>
                      </div>

                      {paper.referenced_papers?.length > 0 && (
                        <div className="paper-references">
                          References: {paper.referenced_papers.join(', ')}
                        </div>
                      )}

                      {expandedId === paper.history_id && (
                        <>
                          <div className="paper-actions">
                            {!paper.is_pruned && (() => {
                              const proofCheckState = getSourceState('paper', paper.history_id, 'autonomous');
                              const proofCheckLabel = proofCheckState?.status === 'queued'
                                ? 'Queueing Proof Check...'
                                : proofCheckState?.status === 'running'
                                  ? `Proof Check Running${proofCheckState.candidateCount ? ` (${proofCheckState.candidateCount})` : '...'}`
                                  : 'Try to prove with Lean 4 theorem prover';
                              const proofCheckTitle = proofCheckState?.status === 'running'
                                ? 'A proof verification is already running for this paper.'
                                : manualCheckReason || 'Queue a manual proof check for this paper.';
                              return (
                                <>
                                  <button
                                    className="btn-download"
                                    onClick={(e) => handleProofCheck(e, paper)}
                                    disabled={!manualCheckEnabled || isProofRunBusy(proofCheckState)}
                                    title={proofCheckTitle}
                                  >
                                    {proofCheckLabel}
                                  </button>
                                  <ProofRunStatusControls
                                    run={proofCheckState}
                                    sourceLabel={paper.title || paper.paper_id}
                                    onStop={stopProofRun}
                                  />
                                </>
                              );
                            })()}

                            <button
                              className="btn-download"
                              onClick={(e) => handleDownloadPDF(e, paper)}
                              disabled={generatingPdfId === paper.history_id || !expandedContent || !pdfDownloadAvailable}
                              title={pdfDownloadAvailable ? 'Download as PDF' : PDF_UNAVAILABLE_MESSAGE}
                            >
                              {generatingPdfId === paper.history_id ? 'Preparing PDF...' : 'Download PDF'}
                            </button>

                            <button
                              className="btn-download"
                              onClick={(e) => handleDownloadRaw(e, paper)}
                              disabled={!expandedContent}
                              title="Download as raw text"
                            >
                              Download Raw
                            </button>

                            {!paper.is_pruned && (
                              <button
                                className="btn-critique"
                                onClick={(e) => handleOpenCritique(e, paper)}
                                title="Ask validator to critique this paper"
                                style={{
                                  background: 'linear-gradient(135deg, #1eff1c 0%, #0fcc0d 100%)',
                                  border: 'none',
                                  color: '#0b2e0b',
                                  padding: '0.35rem 0.7rem',
                                  borderRadius: '4px',
                                  cursor: 'pointer',
                                  fontWeight: '500',
                                  fontSize: '0.75rem',
                                }}
                              >
                                ⭐ Critique
                              </button>
                            )}

                            {!paper.is_pruned && (deleteConfirmId === paper.history_id ? (
                              <div className="delete-confirm-inline" onClick={(e) => e.stopPropagation()}>
                                <span>Prune this paper from model context?</span>
                                <button
                                  className="btn-delete-confirm"
                                  onClick={() => handleDeleteConfirm(paper)}
                                  disabled={deletingId === paper.history_id}
                                >
                                  {deletingId === paper.history_id ? 'Deleting...' : 'Yes'}
                                </button>
                                <button
                                  className="btn-delete-cancel"
                                  onClick={handleDeleteCancel}
                                  disabled={deletingId === paper.history_id}
                                >
                                  Cancel
                                </button>
                              </div>
                            ) : (
                              <button
                                className="btn-delete-paper"
                                onClick={(e) => handleDeleteClick(e, paper)}
                                title="Prune this paper from future model context"
                              >
                                Prune
                              </button>
                            ))}
                          </div>

                          <div className="paper-full-content">
                            {loadingContentId === paper.history_id ? (
                              <div className="loading">Loading content...</div>
                            ) : expandedContent && expandedContent.history_id === paper.history_id ? (
                              <div className="paper-section">
                                <h4>Paper Content</h4>
                                <PaperProofViewer
                                  documentId={`paper:${paper.session_id}:${paper.paper_id}`}
                                  translationTitle={expandedContent.title || paper.title || ''}
                                  // Placeholders (load failure, no content) are never sent for translation.
                                  translationEnabled={Boolean(expandedContent.content) && !expandedContent.loadFailed}
                                  translateAllModes={['autonomous']}
                                  prefixContent={expandedContent.outline ? `${expandedContent.outline}\n\n${'='.repeat(80)}\n\n` : ''}
                                  content={expandedContent.content || 'No content available'}
                                  metrics={{ ...paper, ...expandedContent }}
                                  className="paper-content-renderer"
                                  onTranslationView={reportView}
                                />
                              </div>
                            ) : (
                              <div className="loading">Loading content...</div>
                            )}
                          </div>
                        </>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            </section>
          ))}
        </div>
      )}

      <div className="library-footer">
        <button onClick={loadPaperHistory} className="refresh-button">
          Refresh History
        </button>
      </div>

      <PaperCritiqueModal
        isOpen={critiqueModalOpen}
        onClose={() => {
          setCritiqueModalOpen(false);
          setCritiquePaper(null);
        }}
        paperType="autonomous_paper"
        paperId={critiquePaper?.paper_id}
        paperTitle={critiquePaper?.title}
        onGenerateCritique={async (customPrompt, validatorConfig) => {
          const result = await autonomousAPI.generateHistoryPaperCritique(
            critiquePaper?.session_id,
            critiquePaper?.paper_id,
            customPrompt,
            validatorConfig
          );
          await loadPaperHistory();
          if (onCurrentSessionDataChanged) {
            await onCurrentSessionDataChanged();
          }
          return result;
        }}
        onGetCritiques={() =>
          autonomousAPI.getHistoryPaperCritiques(
            critiquePaper?.session_id,
            critiquePaper?.paper_id
          )
        }
      />
    </div>
  );
}
