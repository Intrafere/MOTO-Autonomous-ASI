/**
 * BrainstormList - Displays list of all brainstorm topics with rendered content.
 * Now uses LatexRenderer for proper mathematical notation display.
 */
import React, { useState, useEffect, useMemo, useRef } from 'react';
import './AutonomousResearch.css';
import { websocket } from '../../services/websocket';
import LatexRenderer from '../LatexRenderer';
import ProofCheckModeModal from './ProofCheckModeModal';
import ProofRunStatusControls from './ProofRunStatusControls';
import TranslationLanguageSwitch from '../translation/TranslationLanguageSwitch';
import TranslationPendingNotice from '../translation/TranslationPendingNotice';
import { isProofRunBusy, useProofCheckRuntime } from '../../hooks/useProofCheckRuntime';
import useTranslatedDocuments from '../../hooks/useTranslatedDocuments';
import { prependDisclaimer } from '../../utils/disclaimerHelper';
import { downloadRawText } from '../../utils/downloadHelpers';
import { viewedDownload } from '../../utils/translatedDownloads';

const EMPTY_BRAINSTORM_TEXT = 'No content yet...';
const BRAINSTORM_LOAD_ERROR_TEXT = 'Error loading brainstorm';
const NO_TRANSLATION_DOCUMENTS = [];

// An earlier Director episode's session id qualifies every identity that names a
// topic, because each session numbers its topics from the start.
const sessionTopicId = (sessionId, topicId) => (sessionId ? `${sessionId}:${topicId}` : topicId);

const isEventForTopic = (data, sessionId, topicId) => {
  if (!sessionId) return data.topic_id === topicId;
  return data.topic_id === topicId && data.session_id === sessionId;
};

const isProofEventForTopic = (data, sessionId, topicId) => {
  if (data.source_type !== 'brainstorm') return false;
  if (!sessionId) return data.source_id === topicId;
  return data.source_id === sessionTopicId(sessionId, topicId)
    || (data.source_id === topicId && data.session_id === sessionId);
};

const BrainstormList = ({ brainstorms, onRefresh, api, sessionId = '' }) => {
  const [expandedId, setExpandedId] = useState(null);
  const [fileContent, setFileContent] = useState('');
  const [loading, setLoading] = useState(false);
  const [deleteConfirm, setDeleteConfirm] = useState(null);
  const [deleting, setDeleting] = useState(false);
  const [autoRefresh] = useState(true);
  const [showLatex, setShowLatex] = useState(true);
  const contentGenerationRef = useRef(0);
  const [proofActionMessage, setProofActionMessage] = useState('');
  const [proofCheckTarget, setProofCheckTarget] = useState(null);
  const [proofCheckStarting, setProofCheckStarting] = useState(false);
  const {
    getSourceState,
    manualCheckEnabled,
    manualCheckReason,
    queueManualProofCheck,
    stopProofRun,
  } = useProofCheckRuntime();

  // Depend on the endpoint, not a wrapper object recreated by parent renders.
  // Resetting this effect unmounts the reader and collapses its scroll geometry.
  const getBrainstorm = api.getBrainstorm;

  // One request owner for initial loads, polling, and live events. Only the
  // newest request in the current document generation may publish a result.
  useEffect(() => {
    const generation = ++contentGenerationRef.current;
    if (!expandedId) return;
    let requestSequence = 0;
    let active = true;
    let hasContent = false;
    setFileContent('');
    setLoading(true);

    const refreshContent = async () => {
      const sequence = ++requestSequence;
      const isCurrent = () => active
        && generation === contentGenerationRef.current
        && sequence === requestSequence;
      try {
        const data = await getBrainstorm(expandedId);
        if (!isCurrent()) return;
        hasContent = true;
        setFileContent(data.content || EMPTY_BRAINSTORM_TEXT);
      } catch (error) {
        if (!isCurrent()) return;
        console.error('Failed to load brainstorm content:', error);
        if (!hasContent) setFileContent(BRAINSTORM_LOAD_ERROR_TEXT);
      } finally {
        if (isCurrent()) setLoading(false);
      }
    };

    refreshContent();
    const interval = autoRefresh ? setInterval(refreshContent, 5000) : null;
    const unsubscribeSubmission = websocket.on('brainstorm_submission_accepted', (data) => {
      if (isEventForTopic(data, sessionId, expandedId)) refreshContent();
    });
    const unsubscribeNovelProof = websocket.on('novel_proof_discovered', (data) => {
      if (isProofEventForTopic(data, sessionId, expandedId)) refreshContent();
    });
    return () => {
      active = false;
      clearInterval(interval);
      unsubscribeSubmission();
      unsubscribeNovelProof();
    };
  }, [expandedId, autoRefresh, getBrainstorm, sessionId]);

  const expandedTitle = expandedId
    ? (brainstorms?.find((brainstorm) => brainstorm.topic_id === expandedId)?.topic_prompt || expandedId)
    : '';
  const translationKey = expandedId ? `brainstorm:${sessionId || 'current'}:${expandedId}` : '';
  const translationDocuments = useMemo(() => {
    if (
      !translationKey
      || loading
      || !fileContent
      || fileContent === EMPTY_BRAINSTORM_TEXT
      || fileContent === BRAINSTORM_LOAD_ERROR_TEXT
    ) {
      return NO_TRANSLATION_DOCUMENTS;
    }
    return [{
      docKey: translationKey,
      kind: 'brainstorm',
      title: expandedTitle,
      profile: 'document',
      parts: { content: fileContent },
    }];
  }, [expandedTitle, fileContent, loading, translationKey]);
  const translation = useTranslatedDocuments(translationDocuments);
  // This brainstorm's own language choice, kept even while its text is still loading.
  const brainstormTranslation = translationKey ? translation.forKey(translationKey) : translation;
  const translationEntry = translationKey ? translation.byKey[translationKey] : null;
  const translatedContent = translationEntry?.status === 'complete' && typeof translationEntry.parts?.content === 'string'
    ? translationEntry.parts.content
    : null;
  const displayedContent = translatedContent ?? fileContent;
  const rendererTopicId = sessionTopicId(sessionId, expandedId);
  const rendererDocumentId = translatedContent !== null
    ? `brainstorm:${rendererTopicId}:lang:${translation.language}`
    : `brainstorm:${rendererTopicId}`;

  const handleCardClick = (topicId) => {
    // Invalidate synchronously, before React runs the prior effect's cleanup.
    contentGenerationRef.current += 1;
    setFileContent('');
    setLoading(expandedId !== topicId);
    setExpandedId(expandedId === topicId ? null : topicId);
  };

  const handleDeleteClick = (e, topicId) => {
    e.stopPropagation();
    setDeleteConfirm(topicId);
  };

  const handleDeleteConfirm = async (topicId) => {
    setDeleting(true);
    try {
      await api.deleteBrainstorm(topicId);
      setDeleteConfirm(null);
      onRefresh();
    } catch (error) {
      console.error('Failed to delete brainstorm:', error);
      alert(`Failed to delete brainstorm: ${error.message}`);
    } finally {
      setDeleting(false);
    }
  };

  const handleDeleteCancel = (e) => {
    e.stopPropagation();
    setDeleteConfirm(null);
  };

  // Saves the language shown: the translation once it is complete, otherwise the original.
  const handleDownload = (e, brainstorm) => {
    e.stopPropagation();
    if (!fileContent) return;

    const shownTranslation = translatedContent !== null
      ? { source: fileContent, language: translation.language, content: translatedContent }
      : null;
    const download = viewedDownload(shownTranslation, fileContent, `${sessionId ? `${sessionId}_` : ''}${brainstorm.topic_id}_brainstorm`);
    downloadRawText(download.content, download.filename, null, 'brainstorm');
  };

  const handleProofCheck = (e, brainstorm) => {
    e.stopPropagation();
    setProofActionMessage('');
    setProofCheckTarget(brainstorm);
  };

  const startProofCheck = async (runMode, runOptions = {}) => {
    const brainstorm = proofCheckTarget;
    if (!brainstorm) return;
    try {
      setProofCheckStarting(true);
      await queueManualProofCheck({
        sourceType: 'brainstorm',
        sourceId: sessionTopicId(sessionId, brainstorm.topic_id),
        scope: 'autonomous',
        runMode,
        ...runOptions,
      });
      setProofActionMessage(`Queued ${runMode === 'loop_with_pruning' ? 'continuous' : 'one-round'} proof check for brainstorm ${brainstorm.topic_id}.`);
      setProofCheckTarget(null);
    } catch (error) {
      setProofActionMessage(`Failed to queue proof check: ${error.message}`);
    } finally {
      setProofCheckStarting(false);
    }
  };

  const formatDate = (dateStr) => {
    if (!dateStr) return 'N/A';
    return new Date(dateStr).toLocaleString();
  };

  if (!brainstorms || brainstorms.length === 0) {
    return (
      <div className="brainstorm-list">
        <div className="brainstorm-list-header">
          <h3>Brainstorm Topics</h3>
          <button onClick={onRefresh} className="btn-refresh">
            Refresh
          </button>
        </div>
        <div className="brainstorm-list-warning">
          (WARNING: Any given brainstorm idea may be pruned/deleted if the AI deems it to hurt the collective database quality)
        </div>
        <div className="auto-empty-state">
          No brainstorm topics yet. Start autonomous research to create brainstorms.
        </div>
      </div>
    );
  }

  return (
    <div className="brainstorm-list">
      <div className="brainstorm-list-header">
        <h3>Brainstorm Topics ({brainstorms.length})</h3>
        <button onClick={onRefresh} className="btn-refresh">
          Refresh
        </button>
      </div>
      <div className="brainstorm-list-warning">
        (WARNING: Any given brainstorm idea may be pruned/deleted if the AI deems it to hurt the collective database quality. These brainstorms are the real powerhouse behind the ASI creativity! The brainstorms themselves often contain many great ideas that get turned into the stage 2 papers.)
      </div>

      {proofActionMessage && (
        <div className={`test-result-banner ${proofActionMessage.startsWith('Failed') ? 'test-result-banner--error' : 'test-result-banner--success'}`}>
          {proofActionMessage}
        </div>
      )}
      {proofCheckTarget && (
        <ProofCheckModeModal
          sourceTitle={proofCheckTarget.topic_prompt || proofCheckTarget.topic_id}
          sourceType="brainstorm"
          sourceId={sessionTopicId(sessionId, proofCheckTarget.topic_id)}
          busy={proofCheckStarting}
          error={proofActionMessage.startsWith('Failed') ? proofActionMessage : ''}
          onClose={() => setProofCheckTarget(null)}
          onConfirm={startProofCheck}
        />
      )}

      {brainstorms.map((brainstorm) => (
        <div
          key={brainstorm.topic_id}
          className={`brainstorm-card ${expandedId === brainstorm.topic_id ? 'expanded' : ''}`}
        >
          <div 
            className="brainstorm-card-clickable"
            onClick={() => handleCardClick(brainstorm.topic_id)}
          >
            <div className="brainstorm-card-header">
              <span className="brainstorm-card-id">{brainstorm.topic_id}</span>
              <span className={`brainstorm-status ${brainstorm.status === 'complete' ? 'complete' : 'in-progress'}`}>
                {brainstorm.status === 'complete' ? '✓ Complete' : '↻ In Progress'}
              </span>
            </div>

            <div className="brainstorm-card-prompt">
              {brainstorm.topic_prompt}
            </div>

            <div className="brainstorm-card-meta">
              <span>{brainstorm.submission_count} submissions</span>
              <span>{brainstorm.papers_generated?.length || 0}/3 papers</span>
              <span>Last: {formatDate(brainstorm.last_activity)}</span>
            </div>

            {deleteConfirm === brainstorm.topic_id ? (
              <div className="delete-confirm" onClick={(e) => e.stopPropagation()}>
                <p>Delete this brainstorm?{brainstorm.papers_generated?.length > 0 ? ` Its ${brainstorm.papers_generated.length} paper(s) stay in the library.` : ''}</p>
                <div className="delete-confirm-buttons">
                  <button 
                    className="btn-delete-confirm" 
                    onClick={() => handleDeleteConfirm(brainstorm.topic_id)}
                    disabled={deleting}
                  >
                    {deleting ? 'Deleting...' : 'Delete'}
                  </button>
                  <button 
                    className="btn-delete-cancel" 
                    onClick={handleDeleteCancel}
                    disabled={deleting}
                  >
                    Cancel
                  </button>
                </div>
              </div>
            ) : (
              <>
                {(() => {
                  const proofCheckState = getSourceState('brainstorm', sessionTopicId(sessionId, brainstorm.topic_id), 'autonomous');
                  const proofCheckLabel = proofCheckState?.status === 'queued'
                    ? 'Queueing Proof Check...'
                    : proofCheckState?.status === 'running'
                      ? `Proof Check Running${proofCheckState.candidateCount ? ` (${proofCheckState.candidateCount})` : '...'}`
                      : 'Try to prove with Lean 4 theorem prover';
                  return (
                    <>
                      <button
                        className="btn-download-small"
                        onClick={(e) => handleProofCheck(e, brainstorm)}
                        disabled={!manualCheckEnabled || isProofRunBusy(proofCheckState)}
                        title={proofCheckState?.status === 'running'
                          ? 'A proof verification is already running for this brainstorm.'
                          : manualCheckReason || 'Queue a manual proof check for this brainstorm.'}
                      >
                        {proofCheckLabel}
                      </button>
                      <ProofRunStatusControls
                        run={proofCheckState}
                        sourceLabel={brainstorm.topic_prompt || brainstorm.topic_id}
                        onStop={stopProofRun}
                      />
                    </>
                  );
                })()}

                <button 
                  className="btn-delete-brainstorm"
                  onClick={(e) => handleDeleteClick(e, brainstorm.topic_id)}
                  title="Delete this brainstorm (its papers stay in the library)"
                >
                  Delete
                </button>
              </>
            )}
          </div>

          {expandedId === brainstorm.topic_id && (
            <div className="brainstorm-submissions-container">
              {loading ? (
                <div className="loading">Loading...</div>
              ) : (
                <div className="file-content">
                  <div className="submissions-list-header">
                    <h4>Database Content</h4>
                    <div className="brainstorm-content-controls">
                      <label className="toggle-label" onClick={(e) => e.stopPropagation()}>
                        <input
                          type="checkbox"
                          checked={showLatex}
                          onChange={(e) => setShowLatex(e.target.checked)}
                        />
                        LaTeX Rendering
                      </label>
                      <TranslationLanguageSwitch translation={brainstormTranslation} />
                      <button
                        className="btn-download-small"
                        onClick={(e) => handleDownload(e, brainstorm)}
                        title="Download brainstorm content"
                      >
                        Download
                      </button>
                    </div>
                  </div>
                  <TranslationPendingNotice translation={brainstormTranslation} />
                  <div className="brainstorm-content-viewer" onClick={(e) => e.stopPropagation()}>
                    <LatexRenderer
                      documentId={rendererDocumentId}
                      content={prependDisclaimer(displayedContent, 'brainstorm')}
                      className="brainstorm-latex-renderer"
                      showToggle={false}
                      showLatex={showLatex}
                    />
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      ))}
    </div>
  );
};

export default BrainstormList;
