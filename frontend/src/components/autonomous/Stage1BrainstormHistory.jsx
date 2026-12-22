/**
 * Stage 1 brainstorms from every Autonomous session, grouped per research run.
 *
 * Each run is rendered with the same BrainstormList the live Stage 1 tab uses, bound
 * to that run's session, so viewing, deleting, translating, and the Lean 4 proof check
 * work exactly as they do there. The current run keeps plain topic IDs (an empty
 * session), so its proof-check runs match the live Stage 1 tab's.
 */
import React, { useCallback, useEffect, useMemo, useState } from 'react';
import BrainstormList from './BrainstormList';
import { autonomousAPI } from '../../services/api';
import { buildResearchRunGroups, formatRunPromptPreview } from '../../utils/researchRunHistory';
import { makeSessionScopedAutonomousApi } from '../../utils/sessionScopedApi';
import './FinalAnswerLibrary.css';
import './AutonomousResearch.css';
import './Stage2PaperHistory.css';

function formatDate(dateStr) {
  if (!dateStr) return 'N/A';
  return new Date(dateStr).toLocaleString();
}

function matchesSearch(brainstorm, searchLower) {
  return [
    brainstorm.topic_prompt,
    brainstorm.user_prompt,
    brainstorm.session_id,
    brainstorm.topic_id,
  ].some((value) => String(value || '').toLowerCase().includes(searchLower));
}

/** The session id BrainstormList is bound to: empty for the current run. */
export function brainstormListSessionId(runGroup) {
  return runGroup.isCurrent ? '' : runGroup.sessionId;
}

export default function Stage1BrainstormHistory({ onCurrentSessionDataChanged, api = autonomousAPI }) {
  const [brainstorms, setBrainstorms] = useState([]);
  const [sessionsResponse, setSessionsResponse] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [searchTerm, setSearchTerm] = useState('');

  const loadBrainstormHistory = useCallback(async () => {
    try {
      setError(null);
      const [historyResult, sessionsResult] = await Promise.allSettled([
        api.getBrainstormHistory(),
        api.getSessions(),
      ]);

      if (historyResult.status !== 'fulfilled') {
        throw historyResult.reason;
      }
      setBrainstorms(historyResult.value.brainstorms || []);

      if (sessionsResult.status === 'fulfilled') {
        setSessionsResponse(sessionsResult.value);
      } else {
        setSessionsResponse(null);
        console.warn('Stage 1 history: failed to load sessions metadata', sessionsResult.reason);
      }
    } catch (err) {
      setError(`Error loading Stage 1 history: ${err.message}`);
      console.error('Failed to load Stage 1 brainstorm history:', err);
    } finally {
      setLoading(false);
    }
  }, [api]);

  useEffect(() => {
    loadBrainstormHistory();
  }, [loadBrainstormHistory]);

  const runGroups = useMemo(() => (
    buildResearchRunGroups({ sessionsResponse, stage1Brainstorms: brainstorms })
  ), [sessionsResponse, brainstorms]);

  const visibleRunGroups = useMemo(() => {
    const searchLower = searchTerm.trim().toLowerCase();
    return runGroups
      .map((runGroup) => ({
        ...runGroup,
        visibleStage1Brainstorms: searchLower
          ? runGroup.stage1Brainstorms.filter((brainstorm) => matchesSearch(brainstorm, searchLower))
          : runGroup.stage1Brainstorms,
      }))
      .filter((runGroup) => runGroup.visibleStage1Brainstorms.length > 0);
  }, [runGroups, searchTerm]);

  // One session-bound API per run, kept stable across reloads so BrainstormList
  // keeps its open reader; the lists themselves refresh through props.
  const sessionKey = runGroups.map(brainstormListSessionId).join('\u0000');
  const sessionApis = useMemo(() => Object.fromEntries(
    sessionKey.split('\u0000').map((sessionId) => [
      sessionId,
      makeSessionScopedAutonomousApi(api, sessionId),
    ]),
  ), [api, sessionKey]);

  // Like Stage 2 history, a change also refreshes the live session's views: the
  // current run cannot be told apart when session metadata failed to load.
  const refreshHistory = useCallback(async () => {
    await loadBrainstormHistory();
    await onCurrentSessionDataChanged?.();
  }, [loadBrainstormHistory, onCurrentSessionDataChanged]);

  if (loading) {
    return (
      <div className="final-answer-library stage2-paper-history">
        <div className="library-header">
          <h2>Stage 1 Brainstorm History</h2>
          <p>Loading Stage 1 brainstorms from all sessions...</p>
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
          <h2>Stage 1 Brainstorm History</h2>
        </div>
        <div className="error-message">
          <span>⚠</span>
          <p>{error}</p>
          <button onClick={loadBrainstormHistory} className="retry-button">
            Retry
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="final-answer-library stage2-paper-history">
      <div className="library-header">
        <h2>Stage 1 Brainstorm History</h2>
        <p>Browse Stage 1 brainstorms from all autonomous research sessions and try to prove their ideas with Lean 4.</p>
        <div className="library-stats">
          <span className="stat-badge">
            {brainstorms.length} {brainstorms.length === 1 ? 'Brainstorm' : 'Brainstorms'}
          </span>
          <span className="stat-badge">
            {runGroups.length} {runGroups.length === 1 ? 'Research Run' : 'Research Runs'}
          </span>
        </div>
      </div>

      <div className="library-controls">
        <input
          type="text"
          placeholder="Search by topic, prompt, session, or topic ID..."
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
          className="search-input"
        />
      </div>

      {visibleRunGroups.length === 0 ? (
        <div className="fal-empty-state">
          <span className="empty-icon">📭</span>
          <h3>No Stage 1 history brainstorms found</h3>
          <p>
            {searchTerm
              ? 'Try adjusting your search.'
              : 'Brainstorms from autonomous research sessions will appear here.'}
          </p>
        </div>
      ) : (
        <div className="run-history-groups">
          {visibleRunGroups.map((runGroup) => {
            const listSessionId = brainstormListSessionId(runGroup);
            return (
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
                      Brainstorms: {runGroup.stage1BrainstormCount}
                    </span>
                    {runGroup.sessionPaperCount !== null && runGroup.sessionPaperCount !== undefined && (
                      <span className="run-history-group-badge">
                        Stage 2 Papers: {runGroup.sessionPaperCount}
                      </span>
                    )}
                  </div>
                </div>

                <div className="run-history-group-body">
                  <BrainstormList
                    brainstorms={runGroup.visibleStage1Brainstorms}
                    onRefresh={refreshHistory}
                    api={sessionApis[listSessionId]}
                    sessionId={listSessionId}
                  />
                </div>
              </section>
            );
          })}
        </div>
      )}

      <div className="library-footer">
        <button onClick={loadBrainstormHistory} className="refresh-button">
          Refresh History
        </button>
      </div>
    </div>
  );
}
