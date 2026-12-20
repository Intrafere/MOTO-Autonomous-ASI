/**
 * Earlier 24/7 Director episodes in the Stage tabs.
 *
 * Each Director episode runs in its own Autonomous session, and a new episode retires
 * the previous one. Its brainstorms, papers, and proofs are kept: this section lists
 * them under the current session's items, grouped by episode and labeled with the
 * session they came from. Each episode is rendered with the same component the
 * current episode uses (BrainstormList, PaperLibrary, MathematicalProofs), bound to
 * that episode's session, so every action works on it as it does today.
 */
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import BrainstormList from './BrainstormList';
import PaperLibrary from './PaperLibrary';
import MathematicalProofs from './MathematicalProofs';
import { autonomousAPI } from '../../services/api';
import { websocket } from '../../services/websocket';
import { splitSessionSourceId } from '../../hooks/useProofCheckRuntime';
import { makeSessionScopedAutonomousApi } from '../../utils/sessionScopedApi';
import './AutonomousResearch.css';

const KIND_LABELS = {
  brainstorms: 'brainstorms',
  papers: 'papers',
  proofs: 'verified proofs',
};

// Events after which an earlier episode's stored proofs, or the proof appendices of
// its brainstorms and papers, may have changed.
export const EPISODE_REFRESH_EVENTS = [
  'proof_verified',
  'novel_proof_discovered',
  'known_proof_verified',
  'proof_registration_duplicate',
  'proof_dependency_added',
  'proof_check_complete',
  'proof_pruning_applied',
  'proof_prune_applied',
];

// Earlier-episode reloads triggered by events wait this long, so a burst of events
// from one proof check reloads each episode once.
export const EPISODE_REFRESH_DEBOUNCE_MS = 1500;

function episodeItems(entry, kind) {
  return Array.isArray(entry?.[kind]) ? entry[kind] : [];
}

/**
 * The Autonomous session an event names: its `session_id`, else the session part
 * of a `{session_id}:{item_id}` source. '' when it names none.
 */
export function proofEventSessionId(data) {
  const sessionId = String(data?.session_id || '');
  if (sessionId) return sessionId;
  return splitSessionSourceId(data?.source_id)?.sessionId || '';
}

/**
 * The earlier session a proof selection belongs to, or '' for the active session.
 *
 * Proof IDs restart in every session, so a selection naming a session that is not
 * the active one must never select a proof in the current view. When the active
 * session cannot be read, the named session is kept rather than guessed current.
 */
export async function earlierSessionOfSelection(sessionId, api = autonomousAPI) {
  const named = String(sessionId || '');
  if (!named) return '';
  if (typeof api?.getCurrentSession !== 'function') return named;
  try {
    const session = await api.getCurrentSession();
    const active = session?.is_active && session?.session_id ? String(session.session_id) : '';
    return named === active ? '' : named;
  } catch {
    return named;
  }
}

export default function DirectorEpisodeHistory({
  kind,
  api = autonomousAPI,
  episode,
  capabilities,
  latestDependencyEvent = null,
  selectedProofId = null,
  selectedProofSessionId = '',
}) {
  const [episodes, setEpisodes] = useState([]);
  // Groups start collapsed, so an episode's components mount (and load) only when
  // opened; opening one shows everything the current episode's view does.
  const [expanded, setExpanded] = useState({});
  // Per-session reload counters passed to that episode's components.
  const [sessionRefreshTokens, setSessionRefreshTokens] = useState({});
  const requestRef = useRef(0);
  const episodesRef = useRef([]);
  const pendingSessionsRef = useRef(new Set());
  const debounceRef = useRef(null);

  const load = useCallback(async () => {
    if (!api?.getDirectorEpisodes) return;
    const request = ++requestRef.current;
    try {
      const result = await api.getDirectorEpisodes();
      if (request !== requestRef.current) return;
      const next = Array.isArray(result?.episodes) ? result.episodes : [];
      episodesRef.current = next;
      setEpisodes(next);
    } catch {
      // The Director is unavailable (hosted mode) or not running a goal: nothing to show.
      if (request !== requestRef.current) return;
      episodesRef.current = [];
      setEpisodes([]);
    }
  }, [api]);

  useEffect(() => {
    load();
  }, [load, episode]);

  // Reload only for events naming one of these earlier sessions, debounced.
  useEffect(() => {
    const flush = () => {
      debounceRef.current = null;
      const sessions = [...pendingSessionsRef.current];
      pendingSessionsRef.current = new Set();
      if (!sessions.length) return;
      load();
      setSessionRefreshTokens((prev) => {
        const next = { ...prev };
        sessions.forEach((sessionId) => { next[sessionId] = (next[sessionId] || 0) + 1; });
        return next;
      });
    };
    const handleEvent = (data = {}) => {
      const sessionId = proofEventSessionId(data);
      if (!sessionId) return;
      if (!episodesRef.current.some((entry) => entry.session_id === sessionId)) return;
      pendingSessionsRef.current.add(sessionId);
      if (debounceRef.current === null) {
        debounceRef.current = setTimeout(flush, EPISODE_REFRESH_DEBOUNCE_MS);
      }
    };
    const unsubscribers = EPISODE_REFRESH_EVENTS.map((name) => websocket.on(name, handleEvent));
    return () => {
      unsubscribers.forEach((unsubscribe) => unsubscribe?.());
      if (debounceRef.current !== null) {
        clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
      pendingSessionsRef.current = new Set();
    };
  }, [load]);

  // A proof selected in an earlier session opens that episode's group.
  useEffect(() => {
    if (kind !== 'proofs' || !selectedProofId || !selectedProofSessionId) return;
    setExpanded((prev) => (prev[selectedProofSessionId] ? prev : { ...prev, [selectedProofSessionId]: true }));
  }, [kind, selectedProofId, selectedProofSessionId]);

  // One session-bound API per session. Its list loaders read the latest listing, so
  // a reload refreshes them without changing the API identity the components key on.
  const sessionKey = episodes.map((entry) => entry.session_id).join('\u0000');
  const sessionApis = useMemo(() => {
    const apis = {};
    sessionKey.split('\u0000').filter(Boolean).forEach((sessionId) => {
      const current = () => episodesRef.current.find((entry) => entry.session_id === sessionId);
      apis[sessionId] = makeSessionScopedAutonomousApi(api, sessionId, {
        getBrainstorms: () => ({ brainstorms: episodeItems(current(), 'brainstorms') }),
        getPapers: () => ({ papers: episodeItems(current(), 'papers') }),
      });
    });
    return apis;
  }, [api, sessionKey]);

  if (!episodes.length) return null;
  const label = KIND_LABELS[kind] || KIND_LABELS.brainstorms;

  return (
    <section className="director-episode-history" aria-label="Earlier Director episodes">
      <h3 className="director-episode-history-title">Earlier Director episodes</h3>
      <p className="director-episode-history-subtitle">
        Each Director episode runs in its own session. These {label} came from earlier
        episodes; they are kept, the Director can still read them, and everything you can
        do here for the current episode also works on them.
      </p>
      {[...episodes].reverse().map((entry) => {
        const sessionId = entry.session_id;
        const sessionApi = sessionApis[sessionId];
        if (!sessionId || !sessionApi) return null;
        const count = episodeItems(entry, kind).length;
        const isCollapsed = !expanded[sessionId];
        return (
          <div key={sessionId} className="director-episode-group">
            <button
              type="button"
              className="director-episode-group-header"
              aria-expanded={!isCollapsed}
              onClick={() => setExpanded((prev) => ({ ...prev, [sessionId]: isCollapsed }))}
            >
              <span className="director-episode-group-label">
                Episode {entry.episode} · {count} {label}
              </span>
              <span className="director-episode-group-session">Session: {sessionId}</span>
            </button>
            {!isCollapsed && (
              <div className="director-episode-group-body">
                {entry.sub_goal && (
                  <div className="director-episode-note">Episode focus: {entry.sub_goal}</div>
                )}
                {kind === 'brainstorms' && (
                  <BrainstormList
                    brainstorms={episodeItems(entry, 'brainstorms')}
                    onRefresh={load}
                    api={sessionApi}
                    sessionId={sessionId}
                  />
                )}
                {kind === 'papers' && (
                  <PaperLibrary
                    papers={episodeItems(entry, 'papers')}
                    onRefresh={load}
                    archivedCount={episodeItems(entry, 'pruned_papers').length}
                    capabilities={capabilities}
                    api={sessionApi}
                    sessionId={sessionId}
                  />
                )}
                {kind === 'proofs' && (
                  <MathematicalProofs
                    api={sessionApi}
                    sessionId={sessionId}
                    proofScope="autonomous"
                    refreshToken={sessionRefreshTokens[sessionId] || 0}
                    selectedProofId={selectedProofSessionId === sessionId ? selectedProofId : null}
                    latestDependencyEvent={latestDependencyEvent}
                    title={`Episode ${entry.episode} proofs`}
                    description={`Verified proofs from session ${sessionId}.`}
                  />
                )}
              </div>
            )}
          </div>
        );
      })}
    </section>
  );
}
