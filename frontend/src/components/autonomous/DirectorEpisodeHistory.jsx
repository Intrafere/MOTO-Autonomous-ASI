/**
 * Earlier 24/7 Director episodes in the Stage tabs.
 *
 * Each Director episode runs in its own Autonomous session, and a new episode retires
 * the previous one. Its brainstorms, papers, and proofs are not deleted: this section
 * lists them under the current session's items, grouped by episode and labeled with
 * the session they came from. Everything here is read-only.
 */
import React, { useCallback, useEffect, useRef, useState } from 'react';
import LatexRenderer from '../LatexRenderer';
import { prependDisclaimer } from '../../utils/disclaimerHelper';
import './AutonomousResearch.css';

const KIND_LABELS = {
  brainstorms: { plural: 'brainstorms', empty: 'No brainstorms in this episode.' },
  papers: { plural: 'papers', empty: 'No completed papers in this episode.' },
  proofs: { plural: 'verified proofs', empty: 'No verified proofs in this episode.' },
};

function itemKey(kind, item) {
  if (kind === 'brainstorms') return item.topic_id;
  if (kind === 'papers') return item.paper_id;
  return item.proof_id;
}

function itemTitle(kind, item) {
  if (kind === 'brainstorms') return item.topic_prompt || item.topic_id;
  if (kind === 'papers') return item.title || item.paper_id;
  return item.theorem_name || item.theorem_statement || item.proof_id;
}

function itemMeta(kind, item) {
  if (kind === 'brainstorms') {
    return `${item.topic_id} · ${item.status} · ${item.submission_count || 0} accepted ideas`;
  }
  if (kind === 'papers') {
    return `${item.paper_id} · ${item.total_word_count || item.word_count || 0} words`;
  }
  return `${item.proof_id} · ${item.novelty_tier || 'unrated'}`;
}

function EpisodeItem({ kind, item, sessionId, api }) {
  const [open, setOpen] = useState(false);
  const [detail, setDetail] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const toggle = async () => {
    const next = !open;
    setOpen(next);
    if (!next || detail || loading) return;
    setLoading(true);
    setError('');
    try {
      if (kind === 'brainstorms') {
        setDetail(await api.getDirectorEpisodeBrainstorm(sessionId, item.topic_id));
      } else if (kind === 'papers') {
        setDetail(await api.getHistoryPaper(sessionId, item.paper_id));
      } else {
        setDetail(await api.getLibraryProof(sessionId, item.proof_id));
      }
    } catch (err) {
      setError(err?.message || 'Could not load this item.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="brainstorm-card director-episode-item">
      <div
        className="brainstorm-card-clickable"
        role="button"
        tabIndex={0}
        aria-expanded={open}
        onClick={toggle}
        onKeyDown={(event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            toggle();
          }
        }}
      >
        <div className="brainstorm-card-header">
          <span className="brainstorm-card-id">{itemMeta(kind, item)}</span>
          <span className="director-episode-readonly">Read-only</span>
        </div>
        <div className="brainstorm-card-prompt">{itemTitle(kind, item)}</div>
        {kind === 'proofs' && item.theorem_statement && item.theorem_name && (
          <div className="director-episode-statement">{item.theorem_statement}</div>
        )}
      </div>
      {open && (
        <div className="director-episode-detail">
          {loading && <div className="director-episode-note">Loading…</div>}
          {error && <div className="director-episode-note error">{error}</div>}
          {detail && kind === 'brainstorms' && (
            <LatexRenderer
              documentId={`director-episode:${sessionId}:brainstorm:${item.topic_id}`}
              content={prependDisclaimer(detail.content || '(no accepted ideas)', 'brainstorm')}
              className="brainstorm-latex-renderer"
              showToggle={false}
            />
          )}
          {detail && kind === 'papers' && (
            <LatexRenderer
              documentId={`director-episode:${sessionId}:paper:${item.paper_id}`}
              content={prependDisclaimer(detail.content || '(empty)', 'paper')}
              showToggle
            />
          )}
          {detail && kind === 'proofs' && (
            <div>
              <div className="director-episode-statement">{detail.theorem_statement}</div>
              <pre className="director-episode-lean">{detail.lean_code || '(Lean code not available)'}</pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function DirectorEpisodeHistory({ kind, api, episode }) {
  const [episodes, setEpisodes] = useState([]);
  const [collapsed, setCollapsed] = useState({});
  const requestRef = useRef(0);

  const load = useCallback(async () => {
    if (!api?.getDirectorEpisodes) return;
    const request = ++requestRef.current;
    try {
      const result = await api.getDirectorEpisodes();
      if (request === requestRef.current) setEpisodes(Array.isArray(result?.episodes) ? result.episodes : []);
    } catch {
      // The Director is unavailable (hosted mode) or not running a goal: nothing to show.
      if (request === requestRef.current) setEpisodes([]);
    }
  }, [api]);

  useEffect(() => {
    load();
  }, [load, episode]);

  const labels = KIND_LABELS[kind] || KIND_LABELS.brainstorms;
  if (!episodes.length) return null;

  return (
    <section className="director-episode-history" aria-label="Earlier Director episodes">
      <h3 className="director-episode-history-title">Earlier Director episodes</h3>
      <p className="director-episode-history-subtitle">
        Each Director episode runs in its own session. These {labels.plural} came from earlier
        episodes; they are kept, and the Director can still read them.
      </p>
      {[...episodes].reverse().map((entry) => {
        const items = Array.isArray(entry[kind]) ? entry[kind] : [];
        const key = entry.session_id;
        const isCollapsed = collapsed[key] ?? false;
        return (
          <div key={key} className="director-episode-group">
            <button
              type="button"
              className="director-episode-group-header"
              aria-expanded={!isCollapsed}
              onClick={() => setCollapsed((prev) => ({ ...prev, [key]: !isCollapsed }))}
            >
              <span className="director-episode-group-label">
                Episode {entry.episode} · {items.length} {labels.plural}
              </span>
              <span className="director-episode-group-session">Session: {entry.session_id}</span>
            </button>
            {!isCollapsed && (
              <div className="director-episode-group-body">
                {kind !== 'proofs' && entry.sub_goal && (
                  <div className="director-episode-note">Episode focus: {entry.sub_goal}</div>
                )}
                {items.length === 0 && <div className="director-episode-note">{labels.empty}</div>}
                {items.map((item) => (
                  <EpisodeItem
                    key={`${key}:${itemKey(kind, item)}`}
                    kind={kind}
                    item={item}
                    sessionId={entry.session_id}
                    api={api}
                  />
                ))}
              </div>
            )}
          </div>
        );
      })}
    </section>
  );
}
