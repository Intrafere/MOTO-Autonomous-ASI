import React, { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { autonomousAPI } from '../../services/api';
import useModalDialogFocus from '../../hooks/useModalDialogFocus';
import LatexRenderer from '../LatexRenderer';
import './DirectorSolutionModal.css';

const formatTime = (iso) => {
  const time = Date.parse(iso || '');
  return Number.isFinite(time) ? new Date(time).toLocaleString() : '';
};

/** The Director's verified solution with the verifier's per-requirement check. */
export default function DirectorSolutionModal({ open, onClose }) {
  const dialogRef = useRef(null);
  const closeButtonRef = useRef(null);
  const [solution, setSolution] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!open) return undefined;
    let current = true;
    setLoading(true);
    setError('');
    autonomousAPI.getDirector()
      .then((reply) => {
        if (!current) return;
        setSolution(reply?.solution || null);
        if (!reply?.solution) setError('No verified solution is saved yet.');
      })
      .catch((err) => {
        if (current) setError(err?.message || 'Could not load the solution.');
      })
      .finally(() => {
        if (current) setLoading(false);
      });
    return () => { current = false; };
  }, [open]);

  useModalDialogFocus({
    active: Boolean(open),
    dialogRef,
    initialFocusRef: closeButtonRef,
    onEscape: onClose,
  });

  if (!open || typeof document === 'undefined') return null;

  const requirements = solution?.verification?.requirements || [];
  const review = solution?.adversarial_review;
  const flaws = Array.isArray(review?.flaws) ? review.flaws : [];

  return createPortal(
    <div className="director-solution__backdrop" role="presentation" onMouseDown={onClose}>
      <section
        ref={dialogRef}
        className="director-solution"
        role="dialog"
        aria-modal="true"
        aria-labelledby="director-solution-title"
        tabIndex={-1}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <header className="director-solution__header">
          <div>
            <div className="director-solution__eyebrow">24/7 Director</div>
            <h2 id="director-solution-title">Research goal solved</h2>
          </div>
          <button ref={closeButtonRef} type="button" onClick={onClose} aria-label="Close solution">×</button>
        </header>

        {loading && <p className="director-solution__muted">Loading the solution…</p>}
        {error && !loading && <p className="director-solution__muted" role="alert">{error}</p>}

        {solution && !loading && (
          <>
            <div className="director-solution__meta">
              {solution.solved_at && <span>Solved {formatTime(solution.solved_at)}</span>}
              {solution.episode && <span>Episode {solution.episode}</span>}
            </div>
            <h3>Goal</h3>
            <p className="director-solution__goal">{solution.goal}</p>

            <h3>Solution</h3>
            <div className="director-solution__text">
              <LatexRenderer content={solution.solution || ''} documentId="director-solution" />
            </div>

            {requirements.length > 0 && (
              <>
                <h3>Verification</h3>
                <div className="director-solution__table-wrap">
                  <table className="director-solution__table">
                    <thead>
                      <tr>
                        <th scope="col">Requirement</th>
                        <th scope="col">Status</th>
                        <th scope="col">Evidence</th>
                        <th scope="col">Lean proofs</th>
                      </tr>
                    </thead>
                    <tbody>
                      {requirements.map((item, index) => (
                        <tr key={`${index}:${item.requirement}`}>
                          <td>{item.requirement}</td>
                          <td>{String(item.status || '').replace(/_/g, ' ')}</td>
                          <td>{item.evidence}</td>
                          <td>{(item.lean_proof_ids || []).join(', ') || '-'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {solution.verification?.reasoning && (
                  <p className="director-solution__muted">{solution.verification.reasoning}</p>
                )}
              </>
            )}

            {review && (
              <>
                <h3>Adversarial review</h3>
                <p>{review.refuted ? 'The reviewer found a problem.' : 'The reviewer found no fatal flaw.'}</p>
                {flaws.length > 0 && (
                  <ul className="director-solution__flaws">
                    {flaws.map((flaw, index) => (
                      <li key={index}>
                        {flaw.severity ? <strong>{flaw.severity}: </strong> : null}
                        {flaw.flaw}
                        {flaw.location ? ` (${flaw.location})` : ''}
                      </li>
                    ))}
                  </ul>
                )}
                {review.reasoning && <p className="director-solution__muted">{review.reasoning}</p>}
              </>
            )}
          </>
        )}
      </section>
    </div>,
    document.body,
  );
}
