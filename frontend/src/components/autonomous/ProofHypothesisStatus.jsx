import React from 'react';
import { classifyProofHypothesisStatus } from '../../utils/proofPresentation';
import './ProofHypothesisStatus.css';

// Small label on a proof card saying whether a conditional proof's hypotheses can
// hold. The text carries the meaning; the colour only repeats it.
// `reason` overrides the stored reason, e.g. with its translation.
export function ProofHypothesisBadge({ proof, className = '', reason }) {
  const hypothesis = classifyProofHypothesisStatus(proof);
  if (!hypothesis) return null;
  const shownReason = (typeof reason === 'string' && reason.trim()) || hypothesis.reason;
  return (
    <span
      className={`${className} proof-hypothesis-badge proof-hypothesis-badge--${hypothesis.tone}`.trim()}
      title={shownReason || undefined}
    >
      {hypothesis.label}
    </span>
  );
}

// Expanded-details section with the review's reason for the hypothesis status.
// `variant="library"` matches the history views; the default matches current cards.
export function ProofHypothesisDetail({ proof, variant = 'card', reason: reasonOverride }) {
  const hypothesis = classifyProofHypothesisStatus(proof);
  if (!hypothesis) return null;
  const reason = (typeof reasonOverride === 'string' && reasonOverride.trim())
    || hypothesis.reason
    || 'No reason was recorded.';
  if (variant === 'library') {
    return (
      <div className="proof-detail-section">
        <h4>Hypotheses</h4>
        <p><strong>{hypothesis.label}.</strong> {reason}</p>
      </div>
    );
  }
  return (
    <div className="math-proof-detail-block">
      <strong>Hypotheses</strong>
      <div>{hypothesis.label}. {reason}</div>
    </div>
  );
}
