import React from 'react';
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { ProofHypothesisBadge, ProofHypothesisDetail } from './ProofHypothesisStatus';

afterEach(cleanup);

describe('ProofHypothesisStatus', () => {
  it('shows the label with the reason as its tooltip', () => {
    render(
      <ProofHypothesisBadge
        className="math-proof-badge"
        proof={{
          hypothesis_status: 'contradictory',
          hypothesis_probe: 'contradictory',
          hypothesis_status_reason: 'h1 and h2 force n < 0.',
        }}
      />,
    );
    const badge = screen.getByText('Hypotheses contradict each other (proved by Lean)');
    expect(badge).toHaveAttribute('title', 'h1 and h2 force n < 0.');
    expect(badge.className).toContain('math-proof-badge');
    expect(badge.className).toContain('proof-hypothesis-badge--collapsed');
  });

  it('renders nothing for unconditional or unclassified proofs', () => {
    const { container } = render(
      <>
        <ProofHypothesisBadge proof={{ hypothesis_status: 'unconditional' }} />
        <ProofHypothesisDetail proof={{ hypothesis_status: 'unclassified' }} />
        <ProofHypothesisDetail proof={{}} variant="library" />
      </>,
    );
    expect(container).toBeEmptyDOMElement();
  });

  it('shows the reason in expanded details', () => {
    render(
      <ProofHypothesisDetail
        variant="library"
        proof={{ hypothesis_status: 'unverified', hypothesis_status_reason: '' }}
      />,
    );
    expect(screen.getByRole('heading', { name: 'Hypotheses' })).toBeInTheDocument();
    expect(screen.getByText('Conditional: hypotheses not shown to hold.')).toBeInTheDocument();
    expect(screen.getByText(/No reason was recorded\./)).toBeInTheDocument();
  });

  it('shows a translated reason when one is passed', () => {
    const proof = { hypothesis_status: 'unverified', hypothesis_status_reason: 'Original reason.' };
    render(
      <>
        <ProofHypothesisBadge proof={proof} reason="Raison traduite." />
        <ProofHypothesisDetail proof={proof} reason="Raison traduite." />
      </>,
    );
    expect(screen.getByText('Conditional: hypotheses not shown to hold')).toHaveAttribute(
      'title',
      'Raison traduite.',
    );
    expect(screen.getByText(/Raison traduite\./)).toBeInTheDocument();
    expect(screen.queryByText(/Original reason\./)).not.toBeInTheDocument();
  });
});
