import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import DirectorSolutionModal from './DirectorSolutionModal';
import { autonomousAPI } from '../../services/api';

vi.mock('../../services/api', () => ({
  autonomousAPI: { getDirector: vi.fn() },
}));

vi.mock('../LatexRenderer', () => ({
  default: ({ content }) => <div data-testid="latex">{content}</div>,
}));

describe('DirectorSolutionModal', () => {
  it('loads and shows the solution with its verification', async () => {
    autonomousAPI.getDirector.mockResolvedValue({
      director: { solved: true },
      solution: {
        solved_at: '2026-12-02T00:00:00+00:00',
        goal: 'Prove the conjecture.',
        episode: 3,
        solution: 'The answer is $x = 2$.',
        verification: {
          requirements: [
            { requirement: 'Give the value', status: 'met', evidence: 'Section 2', lean_proof_ids: ['proof_7'] },
          ],
          verdict: 'solved',
          reasoning: 'All requirements are met.',
        },
        adversarial_review: { refuted: false, flaws: [], reasoning: 'No fatal flaw.' },
      },
    });
    const onClose = vi.fn();
    render(<DirectorSolutionModal open onClose={onClose} />);

    expect(await screen.findByText('Prove the conjecture.')).toBeInTheDocument();
    expect(screen.getByTestId('latex')).toHaveTextContent('The answer is $x = 2$.');
    expect(screen.getByRole('cell', { name: 'Give the value' })).toBeInTheDocument();
    expect(screen.getByRole('cell', { name: 'proof_7' })).toBeInTheDocument();
    expect(screen.getByText('The reviewer found no fatal flaw.')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Close solution' }));
    expect(onClose).toHaveBeenCalled();
  });

  it('says so when no solution is saved', async () => {
    autonomousAPI.getDirector.mockResolvedValue({ director: null, solution: null });
    render(<DirectorSolutionModal open onClose={vi.fn()} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('No verified solution is saved yet.');
  });
});
