import React from 'react';
import { render, screen } from '@testing-library/react';
import HighlightedModelsSidebar from './HighlightedModelsSidebar';

test('silver pick is Claude Haiku 5.5, Supercharged, with the PS tag and a Supercharge explanation', () => {
  render(<HighlightedModelsSidebar />);
  expect(screen.queryByText('Grok 4.7')).not.toBeInTheDocument();

  const tile = screen.getByText('Claude Haiku 5.5').closest('.model-item');
  expect(tile).toHaveClass('model-item--silver', 'model-item--supercharged');
  expect(tile.querySelector('.ranking-badge--silver')).not.toBeNull();
  expect(tile.querySelector('.ps-badge')).toHaveTextContent('PS');
  expect(tile).toHaveTextContent('Low-cost knowledge, generous token API allotment with subscription');

  const label = screen.getByLabelText('Supercharged: learn about the Supercharge option');
  expect(label).toHaveAttribute('tabindex', '0');
  expect(label).toHaveTextContent('SUPERCHARGED');
  expect(screen.getByRole('tooltip', { hidden: true })).toHaveTextContent(/Acceptance Depth answers are accepted/);
});

test('bronze pick is open-source Goedel-Prover-V3 27B with the OS and PS tags, and Kimi stays in the main list', () => {
  render(<HighlightedModelsSidebar />);
  expect(screen.queryByText('Kimi K3')).not.toBeInTheDocument();

  const tile = screen.getByText('Goedel-Prover-V3 27B').closest('.model-item');
  expect(tile).toHaveClass('model-item--bronze', 'model-item--os');
  expect(tile.querySelector('.ranking-badge--bronze')).not.toBeNull();
  expect(tile.querySelector('.os-tag')).toHaveTextContent('OS');
  expect(tile.querySelector('.ps-badge')).toHaveTextContent('PS');
  expect(tile).toHaveTextContent('Powerful low-parameter proof-solving model, open source');

  const kimi = screen.getByText("Moonshot AI's Kimi").closest('.model-item');
  expect(kimi).not.toHaveClass('model-item--ranked');
  expect(kimi).toHaveTextContent('Highly knowledgeable, powerful and affordable OAuth');
});
