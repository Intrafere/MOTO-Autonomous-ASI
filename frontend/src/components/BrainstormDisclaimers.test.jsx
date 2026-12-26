import React from 'react';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, test, vi } from 'vitest';
import ArchiveViewerModal from './autonomous/ArchiveViewerModal';
import LeanOJBrainstorms from './leanoj/LeanOJBrainstorms';

const { api } = vi.hoisted(() => ({ api: {} }));
vi.mock('../services/api', () => ({ api: new Proxy(api, { get: (target, key) => target[key] ?? (async () => ({})) }) }));

afterEach(cleanup);

test('an archived brainstorm shows the disclaimer above its content', async () => {
  const brainstorm = { topic_id: 't1', topic_prompt: 'Archived topic', metadata: { topic_prompt: 'Archived topic', status: 'complete', submission_count: 1 }, content: 'Archived idea' };
  api.get = vi.fn(async (url) => {
    if (url.endsWith('/archive/papers')) return { papers: [] };
    if (url.endsWith('/archive/brainstorms')) return { brainstorms: [brainstorm] };
    return brainstorm;
  });
  render(<ArchiveViewerModal answerId="a1" onClose={vi.fn()} />);
  fireEvent.click(await screen.findByRole('button', { name: /brainstorms/i }));
  fireEvent.click(await screen.findByText('Archived topic'));
  const content = await screen.findByText(/Archived idea/);
  expect(content).toHaveTextContent(/^=+ DISCLAIMER .*Archived idea$/);
});

test('Proof Solver ideas show one disclaimer, and none without ideas', () => {
  const status = { accepted_ideas: ['First idea', 'Second idea'] };
  const { rerender } = render(<LeanOJBrainstorms status={status} />);
  expect(screen.getAllByText(/DISCLAIMER/)).toHaveLength(1);
  rerender(<LeanOJBrainstorms status={{}} />);
  expect(screen.queryByText(/DISCLAIMER/)).not.toBeInTheDocument();
});
