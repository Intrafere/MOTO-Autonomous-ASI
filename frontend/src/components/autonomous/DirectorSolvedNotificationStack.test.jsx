import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import DirectorSolvedNotificationStack, { directorSolvedKey } from './DirectorSolvedNotificationStack';

describe('DirectorSolvedNotificationStack', () => {
  it('renders nothing without notifications', () => {
    const { container } = render(
      <DirectorSolvedNotificationStack notifications={[]} onDismiss={vi.fn()} onOpen={vi.fn()} />
    );
    expect(container).toBeEmptyDOMElement();
  });

  it('shows the solved goal, opens on click, and dismisses without opening', () => {
    const onDismiss = vi.fn();
    const onOpen = vi.fn();
    const notification = {
      key: 'director_solved:2026-12-01T00:00:00:2026-12-02T00:00:00',
      goal: 'Prove the conjecture.',
      solved_at: '2026-12-02T00:00:00+00:00',
    };
    render(
      <DirectorSolvedNotificationStack notifications={[notification]} onDismiss={onDismiss} onOpen={onOpen} />
    );

    expect(screen.getByText('★ Research goal solved')).toBeInTheDocument();
    expect(screen.getByText('Prove the conjecture.')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Research goal solved/ }));
    expect(onOpen).toHaveBeenCalledWith(notification);

    fireEvent.click(screen.getByRole('button', { name: 'Dismiss research goal notification' }));
    expect(onDismiss).toHaveBeenCalledWith(notification.key);
    expect(onOpen).toHaveBeenCalledTimes(1);

    // Enter on the popup opens it; Enter on its dismiss button does not.
    fireEvent.keyDown(screen.getByRole('button', { name: /Research goal solved/ }), { key: 'Enter' });
    expect(onOpen).toHaveBeenCalledTimes(2);
    fireEvent.keyDown(screen.getByRole('button', { name: 'Dismiss research goal notification' }), { key: 'Enter' });
    expect(onOpen).toHaveBeenCalledTimes(2);
  });

  it('builds a stable key only for a solved goal', () => {
    expect(directorSolvedKey({ solved: false, solved_at: 'x' })).toBe('');
    expect(directorSolvedKey({ solved: true, solved_at: 'b', started_at: 'a' })).toBe('director_solved:a:b');
    const hashed = directorSolvedKey({ solved: true, solved_at: 'b', goal: 'G' });
    expect(hashed).toMatch(/^director_solved:goal[0-9a-z]+:b$/);
    expect(directorSolvedKey({ solved: true, solved_at: 'b', goal: 'G' })).toBe(hashed);
  });
});
