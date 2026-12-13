import React from 'react';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import WhatsNewModal from './WhatsNewModal';
import { hasSeenRelease, markReleaseSeen, MOTO_GITHUB_URL, releaseNotes } from '../utils/releaseNotes';

const FIXTURE_VERSION = '0.0.0-fixture';

afterEach(() => {
  delete releaseNotes[FIXTURE_VERSION];
  cleanup();
  localStorage.clear();
  vi.restoreAllMocks();
});

describe('release highlights', () => {
  it('remembers acknowledgement independently for each version', () => {
    expect(hasSeenRelease('1.1.13')).toBe(false);
    markReleaseSeen('1.1.13');
    expect(hasSeenRelease('1.1.13')).toBe(true);
    expect(hasSeenRelease('1.1.14')).toBe(false);
  });

  it('shows readable highlights, a safe GitHub link, and dismiss controls', () => {
    const onClose = vi.fn();
    render(<WhatsNewModal version="1.1.14" onClose={onClose} />);
    expect(screen.getByRole('dialog').getAttribute('aria-modal')).toBe('true');
    expect(screen.getByRole('heading', { name: 'What’s New with MOTO v1.1.14?' })).toBeTruthy();
    expect(screen.getByRole('link', { name: /Explore MOTO on GitHub/ }).getAttribute('href')).toBe(MOTO_GITHUB_URL);
    fireEvent.click(screen.getByRole('button', { name: 'Got it' }));
    expect(onClose).toHaveBeenCalledOnce();
  });

  it('leads 1.1.14 with the axiom audit and Supercharge, then proof checks, parallelism, and fixes', () => {
    render(<WhatsNewModal version="1.1.14" onClose={() => {}} />);
    const headings = screen.getAllByRole('heading', { level: 3 });
    expect(headings.map((heading) => heading.textContent)).toEqual([
      'Stronger proof checking',
      'Supercharge, one step at a time',
      'More control over proof checks',
      'More work at once',
      'LeanOJ',
      'Other fixes',
      'Highlighted models',
    ]);
    const audit = headings[0].closest('section');
    expect(audit.className).toContain('whats-new-section--feature');
    expect(within(audit).getByText('kernel axiom audit').tagName).toBe('STRONG');
    const supercharge = headings[1].closest('section');
    expect(supercharge.className).toContain('whats-new-section--feature');
    expect(within(supercharge).getByText('Acceptance Depth').tagName).toBe('STRONG');
    const checks = headings[2].closest('section');
    expect(checks.className).not.toContain('whats-new-section--feature');
    expect(within(checks).getByText('Advanced').tagName).toBe('STRONG');
    expect(within(checks).getByText('run side by side').tagName).toBe('STRONG');
    expect(within(headings[6].closest('section')).getByText('Goedel-Prover-V3 27B').tagName).toBe('STRONG');
    expect(document.getElementById('whats-new-summary').textContent).toMatch(/^Verified proofs now pass a Lean axiom audit/);
    expect(screen.queryByRole('figure')).toBeNull();
    expect(screen.queryByText(/\*\*/)).toBeNull();
    expect(screen.queryByText(/`/)).toBeNull();
    expect(screen.getByText("Stay tuned for SyntheticLib's imminent launch!")).toBeTruthy();
    expect(releaseNotes['1.1.13']).toBeUndefined();
  });

  it('illustrates a master-proof feature section accessibly', () => {
    releaseNotes[FIXTURE_VERSION] = {
      summary: 'Fixture summary.',
      sections: [{ title: 'Fixture feature', tone: 'feature', graphic: 'master-proof', items: ['Fixture item.'] }],
    };
    render(<WhatsNewModal version={FIXTURE_VERSION} onClose={() => {}} />);
    const feature = screen.getByRole('heading', { level: 3 }).closest('section');
    const figure = within(feature).getByRole('figure', { name: /same Lean 4 proof system/ });
    expect(within(figure).getByText('Normal proof')).toBeTruthy();
    expect(within(figure).getByText('Master proof')).toBeTruthy();
    const steps = within(figure).getByRole('list', { name: 'Steps of the big theorem' });
    expect(within(steps).getAllByRole('listitem')).toHaveLength(3);
    // The same proof box appears once for the normal proof and once per step.
    expect(within(steps).getAllByText('Lean 4 proof')).toHaveLength(3);
    expect(within(figure).getAllByText('Lean 4 proof')).toHaveLength(4);
    expect(within(figure).getAllByText('✓ Verified')).toHaveLength(2);
    expect(screen.getAllByRole('figure')).toHaveLength(1);
  });

  it('renders a section intro and ignores an unknown graphic name', () => {
    releaseNotes[FIXTURE_VERSION] = {
      summary: 'Fixture summary.',
      sections: [{
        title: 'Fixture feature',
        tone: 'feature',
        graphic: 'no-such-graphic',
        intro: 'Intro with **bold** text.',
        items: ['Fixture item.'],
      }],
    };
    render(<WhatsNewModal version={FIXTURE_VERSION} onClose={() => {}} />);
    expect(screen.getByText('bold').tagName).toBe('STRONG');
    expect(screen.getByText(/Intro with/).className).toBe('whats-new-section__intro');
    expect(screen.queryByRole('figure')).toBeNull();
    expect(screen.getByText('Fixture item.')).toBeTruthy();
  });

  it('renders bold text and warning links safely without raw markup', () => {
    releaseNotes[FIXTURE_VERSION] = {
      summary: 'Fixture summary.',
      sections: [{
        title: 'Known issue: Fixture',
        tone: 'warning',
        items: ['**Bold fixture** item; follow [the fixture issue](https://example.com/issues/1) for updates.'],
      }],
    };
    render(<WhatsNewModal version={FIXTURE_VERSION} onClose={() => {}} />);
    expect(screen.getByText('Bold fixture').tagName).toBe('STRONG');
    const issueLink = screen.getByRole('link', { name: 'the fixture issue' });
    expect(issueLink.getAttribute('href')).toBe('https://example.com/issues/1');
    expect(issueLink.getAttribute('target')).toBe('_blank');
    expect(issueLink.getAttribute('rel')).toBe('noopener noreferrer');
    expect(issueLink.closest('section').className).toContain('whats-new-section--warning');
    expect(screen.queryByText(/\*\*/)).toBeNull();
    expect(screen.queryByText(/\]\(/)).toBeNull();
  });

  it('traps keyboard focus, supports Escape, and restores focus', () => {
    const trigger = document.createElement('button');
    document.body.appendChild(trigger);
    trigger.focus();
    const onClose = vi.fn();
    const { unmount } = render(<WhatsNewModal version="1.1.14" onClose={onClose} />);
    const close = screen.getByRole('button', { name: "Close What's New" });
    expect(document.activeElement).toBe(close);
    fireEvent.keyDown(close, { key: 'Tab', shiftKey: true });
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Got it' }));
    fireEvent.keyDown(document.activeElement, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledOnce();
    unmount();
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });

  it('isolates background controls, recovers escaped focus, and restores inert state', async () => {
    const background = document.createElement('button');
    const alreadyInert = document.createElement('div');
    alreadyInert.inert = true;
    document.body.append(background, alreadyInert);
    const { unmount } = render(<WhatsNewModal version="1.1.14" onClose={() => {}} />);
    expect(background.inert).toBe(true);
    background.focus();
    expect(document.activeElement).toBe(screen.getByRole('button', { name: "Close What's New" }));
    const portal = document.createElement('div');
    document.body.appendChild(portal);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(portal.inert).toBe(true);
    unmount();
    expect(background.inert).toBeFalsy();
    expect(alreadyInert.inert).toBe(true);
    expect(portal.inert).toBeFalsy();
    background.remove();
    alreadyInert.remove();
    portal.remove();
  });

  it('does not show stale highlights for an unknown version', () => {
    render(<WhatsNewModal version="9.0.0" onClose={() => {}} />);
    expect(screen.queryByText('Manage more with fewer clicks')).toBeNull();
    expect(screen.queryByText('Submitters keep their feedback')).toBeNull();
    expect(screen.queryByText('A temperature for every role')).toBeNull();
    expect(screen.getByText(/Visit the project on GitHub/)).toBeTruthy();
  });

  it('keeps storage failures nonfatal', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('blocked'); });
    expect(() => markReleaseSeen('1.1.08')).not.toThrow();
  });
});
