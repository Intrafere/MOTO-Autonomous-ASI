import React from 'react';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import SaveRestartControl, { RESTART_POLL_INTERVAL_MS, RESTART_TIMEOUT_MS, SaveRestartProgress } from './SaveRestartControl';
import { MotoApiError, systemAPI } from '../services/api';
import { websocket } from '../services/websocket';

const PLAN = {
  workflow: { mode: 'autonomous', label: 'Autonomous Research' },
  proof_runs: [{
    source_type: 'paper', source_id: 'paper_1', source_title: 'Prime gaps',
    run_mode: 'loop_with_pruning', run_mode_label: 'Rounds on loop', last_completed_round: 3,
  }],
  nothing_running: false,
  notes: ['The Director run continues.'],
};

function status(overrides = {}) {
  return {
    boot_id: 'boot-old', available: true, unavailable_reason: null, restart_pending: false,
    plan: PLAN, restore: { state: 'none', items: [] }, last_helper_result: null, ...overrides,
  };
}

beforeEach(() => {
  vi.spyOn(websocket, 'disconnect').mockImplementation(() => {});
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe('Save & Restart confirmation', () => {
  it('explains what will resume and focuses Cancel', async () => {
    vi.spyOn(systemAPI, 'getRestartStatus').mockResolvedValue(status());
    render(<SaveRestartControl />);
    fireEvent.click(screen.getByRole('button', { name: 'Save & Restart' }));
    const dialog = screen.getByRole('dialog', { name: 'Save & Restart MOTO?' });
    expect(dialog.getAttribute('aria-modal')).toBe('true');
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Cancel' }));
    expect(await screen.findByText('Autonomous Research')).toBeTruthy();
    expect(screen.getByText('Prime gaps (Rounds on loop, round 3)')).toBeTruthy();
    expect(screen.getByText('The Director run continues.')).toBeTruthy();
    expect(screen.getByText(/may still be billed/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('says MOTO simply restarts when nothing runs', async () => {
    vi.spyOn(systemAPI, 'getRestartStatus').mockResolvedValue(status({
      plan: { workflow: null, proof_runs: [], nothing_running: true, notes: [] },
    }));
    render(<SaveRestartControl />);
    fireEvent.click(screen.getByRole('button', { name: 'Save & Restart' }));
    expect(await screen.findByText('Nothing is running, so MOTO simply restarts.')).toBeTruthy();
  });

  it('disables confirmation and shows why when unavailable', async () => {
    vi.spyOn(systemAPI, 'getRestartStatus').mockResolvedValue(status({
      available: false, unavailable_reason: 'MOTO was not started by its launcher.',
    }));
    render(<SaveRestartControl />);
    fireEvent.click(screen.getByRole('button', { name: 'Save & Restart' }));
    expect(await screen.findByText('MOTO was not started by its launcher.')).toBeTruthy();
    const dialog = screen.getByRole('dialog');
    const confirm = Array.from(dialog.querySelectorAll('button')).find((button) => button.textContent === 'Save & Restart');
    expect(confirm.disabled).toBe(true);
  });

  it('shows a refused restart in the dialog', async () => {
    vi.spyOn(systemAPI, 'getRestartStatus').mockResolvedValue(status());
    vi.spyOn(systemAPI, 'requestRestart').mockRejectedValue(
      new MotoApiError('HTTP 409: A restart is already pending.', { status: 409 }),
    );
    render(<SaveRestartControl />);
    fireEvent.click(screen.getByRole('button', { name: 'Save & Restart' }));
    await screen.findByText('Autonomous Research');
    const dialog = screen.getByRole('dialog');
    fireEvent.click(Array.from(dialog.querySelectorAll('button')).find((button) => button.textContent === 'Save & Restart'));
    expect(await screen.findByText('HTTP 409: A restart is already pending.')).toBeTruthy();
    expect(websocket.disconnect).not.toHaveBeenCalled();
  });

  it('treats a lost response as a started restart and shows the progress overlay', async () => {
    vi.spyOn(systemAPI, 'getRestartStatus').mockResolvedValue(status());
    vi.spyOn(systemAPI, 'requestRestart').mockRejectedValue(new MotoApiError('outcome unknown'));
    render(<SaveRestartControl />);
    fireEvent.click(screen.getByRole('button', { name: 'Save & Restart' }));
    await screen.findByText('Autonomous Research');
    const dialog = screen.getByRole('dialog');
    fireEvent.click(Array.from(dialog.querySelectorAll('button')).find((button) => button.textContent === 'Save & Restart'));
    const overlay = await screen.findByRole('alertdialog', { name: 'Restarting MOTO…' });
    expect(overlay).toBeTruthy();
    expect(websocket.disconnect).toHaveBeenCalledOnce();
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it.each([502, 503, 504])('treats a %i from the frontend proxy as a started restart', async (code) => {
    vi.spyOn(systemAPI, 'getRestartStatus').mockResolvedValue(status());
    vi.spyOn(systemAPI, 'requestRestart').mockRejectedValue(
      new MotoApiError(`HTTP ${code}: backend gone`, { status: code }),
    );
    render(<SaveRestartControl />);
    fireEvent.click(screen.getByRole('button', { name: 'Save & Restart' }));
    await screen.findByText('Autonomous Research');
    const dialog = screen.getByRole('dialog');
    fireEvent.click(Array.from(dialog.querySelectorAll('button')).find((button) => button.textContent === 'Save & Restart'));
    expect(await screen.findByRole('alertdialog', { name: 'Restarting MOTO…' })).toBeTruthy();
    expect(screen.queryByText(`HTTP ${code}: backend gone`)).toBeNull();
    expect(websocket.disconnect).toHaveBeenCalledOnce();
  });

  it('renders the dialog and the overlay on the page body, outside the header', async () => {
    vi.spyOn(systemAPI, 'getRestartStatus').mockResolvedValue(status());
    vi.spyOn(systemAPI, 'requestRestart').mockResolvedValue({ restart_id: 'r1', boot_id: 'boot-old', plan: PLAN });
    const { container } = render(<header><SaveRestartControl /></header>);
    fireEvent.click(screen.getByRole('button', { name: 'Save & Restart' }));
    const dialog = screen.getByRole('dialog');
    expect(container.contains(dialog)).toBe(false);
    expect(document.body.contains(dialog)).toBe(true);
    await screen.findByText('Autonomous Research');
    fireEvent.click(Array.from(dialog.querySelectorAll('button')).find((button) => button.textContent === 'Save & Restart'));
    const overlay = await screen.findByRole('alertdialog', { name: 'Restarting MOTO…' });
    expect(container.contains(overlay)).toBe(false);
    expect(container.querySelector('header button').disabled).toBe(true);
  });
});

describe('Save & Restart progress', () => {
  it('reloads once a new backend has resumed everything', async () => {
    vi.useFakeTimers();
    const reloadPage = vi.fn();
    const getStatus = vi.spyOn(systemAPI, 'getRestartStatus')
      .mockRejectedValueOnce(new MotoApiError('backend unavailable'))
      .mockResolvedValueOnce(status({ boot_id: 'boot-new', restore: { state: 'running', items: [] } }))
      .mockResolvedValue(status({
        boot_id: 'boot-new',
        restore: { state: 'done', items: [{ kind: 'workflow', label: 'Autonomous Research', status: 'resumed', detail: '' }] },
      }));
    render(<SaveRestartProgress previousBootId="boot-old" reloadPage={reloadPage} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(RESTART_POLL_INTERVAL_MS); });
    expect(screen.getByText('Starting again').getAttribute('aria-current')).toBe('step');
    await act(async () => { await vi.advanceTimersByTimeAsync(RESTART_POLL_INTERVAL_MS); });
    expect(screen.getByText('Resuming your work').getAttribute('aria-current')).toBe('step');
    await act(async () => { await vi.advanceTimersByTimeAsync(RESTART_POLL_INTERVAL_MS); });
    expect(reloadPage).toHaveBeenCalledOnce();
    expect(getStatus).toHaveBeenCalledTimes(3);
  });

  it('lists work that failed to resume with a reload button', async () => {
    vi.useFakeTimers();
    const reloadPage = vi.fn();
    vi.spyOn(systemAPI, 'getRestartStatus').mockResolvedValue(status({
      boot_id: 'boot-new',
      restore: { state: 'done', items: [
        { kind: 'workflow', label: 'Autonomous Research', status: 'resumed', detail: '' },
        { kind: 'proof_run', label: 'Prime gaps', status: 'failed', detail: 'Source no longer exists.' },
      ] },
    }));
    render(<SaveRestartProgress previousBootId="boot-old" reloadPage={reloadPage} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(RESTART_POLL_INTERVAL_MS); });
    expect(screen.getByText(/some work did not resume or needs you/)).toBeTruthy();
    expect(screen.getByText('Prime gaps')).toBeTruthy();
    expect(screen.getByText(/Source no longer exists/)).toBeTruthy();
    expect(reloadPage).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Reload page' }));
    expect(reloadPage).toHaveBeenCalledOnce();
  });

  it('lists work held for the user, such as a Director waiting for repair', async () => {
    vi.useFakeTimers();
    const reloadPage = vi.fn();
    vi.spyOn(systemAPI, 'getRestartStatus').mockResolvedValue(status({
      boot_id: 'boot-new',
      restore: { state: 'done', items: [{
        kind: 'workflow', label: 'Autonomous Research with the 24/7 Director', status: 'held',
        detail: 'The 24/7 Director still waits for you to fix its settings and press Start.',
      }] },
    }));
    render(<SaveRestartProgress previousBootId="boot-old" reloadPage={reloadPage} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(RESTART_POLL_INTERVAL_MS); });
    expect(screen.getByText('Autonomous Research with the 24/7 Director')).toBeTruthy();
    expect(screen.getByText(/fix its settings/)).toBeTruthy();
    expect(reloadPage).not.toHaveBeenCalled();
  });

  it('reports that nothing resumed when the new backend applied no plan but work was expected', async () => {
    vi.useFakeTimers();
    const reloadPage = vi.fn();
    vi.spyOn(systemAPI, 'getRestartStatus').mockResolvedValue(status({
      boot_id: 'boot-new', restore: { state: 'none', items: [] },
    }));
    render(<SaveRestartProgress previousBootId="boot-old" expectedWork reloadPage={reloadPage} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(RESTART_POLL_INTERVAL_MS); });
    expect(screen.getByText('Your running work')).toBeTruthy();
    expect(screen.getByText(/did not find its saved restart plan/)).toBeTruthy();
    expect(reloadPage).not.toHaveBeenCalled();
  });

  it('reloads when no plan was applied and nothing was running', async () => {
    vi.useFakeTimers();
    const reloadPage = vi.fn();
    vi.spyOn(systemAPI, 'getRestartStatus').mockResolvedValue(status({
      boot_id: 'boot-new', restore: { state: 'none', items: [] },
    }));
    render(<SaveRestartProgress previousBootId="boot-old" reloadPage={reloadPage} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(RESTART_POLL_INTERVAL_MS); });
    expect(reloadPage).toHaveBeenCalledOnce();
  });

  it('times out after five minutes and points to the helper log', async () => {
    vi.useFakeTimers();
    vi.spyOn(systemAPI, 'getRestartStatus').mockRejectedValue(new MotoApiError('backend unavailable'));
    render(<SaveRestartProgress previousBootId="boot-old" reloadPage={vi.fn()} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(RESTART_TIMEOUT_MS + RESTART_POLL_INTERVAL_MS * 2); });
    expect(screen.getByText(/restart_helper\.log/)).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Reload page' })).toBeTruthy();
  });
});
