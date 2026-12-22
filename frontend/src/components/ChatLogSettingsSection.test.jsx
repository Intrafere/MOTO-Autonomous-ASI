import React from 'react';
import { act, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import ChatLogSettingsSection from './ChatLogSettingsSection';
import { chatLogsAPI } from '../services/api';

vi.mock('../services/api', () => ({
  chatLogsAPI: {
    getSettings: vi.fn(),
    setCaptureEnabled: vi.fn(),
    listRuns: vi.fn(),
    exportRuns: vi.fn(),
    downloadExport: vi.fn(),
  },
}));

const capabilities = { chatLogCaptureAvailable: true };

function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return { promise, resolve };
}

afterEach(() => {
  vi.clearAllMocks();
});

describe('ChatLogSettingsSection', () => {
  test('shows the saved choice when reopened, without waiting for the run list', async () => {
    const runs = deferred();
    chatLogsAPI.getSettings.mockResolvedValue({ capture_enabled: true });
    chatLogsAPI.listRuns.mockReturnValue(runs.promise);

    render(<ChatLogSettingsSection capabilities={capabilities} />);
    const checkbox = screen.getByRole('checkbox', { name: /save chat logs/i });
    expect(checkbox).toBeDisabled();
    expect(checkbox).not.toBeChecked();

    expect(await screen.findByRole('checkbox', { name: /save chat logs/i })).toBeChecked();
    expect(screen.getByRole('checkbox', { name: /save chat logs/i })).toBeEnabled();
    await act(async () => runs.resolve({ capture_enabled: false, runs: [] }));
    // The run list never decides the checkbox.
    expect(screen.getByRole('checkbox', { name: /save chat logs/i })).toBeChecked();
  });

  test('a settings read that started before a toggle cannot undo it', async () => {
    const firstRead = deferred();
    chatLogsAPI.getSettings.mockReturnValueOnce(firstRead.promise);
    chatLogsAPI.listRuns.mockResolvedValue({ runs: [] });
    chatLogsAPI.setCaptureEnabled.mockResolvedValue({ capture_enabled: true });

    render(<ChatLogSettingsSection capabilities={capabilities} />);
    chatLogsAPI.getSettings.mockResolvedValue({ capture_enabled: false });
    // Refresh answers first; the user turns it on; only then does the slow first
    // read come back with the old value.
    await userEvent.click(screen.getByRole('button', { name: 'Refresh' }));
    const checkbox = await screen.findByRole('checkbox', { name: /save chat logs/i });
    await vi.waitFor(() => expect(checkbox).toBeEnabled());
    await userEvent.click(checkbox);
    expect(chatLogsAPI.setCaptureEnabled).toHaveBeenCalledWith(true);
    expect(checkbox).toBeChecked();
    await act(async () => firstRead.resolve({ capture_enabled: false }));
    expect(screen.getByRole('checkbox', { name: /save chat logs/i })).toBeChecked();
  });

  test('stays checked after the section is closed and reopened', async () => {
    chatLogsAPI.getSettings.mockResolvedValue({ capture_enabled: false });
    chatLogsAPI.listRuns.mockResolvedValue({ runs: [] });
    chatLogsAPI.setCaptureEnabled.mockResolvedValue({ capture_enabled: true });

    const { unmount } = render(<ChatLogSettingsSection capabilities={capabilities} />);
    const checkbox = await screen.findByRole('checkbox', { name: /save chat logs/i });
    await screen.findByText('No saved runs yet.');
    expect(checkbox).toBeEnabled();
    await userEvent.click(checkbox);
    expect(checkbox).toBeChecked();
    unmount();

    chatLogsAPI.getSettings.mockResolvedValue({ capture_enabled: true });
    render(<ChatLogSettingsSection capabilities={capabilities} />);
    expect(await screen.findByRole('checkbox', { name: /save chat logs/i, checked: true })).toBeChecked();
  });
});
