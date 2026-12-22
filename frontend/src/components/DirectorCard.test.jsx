import React from 'react';
import { act, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import DirectorCard, { PROMPTS_STARTED_HELP, formatCountdown, parseDirectorHours } from './DirectorCard';
import { autonomousAPI } from '../services/api';

vi.mock('../services/api', () => ({
  autonomousAPI: {
    controlDirector: vi.fn(),
    setDirectorOptions: vi.fn(),
  },
}));

const baseDirector = (overrides = {}) => ({
  enabled: true,
  solved: false,
  status: 'running',
  episode: 2,
  sub_goal: 'Prove the bound for small primes',
  no_progress_seconds: 3 * 3600,
  review_requested: false,
  stop_after_episode: false,
  last_decision: { decision: 'continue_session', progress_assessment: 'Two lemmas proved.' },
  ...overrides,
});

afterEach(() => {
  vi.clearAllMocks();
  vi.useRealTimers();
});

describe('DirectorCard', () => {
  test('is hidden when the Director is neither enabled nor solved', () => {
    const { container, rerender } = render(<DirectorCard director={null} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<DirectorCard director={baseDirector({ enabled: false })} />);
    expect(container).toBeEmptyDOMElement();
  });

  test('shows the solved state even after the Director is turned off', async () => {
    const onOpenSolution = vi.fn();
    render(
      <DirectorCard
        director={baseDirector({ enabled: false, solved: true, status: 'solved' })}
        onOpenSolution={onOpenSolution}
      />,
    );
    expect(screen.getByText('★ Goal solved')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Review now' })).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'View solution' }));
    expect(onOpenSolution).toHaveBeenCalledTimes(1);
  });

  test('shows the count of new prompts by the status and explains it on hover', async () => {
    const { rerender } = render(<DirectorCard director={baseDirector({ prompts_started: 3 })} />);
    const count = screen.getByRole('button', { name: /New prompts started by the Director: 3/ });
    expect(count).toHaveTextContent('3');
    expect(screen.getByText('Researching')).toContainElement(count);
    expect(screen.queryByText(PROMPTS_STARTED_HELP)).not.toBeInTheDocument();
    await userEvent.hover(count);
    expect(screen.getByText(PROMPTS_STARTED_HELP)).toBeInTheDocument();
    await userEvent.unhover(count);
    expect(screen.queryByText(PROMPTS_STARTED_HELP)).not.toBeInTheDocument();
    rerender(<DirectorCard director={baseDirector({ prompts_started: undefined })} />);
    expect(screen.getByRole('button', { name: /New prompts started by the Director: 0/ })).toHaveTextContent('0');
  });

  test('renders status, episode, focus, last review, and timing summary', () => {
    render(<DirectorCard director={baseDirector()} />);
    expect(screen.getByRole('region', { name: 'Autonomous Director' })).toBeInTheDocument();
    expect(screen.getByText('Researching')).toBeInTheDocument();
    expect(screen.getByText('Episode 2')).toBeInTheDocument();
    expect(screen.getByText('Current focus: Prove the bound for small primes')).toBeInTheDocument();
    expect(screen.getByText('Last review: continue the current session - Two lemmas proved.')).toBeInTheDocument();
    expect(screen.getByText('Steps in after 3 h without a new verified proof or paper, or when a run ends.')).toBeInTheDocument();
  });

  test('counts down to the next episode while waiting', () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-12-09T12:00:00Z'));
    render(<DirectorCard director={baseDirector({ status: 'waiting', waiting_until: '2026-12-09T12:02:05Z' })} />);
    expect(screen.getByText('Next episode starting soon')).toBeInTheDocument();
    expect(screen.getByRole('timer')).toHaveTextContent('Next episode in 2m 5s');
    act(() => { vi.advanceTimersByTime(5000); });
    expect(screen.getByRole('timer')).toHaveTextContent('Next episode in 2m 0s');
  });

  test('stays visible after stopping for the user repair, with no controls or countdown', () => {
    render(<DirectorCard director={baseDirector({
      enabled: false, status: 'stopped', stopped_reason: 'repair_required', waiting_until: null,
    })} />);
    expect(screen.getByText('Stopped')).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent(
      'Stopped for your repair: fix the failing model or setting in Settings, then press Start '
      + 'with the 24/7 Director on to continue this episode.',
    );
    expect(screen.queryByRole('timer')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Review now' })).not.toBeInTheDocument();
  });

  test('hides after any other stop', () => {
    const { container } = render(<DirectorCard director={baseDirector({
      enabled: false, status: 'stopped', stopped_reason: 'user_stopped',
    })} />);
    expect(container).toBeEmptyDOMElement();
  });

  test('formats countdowns', () => {
    expect(formatCountdown(0)).toBe('0s');
    expect(formatCountdown(59)).toBe('59s');
    expect(formatCountdown(61)).toBe('1m 1s');
    expect(formatCountdown(3 * 3600 + 120)).toBe('3h 2m');
  });

  test('Review now calls the API and shows the reply at once', async () => {
    autonomousAPI.controlDirector.mockResolvedValue({ director: baseDirector({ review_requested: true }) });
    render(<DirectorCard director={baseDirector()} />);
    await userEvent.click(screen.getByRole('button', { name: 'Review now' }));
    expect(autonomousAPI.controlDirector).toHaveBeenCalledWith('review_now');
    expect(await screen.findByRole('button', { name: 'Review requested' })).toBeDisabled();
  });

  test('Stop after this episode toggles to Keep going and back', async () => {
    autonomousAPI.controlDirector.mockResolvedValueOnce({ director: baseDirector({ stop_after_episode: true }) });
    render(<DirectorCard director={baseDirector()} />);
    await userEvent.click(screen.getByRole('button', { name: 'Stop after this episode' }));
    expect(autonomousAPI.controlDirector).toHaveBeenCalledWith('stop_after_episode');
    expect(await screen.findByText('Stops when this episode ends.')).toBeInTheDocument();

    autonomousAPI.controlDirector.mockResolvedValueOnce({ director: baseDirector({ stop_after_episode: false }) });
    await userEvent.click(screen.getByRole('button', { name: 'Keep going' }));
    expect(autonomousAPI.controlDirector).toHaveBeenLastCalledWith('cancel_stop_after_episode');
    expect(await screen.findByRole('button', { name: 'Stop after this episode' })).toBeInTheDocument();
  });

  test('shows a control error', async () => {
    autonomousAPI.controlDirector.mockRejectedValue(new Error('Not directing right now'));
    render(<DirectorCard director={baseDirector()} />);
    await userEvent.click(screen.getByRole('button', { name: 'Review now' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Not directing right now');
  });

  test('hides controls once stopped', () => {
    render(<DirectorCard director={baseDirector({ status: 'stopped' })} />);
    expect(screen.queryByRole('button', { name: 'Review now' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Timing' })).not.toBeInTheDocument();
  });

  test('timing editor sends seconds and shows the reply', async () => {
    autonomousAPI.setDirectorOptions.mockResolvedValue({
      director: baseDirector({ no_progress_seconds: 1800 }),
    });
    render(<DirectorCard director={baseDirector()} />);
    const toggle = screen.getByRole('button', { name: 'Timing' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');

    expect(screen.queryByLabelText(/Review every/)).not.toBeInTheDocument();
    const noProgress = screen.getByLabelText('Step in after no progress for (hours)');
    expect(noProgress).toHaveValue(3);
    await userEvent.clear(noProgress);
    await userEvent.type(noProgress, '0.5');
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));

    expect(autonomousAPI.setDirectorOptions).toHaveBeenCalledWith({
      no_progress_seconds: 1800,
    });
    expect(await screen.findByText('Steps in after 0.5 h without a new verified proof or paper, or when a run ends.')).toBeInTheDocument();
    expect(screen.queryByLabelText('Step in after no progress for (hours)')).not.toBeInTheDocument();
  });

  test('timing editor rejects out-of-range hours without calling the API', async () => {
    render(<DirectorCard director={baseDirector()} />);
    await userEvent.click(screen.getByRole('button', { name: 'Timing' }));
    const review = screen.getByLabelText('Step in after no progress for (hours)');
    await userEvent.clear(review);
    await userEvent.type(review, '0.25');
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(screen.getByRole('alert')).toHaveTextContent('Enter hours from 0.5 to 168.');

    await userEvent.clear(review);
    await userEvent.type(review, '200');
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(screen.getByRole('alert')).toHaveTextContent('Enter hours from 0.5 to 168.');
    expect(autonomousAPI.setDirectorOptions).not.toHaveBeenCalled();
  });

  test('timing editor shows an API error and stays open', async () => {
    autonomousAPI.setDirectorOptions.mockRejectedValue(new Error('Value out of range'));
    render(<DirectorCard director={baseDirector()} />);
    await userEvent.click(screen.getByRole('button', { name: 'Timing' }));
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Value out of range');
    expect(screen.getByLabelText('Step in after no progress for (hours)')).toBeInTheDocument();
  });

  test('parses editor hours only within 0.5 to 168', () => {
    expect(parseDirectorHours('0.5')).toBe(0.5);
    expect(parseDirectorHours('168')).toBe(168);
    expect(parseDirectorHours('168.5')).toBeNull();
    expect(parseDirectorHours('0.4')).toBeNull();
    expect(parseDirectorHours('')).toBeNull();
    expect(parseDirectorHours('abc')).toBeNull();
  });
});
