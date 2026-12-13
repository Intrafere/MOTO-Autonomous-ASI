import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import AutonomousResearchInterface from './AutonomousResearchInterface';

const baseProps = {
  isRunning: false,
  isStopping: false,
  anyWorkflowRunning: false,
  status: {},
  activity: [],
  onStart: vi.fn(),
  onStop: vi.fn(),
  onClear: vi.fn(),
  config: {
    allow_mathematical_proofs: false,
    allow_research_papers: true,
  },
  onConfigChange: vi.fn(),
  capabilities: { genericMode: true },
  api: {},
};

beforeEach(() => {
  vi.clearAllMocks();
  localStorage.clear();
  sessionStorage.clear();
});

afterEach(() => {
  vi.restoreAllMocks();
});

test('keeps large autonomous prompts editable when localStorage quota is exceeded', async () => {
  const quotaError = new DOMException('Quota exceeded', 'QuotaExceededError');
  vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
    throw quotaError;
  });

  render(<AutonomousResearchInterface {...baseProps} />);

  const promptInput = screen.getByLabelText('Research Goal');
  const largePrompt = 'resolve theorem\n'.repeat(10000);

  fireEvent.change(promptInput, { target: { value: largePrompt } });

  expect(promptInput).toHaveValue(largePrompt);
  await waitFor(() => {
    expect(Storage.prototype.setItem).toHaveBeenCalled();
  });
});

test('hydrates autonomous prompt synchronously from session storage fallback', () => {
  sessionStorage.setItem('autonomous_research_prompt', 'cached autonomous prompt');

  render(<AutonomousResearchInterface {...baseProps} />);

  expect(screen.getByLabelText('Research Goal')).toHaveValue('cached autonomous prompt');
});

test('keeps a prompt typed while the backend prompt lookup is pending across a tab switch', async () => {
  const api = { getPrompt: vi.fn(() => new Promise(() => {})) };

  const firstMount = render(<AutonomousResearchInterface {...baseProps} api={api} />);
  fireEvent.change(screen.getByLabelText('Research Goal'), { target: { value: 'typed before lookup finished' } });
  firstMount.unmount();

  render(<AutonomousResearchInterface {...baseProps} api={api} />);
  await act(async () => {});

  expect(screen.getByLabelText('Research Goal')).toHaveValue('typed before lookup finished');
});

test('a late backend prompt does not refill the composer after the user clears it', async () => {
  let resolvePrompt;
  const api = { getPrompt: vi.fn(() => new Promise((resolve) => { resolvePrompt = resolve; })) };
  const onClear = vi.fn().mockResolvedValue(true);

  render(<AutonomousResearchInterface {...baseProps} api={api} onClear={onClear} />);
  await waitFor(() => expect(api.getPrompt).toHaveBeenCalledTimes(1));
  fireEvent.click(screen.getByRole('button', { name: 'Clear Research Run' }));
  fireEvent.click(screen.getByRole('button', { name: 'Confirm Reset' }));
  await waitFor(() => expect(onClear).toHaveBeenCalledTimes(1));

  await act(async () => {
    resolvePrompt({ prompt: 'previous run prompt' });
  });

  expect(screen.getByLabelText('Research Goal')).toHaveValue('');
});

test('hydrates the resumable backend prompt into an empty composer', async () => {
  const api = { getPrompt: vi.fn().mockResolvedValue({ prompt: 'resumable run prompt' }) };

  render(<AutonomousResearchInterface {...baseProps} api={api} />);

  await waitFor(() => {
    expect(screen.getByLabelText('Research Goal')).toHaveValue('resumable run prompt');
  });
  expect(localStorage.getItem('autonomous_research_prompt')).toBe('resumable run prompt');
});

test('keeps autonomous start and output controls available in the prompt composer', () => {
  render(
    <AutonomousResearchInterface
      {...baseProps}
      config={{
        ...baseProps.config,
        submitter_configs: [{ modelId: 'openai/gpt-5.5' }],
      }}
      capabilities={{ genericMode: false }}
      developerModeEnabled={true}
    />
  );

  expect(screen.getByLabelText('Research Goal')).toHaveAttribute(
    'placeholder',
    expect.stringContaining('S.T.E.M. research or solution objective')
  );
  expect(screen.getByRole('button', { name: 'Start Research' })).toBeEnabled();
  expect(screen.getByLabelText('Mathematical Proofs')).toHaveAccessibleDescription(/^Very high usage\./);
  expect(screen.getByLabelText('Research Papers')).toHaveAccessibleDescription(/^Medium usage\./);
  expect(screen.getByLabelText('Creativity Emphasis Boost')).toBeInTheDocument();
});

test('keeps Skip AI Autonomy active and explains Allowed Outputs during brainstorming', () => {
  const { container } = render(
    <AutonomousResearchInterface
      {...baseProps}
      isRunning={true}
      status={{
        current_tier: 'tier1_aggregation',
        current_brainstorm: {
          topic_id: 'topic-1',
          topic_prompt: 'Test brainstorm',
        },
      }}
      api={{ forcePaperWriting: vi.fn() }}
    />
  );

  expect(screen.getByRole('button', { name: 'Skip AI Autonomy' })).toBeEnabled();
  expect(screen.getByText(
    'Skip the remaining AI autonomy and move directly to proof writing, paper writing, or both—based on your Allowed Outputs selections.'
  )).toBeInTheDocument();
  expect(container.querySelector(
    '.workflow-main-interface--running > .manual-controls--active'
  )).toBeInTheDocument();
});

test('shows the red stop control immediately but locks it until start is confirmed', async () => {
  let resolveStart;
  const onStart = vi.fn(() => new Promise((resolve) => {
    resolveStart = resolve;
  }));
  sessionStorage.setItem('autonomous_research_prompt', 'research this safely');

  const { rerender } = render(
    <AutonomousResearchInterface
      {...baseProps}
      onStart={onStart}
      config={{
        ...baseProps.config,
        submitter_configs: [{ modelId: 'openai/gpt-5.5' }],
      }}
    />
  );

  fireEvent.click(screen.getByRole('button', { name: 'Start Research' }));

  await waitFor(() => {
    expect(onStart).toHaveBeenCalledTimes(1);
  });
  expect(screen.getByRole('button', { name: 'Starting...' })).toBeDisabled();

  rerender(
    <AutonomousResearchInterface
      {...baseProps}
      isRunning={true}
      onStart={onStart}
      config={{
        ...baseProps.config,
        submitter_configs: [{ modelId: 'openai/gpt-5.5' }],
      }}
    />
  );
  resolveStart(true);

  await waitFor(() => {
    expect(screen.getByRole('button', { name: 'Stop Research' })).toBeEnabled();
  });
});

test('reports pending start to the parent so settings can remain locked', async () => {
  let resolveStart;
  const onStart = vi.fn(() => new Promise((resolve) => {
    resolveStart = resolve;
  }));
  const onStartingChange = vi.fn();
  sessionStorage.setItem('autonomous_research_prompt', 'research this safely');

  render(
    <AutonomousResearchInterface
      {...baseProps}
      onStart={onStart}
      onStartingChange={onStartingChange}
      config={{
        ...baseProps.config,
        submitter_configs: [{ modelId: 'openai/gpt-5.5' }],
      }}
    />
  );

  fireEvent.click(screen.getByRole('button', { name: 'Start Research' }));
  expect(onStartingChange).toHaveBeenCalledWith(true);

  resolveStart(false);
  await waitFor(() => {
    expect(onStartingChange).toHaveBeenLastCalledWith(false);
  });
});

test('keeps autonomous prompt when confirmed clear is canceled by parent handler', async () => {
  const onClear = vi.fn().mockResolvedValue(false);
  sessionStorage.setItem('autonomous_research_prompt', 'prompt should stay');

  render(<AutonomousResearchInterface {...baseProps} onClear={onClear} />);

  const promptInput = screen.getByLabelText('Research Goal');
  expect(promptInput).toHaveValue('prompt should stay');

  fireEvent.click(screen.getByRole('button', { name: 'Clear Research Run' }));
  fireEvent.click(screen.getByRole('button', { name: 'Confirm Reset' }));

  await waitFor(() => {
    expect(onClear).toHaveBeenCalledTimes(1);
  });
  expect(promptInput).toHaveValue('prompt should stay');
  expect(localStorage.getItem('autonomous_research_prompt')).toBe('prompt should stay');
});

test('clears autonomous prompt after confirmed clear succeeds', async () => {
  const onClear = vi.fn().mockResolvedValue(true);
  sessionStorage.setItem('autonomous_research_prompt', 'prompt should clear');

  render(<AutonomousResearchInterface {...baseProps} onClear={onClear} />);

  const promptInput = screen.getByLabelText('Research Goal');
  expect(promptInput).toHaveValue('prompt should clear');

  fireEvent.click(screen.getByRole('button', { name: 'Clear Research Run' }));
  fireEvent.click(screen.getByRole('button', { name: 'Confirm Reset' }));

  await waitFor(() => {
    expect(promptInput).toHaveValue('');
  });
  expect(localStorage.getItem('autonomous_research_prompt')).toBeNull();
  expect(sessionStorage.getItem('autonomous_research_prompt')).toBeNull();
});

describe('Additional Modalities row', () => {
  const desktopProps = {
    ...baseProps,
    capabilities: { genericMode: false, autonomousDirectorAvailable: true },
  };

  test('renders above Allowed Outputs with the Director option and its usage badge', () => {
    render(<AutonomousResearchInterface {...desktopProps} />);

    const director = screen.getByLabelText('Autonomous Director');
    expect(director).toHaveAccessibleDescription(/^Very high usage\./);
    // The note sits inside the very-high badge, so it shows in the badge's red.
    expect(screen.getByText('(24/7 Autonomous)').closest('.usage-level-badge--very_high')).not.toBeNull();
    const modalities = screen.getByText('Additional Modalities:');
    const allowed = screen.getByText('Allowed Outputs:');
    expect(modalities.compareDocumentPosition(allowed) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.queryByLabelText('Creativity Emphasis Boost')).not.toBeInTheDocument();
  });

  test('turning the Director on reports the new config', () => {
    const onConfigChange = vi.fn();
    render(<AutonomousResearchInterface {...desktopProps} onConfigChange={onConfigChange} />);

    fireEvent.click(screen.getByLabelText('Autonomous Director'));

    expect(onConfigChange).toHaveBeenCalledWith(expect.objectContaining({
      autonomous_director_enabled: true,
      allow_research_papers: true,
    }));
  });

  test('is hidden in hosted mode and when the backend has no Director', () => {
    const { unmount } = render(<AutonomousResearchInterface {...baseProps} />);
    expect(screen.queryByText('Additional Modalities:')).not.toBeInTheDocument();
    unmount();

    render(
      <AutonomousResearchInterface
        {...baseProps}
        capabilities={{ genericMode: false, autonomousDirectorAvailable: false }}
      />
    );
    expect(screen.queryByLabelText('Autonomous Director')).not.toBeInTheDocument();
    expect(screen.queryByText('Additional Modalities:')).not.toBeInTheDocument();
  });

  test('keeps Creativity Emphasis Boost in the row for developer mode', () => {
    const onConfigChange = vi.fn();
    render(
      <AutonomousResearchInterface
        {...baseProps}
        developerModeEnabled={true}
        onConfigChange={onConfigChange}
      />
    );

    expect(screen.getByText('Additional Modalities:')).toBeInTheDocument();
    expect(screen.queryByLabelText('Autonomous Director')).not.toBeInTheDocument();
    const creativity = screen.getByLabelText('Creativity Emphasis Boost');
    expect(creativity).toHaveAccessibleDescription(/^Medium usage\./);
    fireEvent.click(creativity);
    expect(onConfigChange).toHaveBeenCalledWith(expect.objectContaining({
      creativity_emphasis_boost_enabled: true,
    }));
  });

  test('Director options card saves no-progress hours within range', () => {
    const onConfigChange = vi.fn();
    render(
      <AutonomousResearchInterface
        {...desktopProps}
        config={{ ...baseProps.config, director_no_progress_hours: 3 }}
        onConfigChange={onConfigChange}
      />
    );

    const toggle = screen.getByRole('button', { name: 'Director options' });
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByRole('region', { name: 'Director options' })).toBeInTheDocument();
    expect(screen.getByText(/may never stop/)).toBeInTheDocument();

    expect(screen.queryByLabelText(/Review every/)).not.toBeInTheDocument();
    const noProgress = screen.getByLabelText('Step in after no progress for (hours)');
    expect(noProgress).toHaveValue(3);
    fireEvent.change(noProgress, { target: { value: '500' } });
    fireEvent.blur(noProgress);
    expect(onConfigChange).toHaveBeenLastCalledWith(expect.objectContaining({ director_no_progress_hours: 168 }));

    fireEvent.change(noProgress, { target: { value: '0.1' } });
    fireEvent.keyDown(noProgress, { key: 'Enter' });
    expect(onConfigChange).toHaveBeenLastCalledWith(expect.objectContaining({ director_no_progress_hours: 0.5 }));
  });

  test('Director options card offers resume after restart, off by default', () => {
    const onConfigChange = vi.fn();
    render(
      <AutonomousResearchInterface {...desktopProps} onConfigChange={onConfigChange} />
    );
    fireEvent.click(screen.getByRole('button', { name: 'Director options' }));
    const resume = screen.getByRole('checkbox', { name: /Resume after MOTO restarts/ });
    expect(resume).not.toBeChecked();
    fireEvent.click(resume);
    expect(onConfigChange).toHaveBeenLastCalledWith(expect.objectContaining({ director_resume_on_restart: true }));
  });

  test('locks the row while a run is active', () => {
    render(<AutonomousResearchInterface {...desktopProps} isRunning={true} developerModeEnabled={true} />);

    expect(screen.getByLabelText('Autonomous Director')).toBeDisabled();
    expect(screen.getByLabelText('Creativity Emphasis Boost')).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Director options' }));
    expect(screen.getByLabelText('Step in after no progress for (hours)')).toBeDisabled();
    expect(screen.getByRole('checkbox', { name: /Resume after MOTO restarts/ })).toBeDisabled();
  });
});
