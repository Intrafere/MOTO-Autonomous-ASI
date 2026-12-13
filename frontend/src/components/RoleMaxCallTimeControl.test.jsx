import React, { useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import RoleAdvancedSettings from './RoleAdvancedSettings';
import {
  normalizeRoleMaxCallSeconds,
  ROLE_MAX_CALL_SECONDS_MAX,
  ROLE_MAX_CALL_SECONDS_START,
} from '../utils/roleMaxCallTime';
import { settingsToLeanOJRequest } from '../utils/leanojProfiles';

function Harness({ initial = null, onValue = () => {} }) {
  const [maxCallSeconds, setMaxCallSeconds] = useState(initial);
  return (
    <RoleAdvancedSettings
      temperature={null}
      onTemperatureChange={() => {}}
      maxCallSeconds={maxCallSeconds}
      onMaxCallSecondsChange={(value) => {
        setMaxCallSeconds(value);
        onValue(value);
      }}
      provider="lm_studio"
      modelId="local-model"
    />
  );
}

function openAdvanced() {
  fireEvent.click(screen.getByRole('button', { name: /Advanced/ }));
}

describe('normalizeRoleMaxCallSeconds', () => {
  test('blank, off, and invalid values are Off', () => {
    [null, undefined, '', '  ', true, 'abc', Number.NaN, 59, '30'].forEach((value) => {
      expect(normalizeRoleMaxCallSeconds(value)).toBeNull();
    });
  });

  test('whole seconds from 60 are kept and the top is capped', () => {
    expect(normalizeRoleMaxCallSeconds(60)).toBe(60);
    expect(normalizeRoleMaxCallSeconds('900')).toBe(900);
    expect(normalizeRoleMaxCallSeconds(120.4)).toBe(120);
    expect(normalizeRoleMaxCallSeconds(999999)).toBe(ROLE_MAX_CALL_SECONDS_MAX);
  });
});

describe('Max call time control', () => {
  test('is Off by default and switching to Custom saves the starting value', () => {
    const onValue = vi.fn();
    render(<Harness onValue={onValue} />);
    openAdvanced();
    const mode = screen.getByLabelText('Max call time');
    expect(mode).toHaveValue('off');
    expect(screen.getByText(/never stopped for taking long/)).toBeInTheDocument();
    fireEvent.change(mode, { target: { value: 'custom' } });
    expect(onValue).toHaveBeenLastCalledWith(ROLE_MAX_CALL_SECONDS_START);
    expect(screen.getByText(/Most providers still bill a stopped call/)).toBeInTheDocument();
  });

  test('a value under the minimum is flagged and not saved, and leaving the field restores the saved one', () => {
    const onValue = vi.fn();
    render(<Harness initial={600} onValue={onValue} />);
    openAdvanced();
    const input = screen.getByLabelText('Max call time in seconds');
    expect(input).toHaveValue(600);
    fireEvent.change(input, { target: { value: '30' } });
    expect(onValue).not.toHaveBeenCalled();
    expect(screen.getByRole('alert')).toHaveTextContent('from 60 to 86400');
    fireEvent.blur(input);
    expect(input).toHaveValue(600);
    expect(screen.queryByRole('alert')).toBeNull();
    fireEvent.change(input, { target: { value: '1200' } });
    expect(onValue).toHaveBeenLastCalledWith(1200);
  });

  test('switching back to Off clears the saved value', () => {
    const onValue = vi.fn();
    render(<Harness initial={600} onValue={onValue} />);
    openAdvanced();
    fireEvent.change(screen.getByLabelText('Max call time'), { target: { value: 'off' } });
    expect(onValue).toHaveBeenLastCalledWith(null);
  });
});

test('LeanOJ start requests carry each role\'s Max call time', () => {
  const role = (modelId, extra = {}) => ({
    provider: 'openrouter', modelId, contextWindow: 8192, maxOutputTokens: 1024, ...extra,
  });
  const request = settingsToLeanOJRequest(
    {
      submitterConfigs: [role('openrouter/topic-generator', { maxCallSeconds: 900 })],
      roles: {
        topic_validator: role('openrouter/topic-validator'),
        brainstorm_validator: role('openrouter/brainstorm-validator'),
        final_solver: role('openrouter/final-solver', { maxCallSeconds: '3600' }),
        assistant: role('openrouter/assistant'),
      },
    },
    'Solve the template.',
    'theorem target : True := by\n  trivial'
  );
  expect(request.final_solver.max_call_seconds).toBe(3600);
  expect(request.topic_validator.max_call_seconds).toBeNull();
  expect(request.brainstorm_submitters[0].max_call_seconds).toBe(900);
});
