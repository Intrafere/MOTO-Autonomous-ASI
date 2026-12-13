import React, { useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import SuperchargeControl, { SUPERCHARGE_TOOLTIP } from './SuperchargeControl';

function Harness({ initialEnabled = false, initialDepth, onEnabled = () => {}, onDepth = () => {} }) {
  const [enabled, setEnabled] = useState(initialEnabled);
  const [depth, setDepth] = useState(initialDepth);
  return (
    <SuperchargeControl
      enabled={enabled}
      depth={depth}
      idPrefix="test-role"
      onEnabledChange={(value) => {
        setEnabled(value);
        onEnabled(value);
      }}
      onDepthChange={(value) => {
        setDepth(value);
        onDepth(value);
      }}
    />
  );
}

test('the depth field appears only while Supercharge is checked and starts at 3', () => {
  const onEnabled = vi.fn();
  render(<Harness onEnabled={onEnabled} />);
  expect(screen.queryByLabelText('Acceptance Depth')).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('checkbox'));
  expect(onEnabled).toHaveBeenLastCalledWith(true);
  const depth = screen.getByLabelText('Acceptance Depth');
  expect(depth).toHaveAttribute('id', 'test-role-acceptance-depth');
  expect(depth).toHaveValue(3);
  fireEvent.click(screen.getByRole('checkbox'));
  expect(screen.queryByLabelText('Acceptance Depth')).not.toBeInTheDocument();
});

test('typing commits any positive whole number, with no upper limit', () => {
  const onDepth = vi.fn();
  render(<Harness initialEnabled onDepth={onDepth} />);
  const depth = screen.getByLabelText('Acceptance Depth');
  fireEvent.change(depth, { target: { value: '12' } });
  expect(onDepth).toHaveBeenLastCalledWith(12);
  fireEvent.change(depth, { target: { value: '250' } });
  expect(onDepth).toHaveBeenLastCalledWith(250);
  expect(depth).toHaveValue(250);
});

test('an empty or invalid entry stays local and the last valid depth returns on blur', () => {
  const onDepth = vi.fn();
  render(<Harness initialEnabled initialDepth={4} onDepth={onDepth} />);
  const depth = screen.getByLabelText('Acceptance Depth');
  expect(depth).toHaveValue(4);
  for (const value of ['', '0', '-2', '1.5']) {
    fireEvent.change(depth, { target: { value } });
  }
  expect(onDepth).not.toHaveBeenCalled();
  fireEvent.blur(depth);
  expect(depth).toHaveValue(4);
});

test('a stored invalid depth shows the default', () => {
  render(<Harness initialEnabled initialDepth="nope" />);
  expect(screen.getByLabelText('Acceptance Depth')).toHaveValue(3);
});

test('the shared tooltip explains the Validator loop and its cost', () => {
  expect(SUPERCHARGE_TOOLTIP).toMatch(/Validator/);
  expect(SUPERCHARGE_TOOLTIP).toMatch(/Acceptance Depth/);
  expect(SUPERCHARGE_TOOLTIP).toMatch(/default 3/);
  render(<Harness />);
  expect(screen.getByRole('button', { name: 'Learn about Supercharge' })).toBeInTheDocument();
});
