import { fireEvent, screen } from '@testing-library/react';

// Opens every collapsed role "Advanced" section so tests can reach reasoning
// effort and temperature controls. Safe to call repeatedly (e.g. inside waitFor).
export function expandRoleAdvancedSettings() {
  screen.queryAllByRole('button', { name: /^Advanced/ })
    .filter((button) => button.getAttribute('aria-expanded') === 'false')
    .forEach((button) => fireEvent.click(button));
}
