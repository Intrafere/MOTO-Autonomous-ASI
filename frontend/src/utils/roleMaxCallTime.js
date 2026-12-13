// Per-role Max call time in seconds. null means Off (the default): a role call
// is never stopped for taking long. A whole number from 60 to 86400 stops one
// role call (with its own provider retries) after that long and retries it.
export const ROLE_MAX_CALL_SECONDS_MIN = 60;
export const ROLE_MAX_CALL_SECONDS_MAX = 86400;
// Starting value offered when switching a role from Off to Custom.
export const ROLE_MAX_CALL_SECONDS_START = 1800;

export function normalizeRoleMaxCallSeconds(value) {
  if (value === null || value === undefined || typeof value === 'boolean') {
    return null;
  }
  const text = typeof value === 'number' ? null : String(value).trim();
  if (text === '') {
    return null;
  }
  const number = text === null ? value : Number(text);
  if (!Number.isFinite(number)) {
    return null;
  }
  const whole = Math.round(number);
  if (whole < ROLE_MAX_CALL_SECONDS_MIN) {
    return null;
  }
  return Math.min(ROLE_MAX_CALL_SECONDS_MAX, whole);
}

export function formatMaxCallSeconds(seconds) {
  if (seconds % 3600 === 0) {
    const hours = seconds / 3600;
    return `${hours} hour${hours === 1 ? '' : 's'}`;
  }
  if (seconds % 60 === 0) {
    const minutes = seconds / 60;
    return `${minutes} minute${minutes === 1 ? '' : 's'}`;
  }
  return `${seconds} seconds`;
}
