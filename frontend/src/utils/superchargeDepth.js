// Supercharge Acceptance Depth: how many of a Supercharged role's answers the
// workflow's Validator must accept before the role's answer is final. Any
// positive whole number; anything else falls back to the default.
export const DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH = 3;

export function normalizeSuperchargeAcceptanceDepth(value) {
  if (value === null || value === undefined || typeof value === 'boolean') {
    return DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH;
  }
  const text = typeof value === 'number' ? null : String(value).trim();
  if (text === '') {
    return DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH;
  }
  const number = text === null ? value : Number(text);
  if (!Number.isFinite(number) || !Number.isInteger(number) || number < 1) {
    return DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH;
  }
  return number;
}

// Parses a value being typed into the depth field: a positive whole number,
// or null while the text is empty or not yet a valid depth.
export function parseSuperchargeAcceptanceDepthInput(text) {
  const trimmed = String(text ?? '').trim();
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  const number = Number(trimmed);
  return Number.isSafeInteger(number) && number >= 1 ? number : null;
}
