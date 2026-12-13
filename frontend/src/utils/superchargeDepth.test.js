import {
  DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
  normalizeSuperchargeAcceptanceDepth,
  parseSuperchargeAcceptanceDepthInput,
} from './superchargeDepth';

test('positive whole numbers are kept and anything else becomes the default of 3', () => {
  expect(DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH).toBe(3);
  expect(normalizeSuperchargeAcceptanceDepth(1)).toBe(1);
  expect(normalizeSuperchargeAcceptanceDepth(1000)).toBe(1000);
  expect(normalizeSuperchargeAcceptanceDepth('7')).toBe(7);
  for (const value of [undefined, null, '', 0, -1, 2.5, 'abc', true, Number.NaN]) {
    expect(normalizeSuperchargeAcceptanceDepth(value)).toBe(3);
  }
});

test('typed text parses only when it is a positive whole number', () => {
  expect(parseSuperchargeAcceptanceDepthInput('4')).toBe(4);
  expect(parseSuperchargeAcceptanceDepthInput(' 12 ')).toBe(12);
  for (const value of ['', '0', '-3', '1.5', '1e3', 'x']) {
    expect(parseSuperchargeAcceptanceDepthInput(value)).toBeNull();
  }
});
