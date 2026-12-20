import { describe, expect, it } from 'vitest';
import { normalizeFeaturesPayload } from './featureCapabilities';

describe('normalizeFeaturesPayload', () => {
  it('offers Save & Restart only when a desktop backend reports it', () => {
    expect(normalizeFeaturesPayload({ save_restart_available: true }).saveRestartAvailable).toBe(true);
    expect(normalizeFeaturesPayload({}).saveRestartAvailable).toBe(false);
    expect(normalizeFeaturesPayload({ save_restart_available: false }).saveRestartAvailable).toBe(false);
    expect(normalizeFeaturesPayload({ generic_mode: true, save_restart_available: true }).saveRestartAvailable).toBe(false);
  });
});
