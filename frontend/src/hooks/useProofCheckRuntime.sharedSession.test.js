import { afterEach, expect, test, vi } from 'vitest';

const { api } = vi.hoisted(() => ({ api: { getCurrentSession: vi.fn() } }));

vi.mock('../services/api', async (importOriginal) => {
  const actual = await importOriginal();
  return { ...actual, autonomousAPI: api };
});

function deferred() {
  let resolve;
  const promise = new Promise((res) => { resolve = res; });
  return { promise, resolve };
}

afterEach(() => {
  api.getCurrentSession.mockReset();
  vi.resetModules();
});

test('a forced refresh starts its own request and an older answer is never published', async () => {
  const { refreshSharedSession } = await import('./useProofCheckRuntime');
  const first = deferred();
  const second = deferred();
  api.getCurrentSession
    .mockReturnValueOnce(first.promise)
    .mockReturnValueOnce(second.promise);

  const stale = refreshSharedSession();
  await Promise.resolve();
  const forced = refreshSharedSession({ force: true });
  await Promise.resolve();
  expect(api.getCurrentSession).toHaveBeenCalledTimes(2);

  second.resolve({ is_active: true, session_id: 'NEW' });
  await expect(forced).resolves.toBe('NEW');
  first.resolve({ is_active: true, session_id: 'OLD' });
  await expect(stale).resolves.toBe('NEW');
  // The settled value is the newer session, not the late older answer.
  api.getCurrentSession.mockResolvedValueOnce({ is_active: true, session_id: 'NEW' });
  await expect(refreshSharedSession()).resolves.toBe('NEW');
});

test('a late older answer after the forced one is still not published', async () => {
  const { refreshSharedSession } = await import('./useProofCheckRuntime');
  const first = deferred();
  const second = deferred();
  api.getCurrentSession
    .mockReturnValueOnce(first.promise)
    .mockReturnValueOnce(second.promise);

  const stale = refreshSharedSession();
  await Promise.resolve();
  const forced = refreshSharedSession({ force: true });
  await Promise.resolve();
  first.resolve({ is_active: true, session_id: 'OLD' });
  second.resolve({ is_active: true, session_id: 'NEW' });
  await expect(stale).resolves.toBe('NEW');
  await expect(forced).resolves.toBe('NEW');
});

test('an unforced refresh reuses the request in flight', async () => {
  const { refreshSharedSession } = await import('./useProofCheckRuntime');
  const first = deferred();
  api.getCurrentSession.mockReturnValueOnce(first.promise);
  const a = refreshSharedSession();
  const b = refreshSharedSession();
  first.resolve({ is_active: true, session_id: 'S1' });
  await expect(a).resolves.toBe('S1');
  await expect(b).resolves.toBe('S1');
  expect(api.getCurrentSession).toHaveBeenCalledTimes(1);
});
