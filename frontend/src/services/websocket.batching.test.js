import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

class FakeWebSocket {
  static OPEN = 1;
  static instances = [];

  constructor(url) {
    this.url = url;
    this.readyState = 0;
    FakeWebSocket.instances.push(this);
  }

  send() {}

  close() {}

  receive(type, data) {
    this.onmessage({ data: JSON.stringify({ type, data, timestamp: '2026-12-18T09:00:00Z' }) });
  }
}

describe('WebSocket message batching', () => {
  let websocket;
  let MESSAGE_BATCH_DELAY_MS;

  beforeEach(async () => {
    vi.resetModules();
    vi.useFakeTimers();
    window.localStorage.clear();
    FakeWebSocket.instances = [];
    vi.stubGlobal('WebSocket', FakeWebSocket);
    ({ websocket, MESSAGE_BATCH_DELAY_MS } = await import('./websocket'));
    await websocket.connect();
  });

  afterEach(() => {
    websocket.disconnect();
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('delivers a backlog of messages together, in order, after a short wait', () => {
    const socket = FakeWebSocket.instances[0];
    const received = [];
    websocket.on('activity', (data) => received.push(data.n));

    for (let n = 1; n <= 500; n += 1) socket.receive('activity', { n });
    expect(received).toEqual([]);

    vi.advanceTimersByTime(MESSAGE_BATCH_DELAY_MS);
    expect(received).toEqual(Array.from({ length: 500 }, (_, index) => index + 1));
    expect(vi.getTimerCount()).toBe(0);
  });

  it('keeps delivering the batch when one listener throws', () => {
    const socket = FakeWebSocket.instances[0];
    const received = [];
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
    websocket.on('bad', () => { throw new Error('listener bug'); });
    websocket.on('good', (data) => received.push(data.n));

    socket.receive('bad', {});
    socket.receive('good', { n: 1 });
    vi.advanceTimersByTime(MESSAGE_BATCH_DELAY_MS);

    expect(received).toEqual([1]);
    expect(consoleError).toHaveBeenCalled();
    consoleError.mockRestore();
  });

  it('delivers waiting messages before a new connection is announced', () => {
    const socket = FakeWebSocket.instances[0];
    const order = [];
    websocket.on('activity', () => order.push('activity'));
    websocket.on('connected', () => order.push('connected'));

    socket.receive('activity', {});
    socket.onopen();
    expect(order).toEqual(['activity', 'connected']);
  });

  it('does not deliver a queued live proof event that replay already showed', async () => {
    const socket = FakeWebSocket.instances[0];
    const received = [];
    websocket.on('proof_run_round_started', (data) => received.push(data));
    const event = { proof_run_id: 'run-a', proof_run_activity_sequence: 1 };

    socket.receive('proof_run_round_started', event);
    const { acceptLiveProofRunActivity } = await import('../utils/proofRunActivityRecovery');
    // Replay delivered sequence 1 before the live copy was flushed.
    expect(acceptLiveProofRunActivity(event)).toBe(true);
    vi.advanceTimersByTime(MESSAGE_BATCH_DELAY_MS);

    expect(received).toEqual([]);
  });

  it('delivers waiting messages when the connection closes', () => {
    const socket = FakeWebSocket.instances[0];
    const received = [];
    websocket.on('activity', (data) => received.push(data.n));

    socket.receive('activity', { n: 7 });
    socket.onclose();
    expect(received).toEqual([7]);
  });
});
