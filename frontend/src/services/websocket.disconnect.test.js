import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../utils/runtimeConfig', () => ({ getDesktopApiToken: () => 'desktop-token' }));

class FakeWebSocket {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSED = 3;
  static instances = [];

  constructor(url) {
    this.url = url;
    this.readyState = FakeWebSocket.CONNECTING;
    this.closed = false;
    FakeWebSocket.instances.push(this);
  }

  send() {}

  close() {
    this.closed = true;
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.();
  }

  open() {
    this.readyState = FakeWebSocket.OPEN;
    this.onopen?.();
  }
}

describe('WebSocket disconnect (Save & Restart)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.resetModules();
    FakeWebSocket.instances = [];
    vi.stubGlobal('WebSocket', FakeWebSocket);
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('closes the socket without letting its close handler schedule a reconnect', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, json: async () => ({ ticket: 't1' }) })));
    const { websocket: service } = await import('./websocket.js');
    await service.connect();
    const socket = FakeWebSocket.instances[0];
    socket.open();

    service.disconnect();
    expect(socket.closed).toBe(true);
    expect(socket.onclose).toBeNull();
    expect(socket.onmessage).toBeNull();
    await vi.advanceTimersByTimeAsync(10_000);
    expect(FakeWebSocket.instances).toHaveLength(1);
    expect(service.reconnectTimer).toBeNull();
  });

  it('does not reconnect when a ticket request fails after a disconnect', async () => {
    let failTicket;
    vi.stubGlobal('fetch', vi.fn(() => new Promise((_resolve, reject) => { failTicket = reject; })));
    const { websocket: service } = await import('./websocket.js');
    const connecting = service.connect();
    service.disconnect();
    failTicket(new Error('backend closing'));
    await connecting;
    await vi.advanceTimersByTimeAsync(10_000);
    expect(service.reconnectTimer).toBeNull();
    expect(FakeWebSocket.instances).toHaveLength(0);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('still retries a failed ticket request when nothing disconnected', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => ({ ok: false, status: 503 })));
    const { websocket: service } = await import('./websocket.js');
    await service.connect();
    expect(service.reconnectTimer).not.toBeNull();
    service.disconnect();
  });
});
