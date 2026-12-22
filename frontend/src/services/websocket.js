/**
 * WebSocket service for real-time updates
 */
import { getDesktopApiToken } from '../utils/runtimeConfig';
import { acceptLiveProofRunActivity } from '../utils/proofRunActivityRecovery';

// Messages that arrive close together are handed to listeners in one task, so
// React renders them (and the Live Activity feeds save themselves) once. After
// a long time with the screen off, a frozen tab receives every message it
// missed at once; delivered one per task, each would redraw and re-save a
// feed of thousands of rows, and the feed would visibly crawl to the end.
export const MESSAGE_BATCH_DELAY_MS = 50;

class WebSocketService {
  constructor() {
    this.ws = null;
    this.listeners = new Map();
    this.reconnectInterval = 3000;
    this.reconnectTimer = null;
    this.connectAttempt = 0;
    this.pendingMessages = [];
    this.flushTimer = null;
  }

  async connect() {
    if (
      this.ws
      && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }
    const attemptId = ++this.connectAttempt;
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsPath = import.meta.env.VITE_MOTO_WS_PATH || '/ws';
    const wsUrl = new URL(`${protocol}//${window.location.host}${wsPath}`);
    const desktopApiToken = getDesktopApiToken();
    if (desktopApiToken) {
      try {
        const response = await fetch('/api/ws-ticket', { method: 'POST' });
        if (!response.ok) {
          throw new Error(`WebSocket ticket request failed: ${response.status}`);
        }
        const payload = await response.json();
        if (!payload.ticket) {
          throw new Error('WebSocket ticket response did not include a ticket');
        }
        wsUrl.searchParams.set('ticket', payload.ticket);
      } catch (error) {
        console.error('Failed to create WebSocket ticket:', error);
        // A disconnect while the ticket was requested cancels this attempt.
        if (attemptId === this.connectAttempt) this.scheduleReconnect();
        return;
      }
    }

    if (attemptId !== this.connectAttempt) {
      return;
    }
    
    this.ws = new WebSocket(wsUrl.toString());
    
    this.ws.onopen = () => {
      console.log('WebSocket connected');
      // Anything from the previous connection reaches listeners first.
      this.flushMessages();
      if (this.reconnectTimer) {
        clearTimeout(this.reconnectTimer);
        this.reconnectTimer = null;
      }
      this.emit('connected', { timestamp: new Date().toISOString() });
      
      // Start ping/pong
      this.startHeartbeat();
    };
    
    this.ws.onmessage = (event) => {
      // Ignore ping/pong messages
      if (event.data === 'pong' || event.data === 'ping') {
        return;
      }
      
      try {
        const message = JSON.parse(event.data);
        // Include server timestamp in the data if available
        const dataWithTimestamp = message.timestamp
          ? { ...message.data, _serverTimestamp: message.timestamp }
          : message.data;
        this.pendingMessages.push({ type: message.type, data: dataWithTimestamp });
        this.scheduleFlush();
      } catch (e) {
        console.error('Failed to parse WebSocket message:', e);
      }
    };
    
    this.ws.onerror = (error) => {
      console.error('WebSocket error:', error);
    };
    
    this.ws.onclose = () => {
      console.log('WebSocket disconnected');
      this.flushMessages();
      this.stopHeartbeat();
      this.scheduleReconnect();
    };
  }

  scheduleFlush() {
    if (this.flushTimer !== null) return;
    this.flushTimer = setTimeout(() => this.flushMessages(), MESSAGE_BATCH_DELAY_MS);
  }

  /** Hand every received message to its listeners, in arrival order, in this task. */
  flushMessages() {
    if (this.flushTimer !== null) {
      clearTimeout(this.flushTimer);
      this.flushTimer = null;
    }
    while (this.pendingMessages.length) {
      const batch = this.pendingMessages;
      this.pendingMessages = [];
      batch.forEach(({ type, data }) => {
        // Proof-run activity may already have been replayed after a resume.
        // Checked at delivery, so the saved replay position never runs ahead
        // of what the feeds were actually given.
        if (!acceptLiveProofRunActivity(data)) return;
        try {
          this.emit(type, data);
        } catch (e) {
          // One failing listener must not drop the rest of the batch.
          console.error(`WebSocket listener failed for ${type}:`, e);
        }
      });
    }
  }

  startHeartbeat() {
    this.heartbeatTimer = setInterval(() => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send('ping');
      }
    }, 30000); // Ping every 30 seconds
  }

  stopHeartbeat() {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  scheduleReconnect() {
    if (this.reconnectTimer) return;
    
    this.reconnectTimer = setTimeout(() => {
      // Release the handle before reconnecting: a failed attempt (ticket
      // request error, socket closed before open) must be able to arm the
      // next retry instead of finding this stale timer and giving up.
      this.reconnectTimer = null;
      console.log('Attempting to reconnect...');
      this.connect();
    }, this.reconnectInterval);
  }

  disconnect() {
    this.connectAttempt += 1;
    this.flushMessages();
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    
    this.stopHeartbeat();
    
    if (this.ws) {
      // A deliberate disconnect must not schedule a reconnect from the closing socket.
      this.ws.onclose = null;
      this.ws.onerror = null;
      this.ws.onmessage = null;
      this.ws.onopen = null;
      this.ws.close();
      this.ws = null;
    }
  }

  on(eventType, callback) {
    if (!this.listeners.has(eventType)) {
      this.listeners.set(eventType, []);
    }
    this.listeners.get(eventType).push(callback);
    
    // Return unsubscribe function
    return () => {
      const callbacks = this.listeners.get(eventType);
      if (callbacks) {
        const index = callbacks.indexOf(callback);
        if (index > -1) {
          callbacks.splice(index, 1);
        }
      }
    };
  }

  off(eventType, callback) {
    const callbacks = this.listeners.get(eventType);
    if (callbacks) {
      const index = callbacks.indexOf(callback);
      if (index > -1) {
        callbacks.splice(index, 1);
      }
    }
  }

  emit(eventType, data) {
    const callbacks = this.listeners.get(eventType);
    if (callbacks) {
      callbacks.forEach(callback => callback(data));
    }
  }
}

export const websocket = new WebSocketService();

