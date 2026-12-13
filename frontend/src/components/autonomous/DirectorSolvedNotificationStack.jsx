import React from 'react';

const GOAL_MAX_CHARS = 160;
const GOLD = '#ffd65c';

const shorten = (text) => {
  const value = String(text || '').replace(/\s+/g, ' ').trim();
  return value.length > GOAL_MAX_CHARS ? `${value.slice(0, GOAL_MAX_CHARS - 1).trimEnd()}…` : value;
};

const formatTime = (iso) => {
  const time = Date.parse(iso || '');
  return Number.isFinite(time) ? new Date(time).toLocaleString() : '';
};

// Stable dismissal key for one solved goal: the Director run (its start time,
// or a hash of the goal) plus the solved time.
export const directorSolvedKey = (director) => {
  if (!director?.solved || !director.solved_at) return '';
  let run = director.started_at || '';
  if (!run) {
    let hash = 0;
    for (const char of String(director.goal || '')) {
      hash = (hash * 31 + char.charCodeAt(0)) | 0;
    }
    run = `goal${(hash >>> 0).toString(36)}`;
  }
  return `director_solved:${run}:${director.solved_at}`;
};

/** Persistent gold popup when the 24/7 Director verifies the research goal is solved. */
export default function DirectorSolvedNotificationStack({ notifications, onDismiss, onOpen }) {
  if (!notifications || notifications.length === 0) return null;

  return (
    <div
      style={{
        flex: '0 0 auto',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'flex-end',
        gap: 8,
        padding: 4,
        pointerEvents: 'auto',
      }}
      aria-label="Research goal notifications"
      aria-live="polite"
    >
      {notifications.map((notification) => (
        <div
          key={notification.key}
          role="button"
          tabIndex={0}
          onClick={() => onOpen(notification)}
          onKeyDown={(event) => {
            // Keys pressed on the dismiss button belong to that button.
            if (event.target !== event.currentTarget) return;
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault();
              onOpen(notification);
            }
          }}
          style={{
            width: 360,
            textAlign: 'left',
            borderRadius: 16,
            border: `2px solid ${GOLD}`,
            background: 'linear-gradient(135deg, rgba(58, 44, 8, 0.97), rgba(20, 18, 30, 0.97))',
            boxShadow: `0 16px 36px rgba(0, 0, 0, 0.4), 0 0 18px rgba(255, 214, 92, 0.45), inset 0 0 0 1px rgba(255, 194, 57, 0.25)`,
            padding: '16px 16px 14px',
            color: '#f8fafc',
            cursor: 'pointer',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, alignItems: 'flex-start' }}>
            <div style={{ flex: '1 1 auto', minWidth: 0 }}>
              <div
                style={{
                  fontSize: 15,
                  fontWeight: 800,
                  color: GOLD,
                  marginBottom: 6,
                }}
              >
                ★ Research goal solved
              </div>
              {notification.goal && (
                <div
                  style={{ fontSize: 13, lineHeight: 1.45, color: '#f1e9cf', overflowWrap: 'anywhere' }}
                  title={notification.goal}
                >
                  {shorten(notification.goal)}
                </div>
              )}
              <div style={{ marginTop: 8, fontSize: 11, color: '#cbd5e1' }}>
                {notification.solved_at ? `Verified ${formatTime(notification.solved_at)}. ` : ''}
                Click to view the solution.
              </div>
            </div>
            <button
              type="button"
              aria-label="Dismiss research goal notification"
              onClick={(event) => {
                event.stopPropagation();
                onDismiss(notification.key);
              }}
              style={{
                border: 'none',
                background: 'transparent',
                color: '#cbd5e1',
                cursor: 'pointer',
                fontSize: 18,
                lineHeight: 1,
                padding: 4,
                margin: -4,
                flex: '0 0 auto',
              }}
            >
              x
            </button>
          </div>
        </div>
      ))}
    </div>
  );
}
