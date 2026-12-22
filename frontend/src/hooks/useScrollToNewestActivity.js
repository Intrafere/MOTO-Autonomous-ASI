import { useEffect, useRef } from 'react';

/** Identity of a feed's newest row: changes whenever a row is appended, even at the row cap. */
export function newestActivityKey(items = []) {
  const count = items?.length || 0;
  if (!count) return '';
  const last = items[count - 1] || {};
  return `${count}:${last.activityIdentity || last.fullTimestamp || last.timestamp || ''}:${last.event || last.type || ''}:${last.message || ''}`;
}

/**
 * Keep a Live Activity feed scrolled to its newest row whenever rows arrive.
 * Keyed on the newest row rather than the row count, which stops growing once
 * a feed reaches its cap after a long run.
 */
export default function useScrollToNewestActivity(containerRef, items) {
  const newestKey = newestActivityKey(items);
  const previousKeyRef = useRef('');
  useEffect(() => {
    if (newestKey && newestKey !== previousKeyRef.current && containerRef.current) {
      containerRef.current.scrollTop = containerRef.current.scrollHeight;
    }
    previousKeyRef.current = newestKey;
  }, [containerRef, newestKey]);
}
