import React, { useRef } from 'react';
import { render } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import useScrollToNewestActivity, { newestActivityKey } from './useScrollToNewestActivity';

function Feed({ items }) {
  const ref = useRef(null);
  useScrollToNewestActivity(ref, items);
  return <div data-testid="feed" ref={ref} />;
}

const row = (n) => ({ activityIdentity: `row-${n}`, message: `row ${n}` });

describe('useScrollToNewestActivity', () => {
  it('scrolls to the newest row when a full feed drops its oldest row', () => {
    const full = Array.from({ length: 5 }, (_, n) => row(n));
    const { getByTestId, rerender } = render(<Feed items={full} />);
    const feed = getByTestId('feed');
    Object.defineProperty(feed, 'scrollHeight', { configurable: true, value: 900 });

    feed.scrollTop = 100;
    rerender(<Feed items={[...full.slice(1), row(5)]} />);
    expect(feed.scrollTop).toBe(900);
  });

  it('leaves the reader where they are when no row arrived', () => {
    const items = [row(1)];
    const { getByTestId, rerender } = render(<Feed items={items} />);
    const feed = getByTestId('feed');
    feed.scrollTop = 40;
    rerender(<Feed items={[...items]} />);
    expect(feed.scrollTop).toBe(40);
  });

  it('has no newest row for an empty feed', () => {
    expect(newestActivityKey([])).toBe('');
    expect(newestActivityKey(undefined)).toBe('');
  });
});
