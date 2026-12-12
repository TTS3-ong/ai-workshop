import { describe, expect, test } from 'vitest';
import { scaleSeries } from '../../src/renderer/workshop/chart';

function coords(d: string): [number, number][] {
  return [...d.matchAll(/[ML]\s*([\d.-]+)[ ,]([\d.-]+)/g)].map((m) => [Number(m[1]), Number(m[2])]);
}

describe('scaleSeries', () => {
  test('two series share one x and y domain with 0 at the bottom', () => {
    const { paths, xTicks, yTicks } = scaleSeries(
      [
        { points: [{ x: 0, y: 4 }, { x: 10, y: 2 }] },
        { points: [{ x: 5, y: 2 }, { x: 20, y: 1 }] },
      ],
      220,
      120,
      10,
    );
    const a = coords(paths[0]);
    const b = coords(paths[1]);
    // x domain 0..20 over 10..210; y domain 0..4 over 110..10
    expect(a[0]).toEqual([10, 10]);
    expect(a[1]).toEqual([110, 60]);
    expect(b[0]).toEqual([60, 60]);
    expect(b[1]).toEqual([210, 85]);
    expect(xTicks.length).toBeGreaterThan(1);
    expect(yTicks[0]).toBe(0);
  });

  test('non-finite points are skipped', () => {
    const { paths } = scaleSeries(
      [{ points: [{ x: 0, y: 1 }, { x: 1, y: NaN }, { x: 2, y: 1 }] }],
      220,
      120,
      10,
    );
    expect(coords(paths[0])).toHaveLength(2);
  });

  test('an empty series gives an empty path', () => {
    const { paths } = scaleSeries([{ points: [] }, { points: [{ x: 0, y: 1 }, { x: 1, y: 2 }] }], 220, 120, 10);
    expect(paths[0]).toBe('');
    expect(paths[1]).not.toBe('');
  });

  test('hundreds of thousands of points do not overflow the call stack', () => {
    const points = Array.from({ length: 300_000 }, (_, i) => ({ x: i, y: 1 + (i % 7) }));
    expect(() => scaleSeries([{ points }], 220, 120, 10)).not.toThrow();
  });
});
