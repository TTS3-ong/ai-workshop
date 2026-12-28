import { describe, expect, test } from 'vitest';
import { axisEnd, makeScale, nearest, scaleSeries } from '../../src/renderer/workshop/chart';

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

test('the axis of a growing run ends in a few jumps, and never before the newest step', () => {
  expect([0, 100, 101, 250, 700, 1600].map((s) => axisEnd(s, 1600))).toEqual([100, 100, 200, 400, 800, 1600]);
  for (let s = 0; s <= 1600; s += 7) expect(axisEnd(s, 1600)).toBeGreaterThanOrEqual(s);
});

test('the axis can reach further than the points', () => {
  const points = [{ x: 0, y: 1 }, { x: 10, y: 1 }];
  expect(makeScale([{ points }], 100, 100, 0, 40).xMax).toBe(40);
  expect(makeScale([{ points }], 100, 100, 0, 5).xMax).toBe(10);
});

test('the crosshair picks the closest step', () => {
  expect([-5, 0, 4, 6, 14, 16, 99].map((x) => nearest([0, 10, 20], x))).toEqual([0, 0, 0, 10, 10, 20, 20]);
});
