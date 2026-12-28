export interface Point {
  x: number;
  y: number;
}

/** About `count` round tick values covering 0..max. */
export function niceTicks(max: number, count = 5): number[] {
  if (!(max > 0)) return [0, 1];
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const ticks: number[] = [];
  for (let v = 0; v <= max + step * 1e-9; v += step) ticks.push(Number(v.toPrecision(12)));
  return ticks;
}

function finite(p: Point): boolean {
  return typeof p.x === 'number' && typeof p.y === 'number' && Number.isFinite(p.x) && Number.isFinite(p.y);
}

export interface Scale {
  x: (v: number) => number;
  y: (v: number) => number;
  xMax: number;
  yMax: number;
}

/** The room around the plot, in pixels. */
export interface Pad {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

const sides = (pad: number | Pad): Pad => (typeof pad === 'number' ? { left: pad, right: pad, top: pad, bottom: pad } : pad);

/**
 * One shared domain for every series: x from the smallest step, y from 0 at the bottom.
 * With `xEnd` the x axis reaches at least that far, so a line that still grows has room to grow into.
 */
export function makeScale(
  series: { points: Point[] }[],
  width: number,
  height: number,
  pad: number | Pad,
  xEnd = -Infinity,
): Scale & { xMin: number } {
  // Loops, not Math.min(...array): spreading a very long series overflows the call stack.
  let xMin = Infinity;
  let xMaxRaw = -Infinity;
  let yMaxRaw = 0;
  for (const s of series) {
    for (const p of s.points) {
      if (!finite(p)) continue;
      if (p.x < xMin) xMin = p.x;
      if (p.x > xMaxRaw) xMaxRaw = p.x;
      if (p.y > yMaxRaw) yMaxRaw = p.y;
    }
  }
  if (xMin === Infinity) {
    xMin = 0;
    xMaxRaw = 1;
  }
  xMaxRaw = Math.max(xMaxRaw, xEnd);
  const xMax = xMaxRaw > xMin ? xMaxRaw : xMin + 1;
  const yMax = yMaxRaw || 1;
  const p = sides(pad);
  const w = width - p.left - p.right;
  const h = height - p.top - p.bottom;
  return {
    x: (v) => p.left + ((v - xMin) / (xMax - xMin)) * w,
    y: (v) => p.top + h - (v / yMax) * h,
    xMin,
    xMax,
    yMax,
  };
}

/** SVG path strings for each series in one shared domain; non-finite points are skipped. */
export function scaleSeries(
  series: { points: Point[] }[],
  width: number,
  height: number,
  pad: number | Pad,
  xEnd?: number,
): { paths: string[]; xTicks: number[]; yTicks: number[]; scale: Scale } {
  const sc = makeScale(series, width, height, pad, xEnd);
  const r = (n: number) => Math.round(n * 100) / 100;
  const paths = series.map((s) => {
    let d = '';
    for (const p of s.points) if (finite(p)) d += `${d === '' ? 'M' : ' L'}${r(sc.x(p.x))},${r(sc.y(p.y))}`;
    return d;
  });
  const xTicks = niceTicks(sc.xMax).filter((t) => t >= sc.xMin);
  return { paths, xTicks: xTicks.length > 1 ? xTicks : [sc.xMin, sc.xMax], yTicks: niceTicks(sc.yMax), scale: sc };
}

/**
 * Where the x axis of a run that still trains ends: it grows in a few jumps up to the last step,
 * so the line moves on in place instead of being squeezed together at every step.
 */
export function axisEnd(step: number, maxSteps: number): number {
  for (const part of [1 / 16, 1 / 8, 1 / 4, 1 / 2]) if (step <= maxSteps * part) return maxSteps * part;
  return maxSteps;
}

/** The value in an ascending list that is closest to `x`. */
export function nearest(sorted: number[], x: number): number {
  let lo = 0;
  let hi = sorted.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo > 0 && x - sorted[lo - 1] <= sorted[lo] - x ? sorted[lo - 1] : sorted[lo];
}
