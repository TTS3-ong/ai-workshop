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

/** One shared domain for every series: x from the smallest step, y from 0 at the bottom. */
export function makeScale(series: { points: Point[] }[], width: number, height: number, pad: number): Scale & { xMin: number } {
  const pts = series.flatMap((s) => s.points.filter(finite));
  const xMin = pts.length ? Math.min(...pts.map((p) => p.x)) : 0;
  const xMaxRaw = pts.length ? Math.max(...pts.map((p) => p.x)) : 1;
  const xMax = xMaxRaw > xMin ? xMaxRaw : xMin + 1;
  const yMax = pts.length ? Math.max(...pts.map((p) => p.y), 0) || 1 : 1;
  const w = width - 2 * pad;
  const h = height - 2 * pad;
  return {
    x: (v) => pad + ((v - xMin) / (xMax - xMin)) * w,
    y: (v) => pad + h - (v / yMax) * h,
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
  pad: number,
): { paths: string[]; xTicks: number[]; yTicks: number[] } {
  const sc = makeScale(series, width, height, pad);
  const r = (n: number) => Math.round(n * 100) / 100;
  const paths = series.map((s) =>
    s.points
      .filter(finite)
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${r(sc.x(p.x))},${r(sc.y(p.y))}`)
      .join(' '),
  );
  const xTicks = niceTicks(sc.xMax).filter((t) => t >= sc.xMin);
  return { paths, xTicks: xTicks.length > 1 ? xTicks : [sc.xMin, sc.xMax], yTicks: niceTicks(sc.yMax) };
}
