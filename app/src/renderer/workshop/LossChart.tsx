import { memo, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { nearest, scaleSeries, type Pad, type Point } from './chart';

export interface ChartSeries {
  name: string;
  color: string;
  points: Point[];
}

/** Series colours in the dataviz categorical order, checked against the chart's surface (--well). */
export const SERIES_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];

const PAD: Pad = { left: 46, right: 14, top: 12, bottom: 40 };

function fmt(n: number): string {
  if (Math.abs(n) >= 1000) return `${Math.round(n / 100) / 10}k`;
  return String(Math.round(n * 1000) / 1000);
}

/** How wide the chart is drawn, so its text keeps its size at every window width. */
function useWidth(): [React.RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  useLayoutEffect(() => {
    const el = ref.current!;
    const measure = () => setWidth(Math.max(240, Math.round(el.clientWidth)));
    measure();
    const seen = new ResizeObserver(measure);
    seen.observe(el);
    return () => seen.disconnect();
  }, []);
  return [ref, width];
}

export const LossChart = memo(function LossChart({
  series,
  height = 300,
  tour,
  label = 'Loss',
  xEnd,
}: {
  series: ChartSeries[];
  height?: number;
  tour?: string;
  /** What the y axis shows. */
  label?: string;
  /** The step the x axis reaches at least. */
  xEnd?: number;
}) {
  const [plot, width] = useWidth();
  const [hoverX, setHoverX] = useState<number | null>(null);
  const { paths, xTicks, yTicks, scale } = useMemo(() => scaleSeries(series, width, height, PAD, xEnd), [series, width, height, xEnd]);
  const empty = series.every((s) => s.points.length === 0);

  /** Every step that has a point. Only made when the mouse is over the chart. */
  const steps = useRef<{ of: ChartSeries[]; xs: number[] } | null>(null);
  function onMove(ev: React.MouseEvent<SVGSVGElement>) {
    if (empty) return;
    if (steps.current?.of !== series) {
      const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
      steps.current = { of: series, xs };
    }
    const px = ev.clientX - ev.currentTarget.getBoundingClientRect().left;
    const from = scale.x(0);
    const perStep = scale.x(1) - from;
    setHoverX(nearest(steps.current.xs, (px - from) / perStep));
  }

  const hovered =
    hoverX === null
      ? []
      : series
          .map((s) => ({ s, p: s.points.find((p) => p.x === hoverX && Number.isFinite(p.y)) }))
          .filter((h): h is { s: ChartSeries; p: Point } => h.p !== undefined);
  const tipX = hoverX === null ? 0 : scale.x(hoverX);
  const bottom = height - PAD.bottom;

  return (
    <figure className="loss-chart" data-tour={tour}>
      {series.length >= 2 && (
        <ul className="legend" aria-label="Legend">
          {series.map((s) => (
            <li key={s.name}>
              <span className="swatch" style={{ background: s.color }} aria-hidden="true" />
              {s.name}
            </li>
          ))}
        </ul>
      )}
      <div className="plot" ref={plot} style={{ height }}>
        <svg
          viewBox={`0 0 ${width} ${height}`}
          width={width}
          height={height}
          role="img"
          aria-label={`${label} by step`}
          onMouseMove={onMove}
          onMouseLeave={() => setHoverX(null)}
        >
          {yTicks.map((t) => (
            <g key={`y${t}`}>
              <line className="grid" x1={PAD.left} x2={width - PAD.right} y1={scale.y(t)} y2={scale.y(t)} />
              <text className="tick" x={PAD.left - 8} y={scale.y(t)} textAnchor="end" dominantBaseline="middle">
                {fmt(t)}
              </text>
            </g>
          ))}
          {!empty &&
            xTicks.map((t) => (
              <g key={`x${t}`}>
                <line className="axis" x1={scale.x(t)} x2={scale.x(t)} y1={bottom} y2={bottom + 5} />
                <text className="tick" x={scale.x(t)} y={bottom + 18} textAnchor="middle">
                  {fmt(t)}
                </text>
              </g>
            ))}
          <line className="axis" x1={PAD.left} x2={width - PAD.right} y1={bottom} y2={bottom} />
          <text className="axis-label" x={(PAD.left + width - PAD.right) / 2} y={height - 5} textAnchor="middle">
            Step
          </text>
          <text className="axis-label" transform={`translate(12 ${(PAD.top + bottom) / 2}) rotate(-90)`} textAnchor="middle">
            {label}
          </text>
          {series.map((s, i) => (
            <path
              key={s.name}
              className="series"
              d={paths[i]}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeLinejoin="round"
              strokeLinecap="round"
            >
              <title>{s.name}</title>
            </path>
          ))}
          {hoverX !== null && (
            <g className="crosshair">
              <line x1={tipX} x2={tipX} y1={PAD.top} y2={bottom} />
              {hovered.map(({ s, p }) => (
                <circle key={s.name} cx={tipX} cy={scale.y(p.y)} r={4} fill={s.color} stroke="var(--well)" strokeWidth={2} />
              ))}
            </g>
          )}
        </svg>
        {hoverX !== null && hovered.length > 0 && (
          <div
            className="chart-tip"
            role="status"
            style={tipX > width / 2 ? { right: width - tipX + 12 } : { left: tipX + 12 }}
          >
            <div className="tip-step">Step {hoverX}</div>
            {hovered.map(({ s, p }) => (
              <div key={s.name} className="tip-row">
                <span className="swatch" style={{ background: s.color }} aria-hidden="true" />
                <span>{s.name}</span>
                <span className="tip-value">{p.y.toFixed(3)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </figure>
  );
});
