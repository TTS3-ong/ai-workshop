import { useRef, useState } from 'react';
import { makeScale, scaleSeries, type Point } from './chart';

export interface ChartSeries {
  name: string;
  color: string;
  points: Point[];
}

/** Series colours from the dataviz dark categorical order, checked against the #1d2533 panel. */
export const SERIES_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];

const WIDTH = 640;
const PAD = 40;

function fmt(n: number): string {
  if (Math.abs(n) >= 1000) return `${Math.round(n / 100) / 10}k`;
  return String(Math.round(n * 1000) / 1000);
}

export function LossChart({ series, height = 260 }: { series: ChartSeries[]; height?: number }) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [hoverX, setHoverX] = useState<number | null>(null);
  const { paths, xTicks, yTicks } = scaleSeries(series, WIDTH, height, PAD);
  const sc = makeScale(series, WIDTH, height, PAD);
  const allX = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
  const empty = allX.length === 0;

  function onMove(ev: React.MouseEvent<SVGSVGElement>) {
    const svg = svgRef.current;
    if (!svg || empty) return;
    const box = svg.getBoundingClientRect();
    const px = ((ev.clientX - box.left) / box.width) * WIDTH;
    let best = allX[0];
    for (const x of allX) if (Math.abs(sc.x(x) - px) < Math.abs(sc.x(best) - px)) best = x;
    setHoverX(best);
  }

  const hovered =
    hoverX === null
      ? []
      : series
          .map((s) => ({ s, p: s.points.find((p) => p.x === hoverX && Number.isFinite(p.y)) }))
          .filter((h): h is { s: ChartSeries; p: Point } => h.p !== undefined);
  const tipLeft = hoverX !== null && sc.x(hoverX) > WIDTH / 2;

  return (
    <figure className="loss-chart">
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
      <div className="plot">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${WIDTH} ${height}`}
          role="img"
          aria-label="Loss by step"
          onMouseMove={onMove}
          onMouseLeave={() => setHoverX(null)}
        >
          {yTicks.map((t) => (
            <g key={`y${t}`}>
              <line className="grid" x1={PAD} x2={WIDTH - PAD} y1={sc.y(t)} y2={sc.y(t)} />
              <text className="tick" x={PAD - 6} y={sc.y(t)} textAnchor="end" dominantBaseline="middle">
                {fmt(t)}
              </text>
            </g>
          ))}
          {!empty &&
            xTicks.map((t) => (
              <text key={`x${t}`} className="tick" x={sc.x(t)} y={height - PAD + 16} textAnchor="middle">
                {fmt(t)}
              </text>
            ))}
          <line className="axis" x1={PAD} x2={WIDTH - PAD} y1={height - PAD} y2={height - PAD} />
          <text className="axis-label" x={WIDTH / 2} y={height - 4} textAnchor="middle">
            Step
          </text>
          <text className="axis-label" transform={`translate(12 ${height / 2}) rotate(-90)`} textAnchor="middle">
            Loss
          </text>
          {series.map((s, i) => (
            <path key={s.name} d={paths[i]} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round">
              <title>{s.name}</title>
            </path>
          ))}
          {hoverX !== null && (
            <g className="crosshair">
              <line x1={sc.x(hoverX)} x2={sc.x(hoverX)} y1={PAD} y2={height - PAD} />
              {hovered.map(({ s, p }) => (
                <circle key={s.name} cx={sc.x(p.x)} cy={sc.y(p.y)} r={4} fill={s.color} stroke="var(--panel)" strokeWidth={2} />
              ))}
            </g>
          )}
        </svg>
        {hoverX !== null && hovered.length > 0 && (
          <div
            className="chart-tip"
            role="status"
            style={
              tipLeft
                ? { right: `${100 - (sc.x(hoverX) / WIDTH) * 100}%`, marginRight: 12 }
                : { left: `${(sc.x(hoverX) / WIDTH) * 100}%`, marginLeft: 12 }
            }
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
}
