import type { CSSProperties } from 'react';

/** Neurons per layer, left to right. */
const LAYERS = [3, 4, 4, 2];
const W = 168;
const H = 72;

const x = (layer: number) => 10 + (layer * (W - 20)) / (LAYERS.length - 1);
const y = (layer: number, i: number) => ((i + 1) * H) / (LAYERS[layer] + 1);

/** True while the newest validation loss is lower than the one before: the model is learning. */
export function isLearning(evals: { val: number }[]): boolean {
  const n = evals.length;
  return n >= 2 && evals[n - 1].val < evals[n - 2].val;
}

/** Decoration while a model trains: pulses travel through a small network of neurons. */
export function NeuronAnim({ state, fast }: { state: 'running' | 'paused' | 'finished'; fast: boolean }) {
  const delay = (layer: number): CSSProperties => ({ animationDelay: `calc(var(--pulse) * ${(layer / LAYERS.length).toFixed(2)})` });
  const links: { key: string; from: number; x1: number; y1: number; x2: number; y2: number }[] = [];
  LAYERS.slice(0, -1).forEach((n, l) => {
    for (let i = 0; i < n; i++)
      for (let j = 0; j < LAYERS[l + 1]; j++) links.push({ key: `${l}-${i}-${j}`, from: l, x1: x(l), y1: y(l, i), x2: x(l + 1), y2: y(l + 1, j) });
  });
  return (
    <svg
      className={`neuron-anim ${state}`}
      aria-hidden="true"
      viewBox={`0 0 ${W} ${H}`}
      width={W}
      height={H}
      style={{ '--pulse': fast ? '1.2s' : '2s' } as CSSProperties}
    >
      {links.map((k) => (
        <line key={k.key} className="link" x1={k.x1} y1={k.y1} x2={k.x2} y2={k.y2} />
      ))}
      {/* A pulse on every third link, each a little out of step, so they read as signals, not a pattern. */}
      {links
        .filter((_, n) => n % 3 === 0)
        .map((k, n) => (
          <line key={`p${k.key}`} className="pulse" pathLength={100} x1={k.x1} y1={k.y1} x2={k.x2} y2={k.y2} style={delay(k.from + (n % 4) * 0.2)} />
        ))}
      {LAYERS.map((n, l) =>
        Array.from({ length: n }, (_, i) => <circle key={`${l}-${i}`} className="node" cx={x(l)} cy={y(l, i)} r={4} style={delay(l)} />),
      )}
    </svg>
  );
}
