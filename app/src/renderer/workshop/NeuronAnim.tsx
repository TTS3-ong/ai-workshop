import type { CSSProperties } from 'react';

/** Neurons per layer, left to right. */
const LAYERS = [3, 4, 4, 2];
const W = 132;
const H = 56;

const x = (layer: number) => 8 + (layer * (W - 16)) / (LAYERS.length - 1);
const y = (layer: number, i: number) => ((i + 1) * H) / (LAYERS[layer] + 1);

/** True while the newest validation loss is lower than the one before: the model is learning. */
export function isLearning(evals: { val: number }[]): boolean {
  const n = evals.length;
  return n >= 2 && evals[n - 1].val < evals[n - 2].val;
}

const LINKS = LAYERS.slice(0, -1).flatMap((n, l) =>
  Array.from({ length: n }, (_, i) =>
    Array.from({ length: LAYERS[l + 1] }, (_, j) => ({ from: l, x1: x(l), y1: y(l, i), x2: x(l + 1), y2: y(l + 1, j) })),
  ).flat(),
);
// A pulse on every third link, each a little out of step, so they read as signals, not a pattern.
const PULSES = LINKS.filter((_, n) => n % 3 === 0);
const NODES = LAYERS.flatMap((n, l) => Array.from({ length: n }, (_, i) => ({ layer: l, x: x(l), y: y(l, i) })));

const delay = (layer: number) => `calc(var(--pulse) * ${(layer / LAYERS.length).toFixed(2)})`;

/**
 * Decoration while a model trains: pulses travel through a small network of neurons.
 * Only `transform` and `opacity` move, which costs the processor next to nothing while it trains.
 */
export function NeuronAnim({ state, fast }: { state: 'running' | 'paused' | 'finished'; fast: boolean }) {
  return (
    <div className={`neuron-anim ${state}`} aria-hidden="true" style={{ '--pulse': fast ? '1.2s' : '2s', width: W, height: H } as CSSProperties}>
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H}>
        <path className="link" d={LINKS.map((k) => `M${k.x1},${k.y1}L${k.x2},${k.y2}`).join('')} />
      </svg>
      {PULSES.map((k, n) => (
        <i
          key={n}
          className="pulse"
          style={{ left: k.x1, top: k.y1, '--dx': `${k.x2 - k.x1}px`, '--dy': `${k.y2 - k.y1}px`, animationDelay: delay(k.from + (n % 4) * 0.2) } as CSSProperties}
        />
      ))}
      {NODES.map((k, n) => (
        <i key={n} className="node" style={{ left: k.x, top: k.y, animationDelay: delay(k.layer) }} />
      ))}
    </div>
  );
}
