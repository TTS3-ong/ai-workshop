export interface Live {
  status: 'created' | 'running' | 'paused' | 'finished' | 'error';
  step: number;
  maxSteps: number;
  losses: { step: number; loss: number }[];
  evals: { step: number; train: number; val: number }[];
  /** Reward learning: the share of right tries in each step (0 to 1). */
  rewards: { step: number; value: number }[];
  /** Reward learning: the share of test sums answered right (0 to 1). */
  accuracy: { step: number; value: number }[];
  samples: { step: number; text: string }[];
  tokensPerSec: number | null;
  secondsPerStep: number | null;
  memoryBytes: number | null;
  error: { message: string; suggestion: string } | null;
}

export interface RunDetail {
  status: Live['status'];
  settings: { train: { max_steps: number } };
  metrics: ({ step: number; train_loss: number; val_loss: number } | { step: number; accuracy: number })[];
  samples: { step: number; text: string }[];
}

/** Rebuild the live view of a saved run from GET /runs/{id}. */
export function liveFromDetail(detail: RunDetail): Live {
  const steps = [...detail.metrics.map((m) => m.step), ...detail.samples.map((s) => s.step)];
  const evals = detail.metrics.flatMap((m) => ('accuracy' in m ? [] : [{ step: m.step, train: m.train_loss, val: m.val_loss }]));
  return {
    status: detail.status,
    step: steps.length ? Math.max(...steps) : 0,
    maxSteps: detail.settings.train.max_steps,
    // The loss of every step is only sent live; of a saved run the training loss of each check is known.
    losses: evals.map((e) => ({ step: e.step, loss: e.train })),
    evals,
    rewards: [],
    accuracy: detail.metrics.flatMap((m) => ('accuracy' in m ? [{ step: m.step, value: m.accuracy }] : [])),
    samples: detail.samples.map((s) => ({ step: s.step, text: s.text })),
    tokensPerSec: null,
    secondsPerStep: null,
    memoryBytes: null,
    error: null,
  };
}

/** The live loss series is thinned to at most this many points, so a long run stays light to draw. */
export const MAX_LOSS_POINTS = 2000;

/** The series with `added` at its end; every other point (never the newest) is dropped when it grew too long. */
function append<T>(points: T[], added: T[]): T[] {
  if (added.length === 0) return points;
  let all = points.concat(added);
  while (all.length > MAX_LOSS_POINTS) all = all.filter((_, i) => i % 2 === 0 || i === all.length - 1);
  return all;
}

type RunEvent = { type: string; [k: string]: unknown };

/** Apply several training steps at once: they arrive far faster than a screen can show them. */
export function reduceSteps(s: Live, events: RunEvent[]): Live {
  if (events.length === 0) return s;
  const losses: Live['losses'] = [];
  const rewards: Live['rewards'] = [];
  let { step, tokensPerSec, secondsPerStep, memoryBytes } = s;
  for (const e of events) {
    step = Number(e.step);
    if (typeof e.tokens_per_sec === 'number') tokensPerSec = e.tokens_per_sec;
    if (typeof e.seconds_per_step === 'number') secondsPerStep = e.seconds_per_step;
    if (typeof e.memory_bytes === 'number') memoryBytes = e.memory_bytes;
    if (typeof e.reward === 'number') rewards.push({ step, value: e.reward });
    else losses.push({ step, loss: Number(e.loss) });
  }
  return {
    ...s,
    status: 'running',
    step,
    tokensPerSec,
    secondsPerStep,
    memoryBytes,
    losses: append(s.losses, losses),
    rewards: append(s.rewards, rewards),
  };
}

/** Apply one event from the engine's training stream. */
export function reduceLive(s: Live, e: RunEvent): Live {
  switch (e.type) {
    case 'step':
      return reduceSteps(s, [e]);
    case 'checkpoint':
      return { ...s, status: 'running' };
    case 'eval':
      if (typeof e.accuracy === 'number') return { ...s, accuracy: [...s.accuracy, { step: Number(e.step), value: e.accuracy }] };
      return {
        ...s,
        evals: [...s.evals, { step: Number(e.step), train: Number(e.train_loss), val: Number(e.val_loss) }],
      };
    case 'sample':
      return { ...s, samples: [...s.samples, { step: Number(e.step), text: String(e.text) }] };
    case 'stopped':
      return { ...s, status: 'paused', step: typeof e.step === 'number' ? e.step : s.step };
    case 'finished':
      return { ...s, status: 'finished', step: typeof e.step === 'number' ? e.step : s.step };
    case 'error':
      return {
        ...s,
        status: 'error',
        error: { message: String(e.message ?? ''), suggestion: String(e.suggestion ?? '') },
      };
    default:
      return s;
  }
}

/** Seconds until the run reaches maxSteps at the current speed, or null before the speed is known. */
export function timeLeftSeconds(s: Live, batchSize: number, blockSize: number): number | null {
  if (!s.tokensPerSec || s.tokensPerSec <= 0) return null;
  return (Math.max(0, s.maxSteps - s.step) * batchSize * blockSize) / s.tokensPerSec;
}

/** Seconds until the run reaches maxSteps, from the time a step takes (reward learning steps use no fixed number of tokens). */
export function stepTimeLeftSeconds(s: Live): number | null {
  if (!s.secondsPerStep || s.secondsPerStep <= 0) return null;
  return Math.max(0, s.maxSteps - s.step) * s.secondsPerStep;
}

/** How often to evaluate, write a sample and save, scaled to the run's length. */
export function schedule(maxSteps: number): { eval_every: number; sample_every: number; checkpoint_every: number } {
  return {
    eval_every: Math.max(10, Math.round(maxSteps / 50)),
    sample_every: Math.max(10, Math.round(maxSteps / 20)),
    checkpoint_every: Math.max(50, Math.round(maxSteps / 20)),
  };
}

/** "45 s", "12 min", "1 h 05 min" */
export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  const min = Math.round(s / 60);
  if (min < 60) return `${min} min`;
  return `${Math.floor(min / 60)} h ${String(min % 60).padStart(2, '0')} min`;
}

/** The built-in everyday conversations, alone or with simple facts: enough of them for bigger nudges and more steps. */
export const EVERYDAY = { sources: ['everyday-chat', 'everyday-facts'], lr: '6e-4', mostSteps: 4500 };
/** For a bot that learned them already: smaller nudges and fewer conversations, so it keeps what it can do. */
export const EVERYDAY_AGAIN = { lr: '2e-4', examples: 900 * 16 };

/** Default fine-tuning length: about three passes over the conversations, from 100 to 2000 (or `most`) steps. */
export function finetuneSteps(conversations: number, batchSize: number, most = 2000): number {
  return Math.min(most, Math.max(100, Math.round((3 * conversations) / Math.max(1, batchSize))));
}
