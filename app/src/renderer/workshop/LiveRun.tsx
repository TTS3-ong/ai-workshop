import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { formatGB } from '../format';
import { useRunsChanged } from './context';
import { axisEnd } from './chart';
import { LossChart, SERIES_COLORS, type ChartSeries } from './LossChart';
import { NeuronAnim, isLearning } from './NeuronAnim';
import {
  formatDuration,
  liveFromDetail,
  reduceLive,
  reduceSteps,
  stepTimeLeftSeconds,
  timeLeftSeconds,
  type Live,
  type RunDetail,
} from './training';

/** Training steps are shown together this often; a small model takes hundreds per second. */
const SHOW_STEPS_EVERY_MS = 100;

/** Open-model runs have no settings.model: their context is 512 tokens. */
type Detail = RunDetail & {
  id: string;
  name: string;
  kind?: string;
  /** The version this one grew out of (an upgrade). */
  grown_from?: string | null;
  settings: RunDetail['settings'] & { train: { batch_size: number }; model?: { block_size: number } };
};

function statusText(s: Live['status']): string {
  switch (s) {
    case 'running':
      return 'Training…';
    case 'paused':
      return 'Paused';
    case 'finished':
      return 'Finished';
    case 'error':
      return 'Stopped by an error';
    default:
      return 'Not started yet';
  }
}

export function errorOf(r: { data: unknown }, fallback: string): string {
  return (r.data as { error?: string } | null)?.error ?? fallback;
}

/** Counts the times the engine came back after being down, or the run was ended on another device, so a live view can reload. */
function useReloads(runId: string, onDown: () => void): number {
  const [returns, setReturns] = useState(0);
  const wasDown = useRef(false);
  const down = useRef(onDown);
  down.current = onDown;
  useEffect(() => {
    return window.aiw.onLauncherState((st) => {
      if (st.engine.status !== 'ready') {
        if (!wasDown.current) down.current();
        wasDown.current = true;
      } else if (wasDown.current) {
        wasDown.current = false;
        setReturns((n) => n + 1);
      }
    });
  }, []);
  useEffect(() => {
    return window.aiw.onRunsChanged((c) => {
      if (c.runId === runId && c.action === 'finish') setReturns((n) => n + 1);
    });
  }, [runId]);
  return returns;
}

/** What the model wrote, newest first. Drawn again only when there is a new sample, not at every step. */
const Samples = memo(function Samples({ samples }: { samples: Live['samples'] }) {
  return (
    <section className="group watch">
      <h3>Watch it learn</h3>
      {samples.length === 0 ? (
        <p className="muted small">The model writes a short sample every so often. The first one appears soon.</p>
      ) : (
        <ol className="samples paper" aria-label="Watch it learn">
          {[...samples].reverse().map((s) => (
            <li key={s.step}>
              <span className="muted small">Step {s.step.toLocaleString('en')}</span>
              <pre>{s.text}</pre>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
});

/** The lines of the chart. They only change when a point was added, so the chart is not drawn for anything else. */
function useSeries(live: Live | null, previous: Detail | null, practice: boolean): { series: ChartSeries[]; offset: number } {
  const { losses, evals, rewards, accuracy } = live ?? { losses: null, evals: null, rewards: null, accuracy: null };
  return useMemo(() => {
    if (!losses || !evals || !rewards || !accuracy) return { series: [], offset: 0 };
    if (practice) {
      // Reward learning: the share of right answers, in percent.
      const series = [
        { name: 'Right while practising', color: SERIES_COLORS[0], points: rewards.map((p) => ({ x: p.step, y: 100 * p.value })) },
        { name: 'Right on test sums', color: SERIES_COLORS[1], points: accuracy.map((p) => ({ x: p.step, y: 100 * p.value })) },
      ];
      return { series, offset: 0 };
    }
    // An upgrade's curves continue where the version it grew out of stopped.
    const offset = previous ? Math.max(0, ...previous.metrics.map((m) => m.step)) : 0;
    const series = [
      { name: 'Training loss', color: SERIES_COLORS[0], points: losses.map((p) => ({ x: offset + p.step, y: p.loss })) },
      { name: 'Validation loss', color: SERIES_COLORS[1], points: evals.map((p) => ({ x: offset + p.step, y: p.val })) },
    ];
    if (previous) {
      series.push({
        name: `${previous.name} (validation)`,
        color: SERIES_COLORS[2],
        points: previous.metrics.map((m) => ({ x: m.step, y: 'val_loss' in m ? m.val_loss : NaN })),
      });
    }
    return { series, offset };
  }, [losses, evals, rewards, accuracy, previous, practice]);
}

/** A run as it trains: progress, controls, the loss chart and samples. Used by Training and Fine-tuning. */
export function LiveRun({ runId, onNewRun }: { runId: string; onNewRun: (() => void) | null }) {
  const [detail, setDetail] = useState<Detail | null>(null);
  const [live, setLive] = useState<Live | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [pending, setPending] = useState<'pause' | 'resume' | 'end' | null>(null);
  const endAfterStop = useRef(false);
  const [previous, setPrevious] = useState<Detail | null>(null);
  const runsChanged = useRunsChanged();
  // While the engine is down no answer to Pause or End will come: release the buttons.
  const reloads = useReloads(runId, () => {
    endAfterStop.current = false;
    setPending(null);
  });

  // Subscribe first, then load what is saved, so no event falls between the two.
  useEffect(() => {
    let loaded = false;
    const buffer: { type: string; [k: string]: unknown }[] = [];
    let steps: typeof buffer = [];
    let timer = 0;
    const showSteps = () => {
      window.clearTimeout(timer);
      timer = 0;
      if (steps.length === 0) return;
      const shown = steps;
      steps = [];
      setLive((s) => (s ? reduceSteps(s, shown) : s));
    };
    const off = window.aiw.subscribeRun(runId, (raw) => {
      const e = raw as { type: string; [k: string]: unknown };
      if (e.type === 'checkpoint' || e.type === 'stopped' || e.type === 'finished') runsChanged();
      if (!loaded) buffer.push(e);
      else if (e.type === 'step') {
        steps.push(e);
        if (!timer) timer = window.setTimeout(showSteps, SHOW_STEPS_EVERY_MS);
      } else {
        showSteps(); // in the order they came
        setLive((s) => (s ? reduceLive(s, e) : s));
      }
    });
    void window.aiw.engineRequest<Detail>('GET', `/runs/${runId}`).then((r) => {
      if (r.status !== 200) {
        setLoadError(errorOf(r, 'This run could not be loaded.'));
        return;
      }
      let s = liveFromDetail(r.data);
      const lastEval = Math.max(-1, ...s.evals.map((x) => x.step));
      const lastSample = Math.max(-1, ...s.samples.map((x) => x.step));
      for (const e of buffer) {
        if ((e.type === 'eval' || e.type === 'step') && Number(e.step) <= lastEval) continue;
        if (e.type === 'sample' && Number(e.step) <= lastSample) continue;
        s = reduceLive(s, e);
      }
      loaded = true;
      setLoadError(null);
      setDetail(r.data);
      setLive(s);
    });
    return () => {
      window.clearTimeout(timer);
      off();
    };
  }, [runId, runsChanged, reloads]);

  // An upgrade shows the validation loss of the version it grew out of, for comparison.
  const grownFrom = detail?.grown_from ?? null;
  useEffect(() => {
    if (!grownFrom) return;
    void window.aiw.engineRequest<Detail>('GET', `/runs/${grownFrom}`).then((r) => {
      if (r.status === 200) setPrevious(r.data);
    });
  }, [grownFrom]);

  // "End training" on a running run: pause first, then finish once it has stopped.
  useEffect(() => {
    if (live?.status === 'paused' && endAfterStop.current) {
      endAfterStop.current = false;
      void finish();
    }
    if (live && pending === 'pause' && live.status !== 'running') setPending(null);
    if (live && pending === 'resume' && live.status === 'running') setPending(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [live?.status]);

  async function finish() {
    const r = await window.aiw.engineRequest('POST', `/runs/${runId}/finish`);
    setPending(null);
    if (r.status === 200) {
      setLive((s) => (s ? { ...s, status: 'finished' } : s));
      runsChanged();
    }
    else setActionError(errorOf(r, 'The run could not be ended.'));
  }

  async function pause() {
    setActionError(null);
    setPending('pause');
    const r = await window.aiw.engineRequest('POST', `/runs/${runId}/stop`);
    if (r.status !== 200) {
      setPending(null);
      setActionError(errorOf(r, 'The run could not be paused.'));
    }
  }

  async function resume() {
    setActionError(null);
    setPending('resume');
    const r = await window.aiw.engineRequest('POST', `/runs/${runId}/start`);
    if (r.status !== 200) {
      setPending(null);
      setActionError(errorOf(r, 'The run could not continue.'));
    } else {
      setLive((s) => (s ? { ...s, status: 'running', error: null } : s));
    }
  }

  async function end() {
    setActionError(null);
    setPending('end');
    if (live?.status === 'running') {
      endAfterStop.current = true;
      const r = await window.aiw.engineRequest('POST', `/runs/${runId}/stop`);
      if (r.status !== 200) {
        endAfterStop.current = false;
        setPending(null);
        setActionError(errorOf(r, 'The run could not be ended.'));
      }
    } else {
      await finish();
    }
  }

  const practice = detail?.kind === 'practice';
  const { series, offset } = useSeries(live, previous, practice);

  if (loadError) return <p className="error-text">{loadError}</p>;
  if (!live || !detail) return <p className="muted">Loading the run…</p>;

  const left =
    live.status !== 'running'
      ? null
      : practice
        ? stepTimeLeftSeconds(live)
        : timeLeftSeconds(live, detail.settings.train.batch_size, detail.settings.model?.block_size ?? 512);
  const xEnd = live.status === 'finished' ? undefined : offset + axisEnd(live.step, live.maxSteps);
  const canPause = live.status === 'running';
  const canResume = live.status === 'paused' || live.status === 'error' || live.status === 'created';

  return (
    <div className="run">
      <div className="run-head">
        <div>
          <h3>{detail.name}</h3>
          <p className={`run-status ${live.status}`}>{statusText(live.status)}</p>
        </div>
        {(live.status === 'running' || live.status === 'paused' || live.status === 'finished') && (
          <NeuronAnim state={live.status} fast={isLearning(live.evals)} />
        )}
        <div className="actions">
          {canPause && (
            <button disabled={pending !== null} onClick={() => void pause()}>
              {pending === 'pause' ? 'Pausing…' : 'Pause'}
            </button>
          )}
          {canResume && (
            <button className="primary" disabled={pending !== null} onClick={() => void resume()}>
              {live.status === 'created' ? 'Start training' : 'Resume'}
            </button>
          )}
          {live.status !== 'finished' && live.status !== 'created' && (
            <button disabled={pending !== null} onClick={() => void end()}>
              {pending === 'end' ? 'Ending…' : 'End training'}
            </button>
          )}
          {onNewRun && live.status !== 'running' && live.status !== 'created' && pending === null && (
            <button onClick={onNewRun}>New run</button>
          )}
        </div>
      </div>
      <section className="train-progress" aria-label="Training progress">
        <progress max={live.maxSteps} value={live.step} />
        <p>
          Step {live.step.toLocaleString('en')} of {live.maxSteps.toLocaleString('en')}
        </p>
        <ul className="train-stats">
          {left !== null && <li>About {formatDuration(left)} left</li>}
          {live.status === 'running' && !practice && live.tokensPerSec !== null && (
            <li>{Math.round(live.tokensPerSec).toLocaleString('en')} tokens per second</li>
          )}
          {live.status === 'running' && live.memoryBytes !== null && <li>Memory in use: {formatGB(live.memoryBytes)}</li>}
        </ul>
      </section>
      {live.error && (
        <div className="run-error" role="alert">
          <p>{live.error.message}</p>
          <p className="muted">{live.error.suggestion}</p>
        </div>
      )}
      {actionError && (
        <p className="error-text" role="alert">
          {actionError}
        </p>
      )}
      <div className="run-view">
        <LossChart series={series} xEnd={xEnd} label={practice ? 'Right answers (%)' : 'Loss'} tour={practice ? undefined : 'loss'} />
        <Samples samples={live.samples} />
      </div>
    </div>
  );
}
