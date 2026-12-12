import { useEffect, useRef, useState } from 'react';
import { formatGB } from '../format';
import { useDraft, useRunsChanged } from './context';
import type { Draft } from './draft';
import { LossChart, SERIES_COLORS } from './LossChart';
import { StepFrame } from './StepFrame';
import { formatDuration, liveFromDetail, reduceLive, schedule, timeLeftSeconds, type Live, type RunDetail } from './training';

type Detail = RunDetail & {
  id: string;
  name: string;
  settings: RunDetail['settings'] & { train: { batch_size: number }; model: { block_size: number } };
};

const MAX_STEPS = 10_000_000;

function TrainingLoop() {
  const steps = ['Predict the next token', 'Measure the error (the loss)', 'Adjust the weights', 'Repeat'];
  return (
    <ol className="train-loop" aria-label="The training loop">
      {steps.map((s, i) => (
        <li key={s}>
          <span className="num">{i + 1}</span> {s}
        </li>
      ))}
    </ol>
  );
}

const learn = (
  <>
    <p>Training repeats one small loop many thousands of times:</p>
    <TrainingLoop />
    <p>
      Each step shows the model a batch of text. For every position it guesses the next token, and the <strong>loss</strong> measures how
      wrong those guesses were. The weights are then nudged a little in the direction that makes the loss smaller.
    </p>
    <p>
      <strong>Training loss</strong> is measured on the text the model learns from. <strong>Validation loss</strong> is measured on a part of
      your data the model never trains on. While both fall, the model is learning patterns. If the validation loss stops falling or rises
      while the training loss keeps falling, the model has started to memorise its training text instead.
    </p>
    <p>The first samples are nonsense. That is expected: the model starts from random weights and learns letters, then words, then style.</p>
  </>
);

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

function errorOf(r: { data: unknown }, fallback: string): string {
  return (r.data as { error?: string } | null)?.error ?? fallback;
}

function StartForm({ draft, onStarted }: { draft: Draft; onStarted: (id: string) => void }) {
  const model = draft.model!;
  const modelName = model.kind === 'preset' ? model.name : 'Custom size';
  const [name, setName] = useState(`${modelName} on ${draft.data?.name ?? 'your data'}`);
  const [steps, setSteps] = useState(String(model.suggestedSteps));
  const [batch, setBatch] = useState(String(model.batchSize));
  const [lr, setLr] = useState('3e-4');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // A run that was created but could not start is started again (not created twice),
  // but only while the settings are unchanged: edited settings make a new run.
  const created = useRef<{ id: string; body: string } | null>(null);

  const maxSteps = Number(steps);
  const stepsOk = Number.isInteger(maxSteps) && maxSteps >= 1 && maxSteps <= MAX_STEPS;
  const batchOk = Number.isInteger(Number(batch)) && Number(batch) >= 1 && Number(batch) <= 4096;
  const lrOk = Number(lr) > 0 && Number(lr) <= 1;
  const ok = stepsOk && batchOk && lrOk && name.trim() !== '' && draft.data && draft.tokenizer;

  async function startTraining() {
    setBusy(true);
    setError(null);
    try {
      const tok = draft.tokenizer!;
      const body = {
        name: name.trim(),
        source: draft.data!.source,
        clean: draft.clean,
        tokenizer: { kind: tok.kind, vocab_size: tok.kind === 'bpe' ? tok.vocabSize : null },
        ...(model.kind === 'preset' ? { preset: model.key } : { model: model.spec }),
        train: { max_steps: maxSteps, batch_size: Number(batch), learning_rate: Number(lr), ...schedule(maxSteps) },
      };
      const key = JSON.stringify(body);
      if (created.current?.body !== key) {
        const r = await window.aiw.engineRequest<{ id: string }>('POST', '/runs', body);
        if (r.status !== 200) {
          setError(errorOf(r, 'The run could not be created.'));
          return;
        }
        created.current = { id: r.data.id, body: key };
      }
      const id = created.current.id;
      const s = await window.aiw.engineRequest('POST', `/runs/${id}/start`);
      if (s.status !== 200) {
        setError(errorOf(s, 'The run could not start.'));
        return;
      }
      onStarted(id);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="card">
      <h3>Train {modelName}</h3>
      <label className="field">
        <span>Name</span>
        <input type="text" className="wide" value={name} onChange={(e) => setName(e.target.value)} maxLength={200} />
      </label>
      <label className="field">
        <span>Training steps</span>
        <input type="number" min={1} max={MAX_STEPS} value={steps} onChange={(e) => setSteps(e.target.value)} />
      </label>
      {!stepsOk && <p className="error-text small">Training steps must be a whole number from 1 to 10,000,000.</p>}
      <details className="advanced">
        <summary>Advanced</summary>
        <label className="field">
          <span>Batch size</span>
          <input type="number" min={1} max={4096} value={batch} onChange={(e) => setBatch(e.target.value)} />
        </label>
        {!batchOk && <p className="error-text small">Batch size must be a whole number from 1 to 4096.</p>}
        <label className="field">
          <span>Learning rate</span>
          <input type="text" value={lr} onChange={(e) => setLr(e.target.value)} />
        </label>
        {!lrOk && <p className="error-text small">The learning rate must be a number above 0 and at most 1.</p>}
      </details>
      {error && (
        <p className="error-text" role="alert">
          {error}
        </p>
      )}
      <div className="actions">
        <button className="primary" disabled={!ok || busy} onClick={() => void startTraining()}>
          {busy ? 'Starting…' : 'Start training'}
        </button>
      </div>
    </div>
  );
}

/** Counts the times the engine has come back after being down, so a live view can reload. */
function useEngineReturns(onDown: () => void): number {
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
  return returns;
}

function LiveRun({ runId, onNewRun }: { runId: string; onNewRun: (() => void) | null }) {
  const [detail, setDetail] = useState<Detail | null>(null);
  const [live, setLive] = useState<Live | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [pending, setPending] = useState<'pause' | 'resume' | 'end' | null>(null);
  const endAfterStop = useRef(false);
  const runsChanged = useRunsChanged();
  // While the engine is down no answer to Pause or End will come: release the buttons.
  const engineReturns = useEngineReturns(() => {
    endAfterStop.current = false;
    setPending(null);
  });

  // Subscribe first, then load what is saved, so no event falls between the two.
  useEffect(() => {
    let loaded = false;
    const buffer: { type: string; [k: string]: unknown }[] = [];
    const off = window.aiw.subscribeRun(runId, (raw) => {
      const e = raw as { type: string; [k: string]: unknown };
      if (e.type === 'checkpoint' || e.type === 'stopped' || e.type === 'finished') runsChanged();
      if (loaded) setLive((s) => (s ? reduceLive(s, e) : s));
      else buffer.push(e);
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
        if (e.type === 'eval' && Number(e.step) <= lastEval) continue;
        if (e.type === 'sample' && Number(e.step) <= lastSample) continue;
        s = reduceLive(s, e);
      }
      loaded = true;
      setDetail(r.data);
      setLive(s);
    });
    return off;
  }, [runId, runsChanged, engineReturns]);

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

  if (loadError) return <p className="error-text">{loadError}</p>;
  if (!live || !detail) return <p className="muted">Loading the run…</p>;

  const left = live.status === 'running' ? timeLeftSeconds(live, detail.settings.train.batch_size, detail.settings.model.block_size) : null;
  const series = [
    { name: 'Training loss', color: SERIES_COLORS[0], points: live.losses.map((p) => ({ x: p.step, y: p.loss })) },
    { name: 'Validation loss', color: SERIES_COLORS[1], points: live.evals.map((p) => ({ x: p.step, y: p.val })) },
  ];
  const canPause = live.status === 'running';
  const canResume = live.status === 'paused' || live.status === 'error' || live.status === 'created';

  return (
    <>
      <div className="card">
        <h3>{detail.name}</h3>
        <p className={`run-status ${live.status}`}>{statusText(live.status)}</p>
        <section className="train-progress" aria-label="Training progress">
          <progress max={live.maxSteps} value={live.step} />
          <p>
            Step {live.step.toLocaleString('en')} of {live.maxSteps.toLocaleString('en')}
          </p>
          <ul className="train-stats">
            {left !== null && <li>About {formatDuration(left)} left</li>}
            {live.status === 'running' && live.tokensPerSec !== null && (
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
        {live.status !== 'finished' && (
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
            {live.status !== 'created' && (
              <button disabled={pending !== null} onClick={() => void end()}>
                {pending === 'end' ? 'Ending…' : 'End training'}
              </button>
            )}
          </div>
        )}
        {onNewRun && live.status !== 'running' && live.status !== 'created' && pending === null && (
          <div className="actions">
            <button onClick={onNewRun}>New run</button>
          </div>
        )}
      </div>
      <LossChart series={series} />
      <div className="card">
        <h3>Watch it learn</h3>
        {live.samples.length === 0 ? (
          <p className="muted small">The model writes a short sample every so often. The first one appears soon.</p>
        ) : (
          <ol className="samples" aria-label="Watch it learn">
            {[...live.samples].reverse().map((s) => (
              <li key={s.step}>
                <span className="muted small">Step {s.step.toLocaleString('en')}</span>
                <pre>{s.text}</pre>
              </li>
            ))}
          </ol>
        )}
      </div>
    </>
  );
}

export function TrainingStep() {
  const [draft, setDraft] = useDraft();
  return (
    <StepFrame title="Training" learn={learn}>
      {draft.activeRunId ? (
        <LiveRun
          key={draft.activeRunId}
          runId={draft.activeRunId}
          onNewRun={draft.model ? () => setDraft({ ...draft, activeRunId: null }) : null}
        />
      ) : draft.model ? (
        <StartForm draft={draft} onStarted={(id) => setDraft({ ...draft, activeRunId: id })} />
      ) : (
        <p className="muted">Choose a model size first.</p>
      )}
    </StepFrame>
  );
}
