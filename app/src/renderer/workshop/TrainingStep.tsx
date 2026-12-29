import { useRef, useState } from 'react';
import { CloseAppsWarning } from './CloseAppsWarning';
import { useDraft } from './context';
import { sourceOf, textNames, withNewModel, type Draft } from './draft';
import { errorOf, LiveRun } from './LiveRun';
import { StepFrame } from './StepFrame';
import { schedule } from './training';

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

function StartForm({ draft, onStarted }: { draft: Draft; onStarted: (id: string) => void }) {
  const model = draft.model!;
  const modelName = model.kind === 'preset' ? model.name : 'Custom size';
  const [name, setName] = useState(`${modelName} on ${draft.data ? textNames(draft.data.map((t) => t.name)) : 'your data'}`);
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
        source: sourceOf(draft.data!),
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
    <section className="group form">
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
      <CloseAppsWarning params={model.params} />
      <div className="actions">
        <button className="primary" data-tour="start-training" disabled={!ok || busy} onClick={() => void startTraining()}>
          {busy ? 'Starting…' : 'Start training'}
        </button>
      </div>
    </section>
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
        <StartForm draft={draft} onStarted={(id) => setDraft((d) => withNewModel(d, id))} />
      ) : (
        <p className="muted">Choose a model size first.</p>
      )}
    </StepFrame>
  );
}
