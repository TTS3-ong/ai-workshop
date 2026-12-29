import { useRef, useState } from 'react';
import { useEngine } from '../engine-cache';
import { useDraft } from './context';
import { errorOf, LiveRun } from './LiveRun';
import { StepFrame } from './StepFrame';
import { canPractise, practiceModels, type PracticeKind, type PracticeRow as Row } from './practice';
import { schedule } from './training';

const MAX_STEPS = 10_000_000;

const learn = (
  <>
    <p>
      In training, the model is shown the right text and learns to guess it. In <strong>reward learning</strong> nobody shows it the answer.
      It practises: it gets a task, writes several answers of its own, and the engine checks each one. Right answers are rewarded, which
      makes the model more likely to write what led to them; wrong ones make it less likely.
    </p>
    <p>
      This is how large models are taught to reason: on problems whose answers a computer can check, like sums, maths or code that has to
      pass its tests. It only helps a model that already gets some answers right, because a model that is never right gets no reward to
      learn from.
    </p>
    <p>
      <strong>Chat</strong> is for bots fine-tuned on Everyday chat and instructions. They practise small tasks from those
      conversations: sums, counting, spelling, repeating, opposites, comparing animals, answering from their notes, and saying so when
      nobody told them something. Only the whole right answer counts.
    </p>
    <p>
      <strong>Sums</strong> are for models trained on one of the arithmetic datasets, also after chat fine-tuning. Fine-tuning mixes in
      a few sums, or the model would forget them. A model fine-tuned before version 0.5.3 did forget them: fine-tune it again from the
      model you trained in step 4.
    </p>
    <p>
      With <strong>worked steps</strong>, the model writes the column additions before the answer, the way you would on paper. That is
      what "thinking" means for a language model: writing out steps that make the answer easier to get right.
    </p>
    <p>
      The chart shows how many answers are right: while practising, and on test tasks the model never practises on. While practising,
      the model picks each next token at random from its guesses, to try different answers, so it gets fewer right than on the test, where
      it always takes its most likely guess.
    </p>
  </>
);

function PracticeForm({ onStarted }: { onStarted: (id: string) => void }) {
  const [draft] = useDraft();
  const answer = useEngine<Row[]>('/runs', '');
  const models = answer.error !== null ? [] : answer.data && practiceModels(answer.data);
  /** The model picked here; until then the one shown in Chat fine-tuning or Training, or the newest. */
  const [picked, setPicked] = useState<string | null>(null);
  const [name, setName] = useState<string | null>(null); // null: follow the model's name
  const [chosen, setChosen] = useState<PracticeKind>('chat');
  const [steps, setSteps] = useState('200');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const created = useRef<{ id: string; key: string } | null>(null);

  if (models === null) return <p className="muted">Loading your models…</p>;
  if (models.length === 0)
    return (
      <div className="group">
        <p>
          Fine-tune a model on <strong>Everyday chat and instructions</strong> first, to practise chat. Or train one on{' '}
          <strong>Arithmetic (addition)</strong> or <strong>Arithmetic with worked steps</strong>, to practise sums: choose one of them in
          step 1, alone or together with other texts.
        </p>
      </div>
    );
  const parent = [picked, draft.finetuneRunId, draft.activeRunId].map((id) => models.find((x) => x.id === id)).find(Boolean) ?? models[0];
  const kinds = canPractise(parent);
  const tasks = kinds.includes(chosen) ? chosen : kinds[0];
  const nameText = name ?? `${parent.name} (practised)`;
  const maxSteps = Number(steps);
  const stepsOk = Number.isInteger(maxSteps) && maxSteps >= 1 && maxSteps <= MAX_STEPS;
  const ok = stepsOk && nameText.trim() !== '';

  async function start() {
    setBusy(true);
    setError(null);
    try {
      const body = { name: nameText.trim(), tasks, train: { max_steps: maxSteps, ...schedule(maxSteps) } };
      // A run that was created but could not start is started again, while nothing changed.
      const key = JSON.stringify([parent.id, body]);
      if (created.current?.key !== key) {
        const r = await window.aiw.engineRequest<{ id: string }>('POST', `/runs/${parent.id}/practice`, body);
        if (r.status !== 200) {
          setError(errorOf(r, 'The reward learning run could not be created.'));
          return;
        }
        created.current = { id: r.data.id, key };
      }
      const id = created.current.id;
      const s = await window.aiw.engineRequest('POST', `/runs/${id}/start`);
      if (s.status !== 200) {
        setError(errorOf(s, 'The reward learning run could not start.'));
        return;
      }
      onStarted(id);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="group form">
      <h3>Let your model practise</h3>
      <label className="field">
        <span>Model</span>
        <select className="wide" value={parent.id} onChange={(e) => setPicked(e.target.value)}>
          {models.map((x) => (
            <option key={x.id} value={x.id}>
              {x.name}
            </option>
          ))}
        </select>
      </label>
      <div className="tiles" role="radiogroup" aria-label="What it practises">
        {kinds.includes('chat') && (
          <label className="check tile">
            <input type="radio" name="tasks" checked={tasks === 'chat'} onChange={() => setChosen('chat')} aria-label="Chat" />
            <span>
              Chat<span className="muted small">Small tasks like spelling, counting and answering from its notes.</span>
            </span>
          </label>
        )}
        {kinds.includes('sums') && (
          <label className="check tile">
            <input type="radio" name="tasks" checked={tasks === 'sums'} onChange={() => setChosen('sums')} aria-label="Sums" />
            <span>
              Sums<span className="muted small">Additions, the way they look in the arithmetic datasets.</span>
            </span>
          </label>
        )}
      </div>
      <label className="field">
        <span>Name</span>
        <input type="text" className="wide" value={nameText} onChange={(e) => setName(e.target.value)} maxLength={200} />
      </label>
      <label className="field">
        <span>Practice steps</span>
        <input type="number" min={1} max={MAX_STEPS} value={steps} onChange={(e) => setSteps(e.target.value)} />
      </label>
      {!stepsOk && <p className="error-text small">Practice steps must be a whole number from 1 to 10,000,000.</p>}
      {error && (
        <p className="error-text" role="alert">
          {error}
        </p>
      )}
      <div className="actions">
        <button className="primary" disabled={!ok || busy} onClick={() => void start()}>
          {busy ? 'Starting…' : 'Start reward learning'}
        </button>
      </div>
    </section>
  );
}

export function PracticeStep() {
  const [draft, setDraft] = useDraft();
  return (
    <StepFrame title="Reward learning" learn={learn}>
      {draft.practiceRunId ? (
        <LiveRun key={draft.practiceRunId} runId={draft.practiceRunId} onNewRun={() => setDraft((d) => ({ ...d, practiceRunId: null }))} />
      ) : (
        <PracticeForm onStarted={(id) => setDraft((d) => ({ ...d, practiceRunId: id }))} />
      )}
    </StepFrame>
  );
}
