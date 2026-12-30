import { useEffect, useRef, useState, type ReactNode } from 'react';
import { DOWNLOADABLE } from '../../shared/catalog';
import type { DatasetEvent, EngineResponse, PresetSummary } from '../../shared/types';
import { reload, useEngine, useLast } from '../engine-cache';
import { formatBytes, formatParams } from '../format';
import { ChatFormatDiagram } from './ChatFormatDiagram';
import { CloseAppsWarning } from './CloseAppsWarning';
import { useDraft } from './context';
import { errorOf, LiveRun } from './LiveRun';
import { FitLine } from './ModelStep';
import { chosenModel, groupModels, type ModelRun } from './models';
import { StepFrame } from './StepFrame';
import { canPractise } from './practice';
import { EVERYDAY, EVERYDAY_AGAIN, finetuneSteps, schedule } from './training';

const MAX_STEPS = 10_000_000;

export type RunRow = ModelRun & {
  created_at: string;
  settings: { train: { batch_size: number }; dataset?: string | null };
  params?: number | null;
};
type ChatDataset = { key: string; name: string; source: string; conversations: number; builtin: boolean; error?: string };
type Segment = { text: string; trained: boolean };
type Preview = { conversations: number; examples: Segment[][]; dropped_chars: number; tokens: number };
/** Which model's tokenizer and context the preview uses. */
export type PreviewTarget = { run_id: string } | { open_model: string };
type FinetuneBody = { name: string; dataset: string; train: Record<string, number> };

const learn = (
  <>
    <p>
      <strong>Pretraining</strong> is what step 4 did: the model read lots of text and learned how language goes. It can continue any
      text, but it doesn't know it should answer you. <strong>Fine-tuning</strong> is a short extra training on examples of the behaviour you
      want, here conversations. The model starts from what it already knew, so it needs far fewer steps than learning everything anew.
    </p>
    <p>Every conversation is written out in one plain format, the same one the Chat step uses later:</p>
    <ChatFormatDiagram />
    <p>
      Only the assistant's words are trained. The model still reads the question, but its guesses there don't count, so it learns to
      answer rather than to ask. The blank line at the end teaches it when to stop.
    </p>
    <p>
      A small model can only talk about what it has read. The <strong>everyday conversations</strong> use simple words and small tasks: chat a
      little, tell a story, make a list, spell a word. Questions about the wide world, like those in Dolly, need a much bigger model:
      a small one answers them with words that don't make sense. Some of the everyday conversations start with notes about the user. From
      them the model learns to use the <strong>memory</strong> it gets in the Chat step. The set with <strong>simple facts</strong> also has
      questions about nature, animals, the body, space, food and science. The model learns those facts, but it can't work out others.
    </p>
    <p>
      An <strong>open model</strong> was pretrained by others on billions of words, far more than a home computer could read. Fine-tuning
      it is quicker and gives better answers, but you didn't build what it knows. Fine-tuning your own model instead shows every step. Chat
      with both in step 7 to compare them.
    </p>
  </>
);

/** The conversation sets, with a download card for the larger one. */
function Conversations({ value, onChange }: { value: ChatDataset | null; onChange: (d: ChatDataset) => void }) {
  const sets = useEngine<ChatDataset[]>('/chat-datasets', '').data;
  const [dl, setDl] = useState<Record<string, { received: number; total: number | null } | { error: string }>>({});
  const changed = useRef(onChange);
  changed.current = onChange;
  const chosen = useRef(value);
  chosen.current = value;

  // Without a choice, or when the chosen set is gone, the first one is taken.
  useEffect(() => {
    if (!sets) return;
    const keep = sets.find((d) => d.source === chosen.current?.source && !d.error);
    if (!keep && sets[0]) changed.current(sets[0]);
  }, [sets]);
  useEffect(() => {
    return window.aiw.onDatasetEvent((e: DatasetEvent) => {
      setDl((d) => {
        const next = { ...d };
        if (e.type === 'progress') next[e.key] = { received: e.receivedBytes, total: e.totalBytes };
        else if (e.type === 'error') next[e.key] = { error: e.message };
        else delete next[e.key];
        return next;
      });
      if (e.type === 'done') void reload('/chat-datasets');
    });
  }, []);

  const downloadable = DOWNLOADABLE.filter((x) => x.folder === 'chat' && !sets?.some((d) => !d.builtin && d.key === x.key));
  return (
    <section className="group">
      <h3>Conversations to learn from</h3>
      <div className="choices listed" role="radiogroup" aria-label="Conversations">
        {sets?.map((d) => (
          <button
            key={d.source}
            role="radio"
            aria-checked={value?.source === d.source}
            className="choice"
            disabled={Boolean(d.error)}
            onClick={() => onChange(d)}
          >
            <span className="choice-name">{d.name}</span>{' '}
            <span className="muted small">{d.error ?? `${d.conversations.toLocaleString('en')} conversations`}</span>
          </button>
        ))}
      </div>
      {downloadable.map((x) => {
        const state = dl[x.key];
        return (
          <div className="download-row" key={x.key}>
            <p className="small">
              <strong>{x.name}</strong>
              <span className="muted">
                {' '}
                {x.blurb} Licence: {x.license}. Downloaded from the internet once, then stored on this computer.
              </span>
            </p>
            {state && 'received' in state ? (
              <div className="row-actions">
                <progress aria-label={`Downloading ${x.name}`} value={state.received} max={state.total ?? x.approxBytes} />
                <span className="muted small">{formatBytes(state.received)}</span>
                <button onClick={() => void window.aiw.cancelDownload(x.key)}>Cancel</button>
              </div>
            ) : (
              <div className="row-actions">
                <button
                  onClick={() => {
                    setDl((d) => ({ ...d, [x.key]: { received: 0, total: null } }));
                    void window.aiw.downloadDataset(x.key);
                  }}
                >
                  Download (~{Math.round(x.approxBytes / 1e6)} MB)
                </button>
                {state && 'error' in state && <p className="error-text">{state.error}</p>}
              </div>
            )}
          </div>
        );
      })}
    </section>
  );
}

/** The first conversations as the model will see them, with the trained words highlighted. */
function ConversationPreview({ source, target }: { source: string; target: PreviewTarget }) {
  const { data, error } = useEngine<Preview>('/chat-datasets/preview', 'These conversations could not be read.', { source, ...target });
  // The conversations shown before stay until the new ones are there.
  const preview = useLast(data);

  return (
    <section className="group reading" aria-label="Conversation preview">
      <h3>What the model will see</h3>
      {error && <p className="error-text">{error}</p>}
      {!preview && !error && <p className="muted small">Reading the conversations…</p>}
      {preview && !error && (
        <div className="paper sheet-of-text" aria-busy={!data}>
          <ol className="chat-examples">
            {preview.examples.slice(0, 2).map((segments, i) => (
              <li key={i}>
                <pre>
                  {segments.map((s, j) =>
                    s.trained ? <mark key={j}>{s.text.replace(/\n+$/, '')}</mark> : <span key={j}>{s.text}</span>,
                  )}
                </pre>
              </li>
            ))}
          </ol>
          <p className="small">Only the highlighted words are trained.</p>
          {preview.dropped_chars > 0 && (
            <p className="small warn-text">
              {preview.dropped_chars.toLocaleString('en')} characters in these conversations are not in your model's tokenizer and will be
              left out.
            </p>
          )}
        </div>
      )}
    </section>
  );
}

/** Conversations, preview and settings, then "Start fine-tuning". Shared by both tracks. */
export function FinetuneForm(props: {
  /** The model it starts from, above the conversations. */
  start: ReactNode;
  title: string;
  target: PreviewTarget;
  /** The name it starts with; `fixedName`: it is the user's own model, which keeps its name. */
  defaultName: string;
  fixedName?: boolean;
  defaultLr: string;
  defaultBatch: number;
  /** It is a bot that learned the everyday conversations already. */
  chats?: boolean;
  /** The model's size, for the warning to close other programs; null when unknown. */
  params: number | null;
  create: (body: FinetuneBody) => Promise<EngineResponse<{ id: string }>>;
  onStarted: (id: string) => void;
}) {
  const [dataset, setDataset] = useState<ChatDataset | null>(null);
  const [name, setName] = useState(props.defaultName);
  const [steps, setSteps] = useState<string | null>(null); // null: follow the default
  const [batch, setBatch] = useState(String(props.defaultBatch));
  const [lrTyped, setLr] = useState<string | null>(null); // null: follow the default
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const created = useRef<{ id: string; key: string } | null>(null);

  useEffect(() => {
    setName(props.defaultName);
    setBatch(String(props.defaultBatch));
    setLr(null);
    setSteps(null);
  }, [props.defaultName, props.defaultBatch, props.defaultLr]);

  // A model trained here learns to answer from the everyday conversations; an open model already knows more than they teach.
  const everyday = dataset !== null && EVERYDAY.sources.includes(dataset.source) && 'run_id' in props.target;
  const lr = lrTyped ?? (!everyday ? props.defaultLr : props.chats ? EVERYDAY_AGAIN.lr : EVERYDAY.lr);
  const batchN = Number(batch);
  const batchOk = Number.isInteger(batchN) && batchN >= 1 && batchN <= 4096;
  const batchUsed = batchOk ? batchN : props.defaultBatch;
  const mostSteps = !everyday ? undefined : props.chats ? Math.round(EVERYDAY_AGAIN.examples / batchUsed) : EVERYDAY.mostSteps;
  const stepsText = steps ?? String(finetuneSteps(dataset?.conversations ?? 0, batchUsed, mostSteps));
  const maxSteps = Number(stepsText);
  const stepsOk = Number.isInteger(maxSteps) && maxSteps >= 1 && maxSteps <= MAX_STEPS;
  const lrOk = Number(lr) > 0 && Number(lr) <= 1;
  const ok = Boolean(dataset) && stepsOk && batchOk && lrOk && name.trim() !== '';

  async function start() {
    setBusy(true);
    setError(null);
    try {
      const body: FinetuneBody = {
        name: name.trim(),
        dataset: dataset!.source,
        train: { max_steps: maxSteps, batch_size: batchN, learning_rate: Number(lr), ...schedule(maxSteps) },
      };
      // A run that was created but could not start is started again, while nothing changed.
      const key = JSON.stringify([props.target, body]);
      if (created.current?.key !== key) {
        const r = await props.create(body);
        if (r.status !== 200) {
          setError(errorOf(r, 'The fine-tuning run could not be created.'));
          return;
        }
        created.current = { id: r.data.id, key };
      }
      const id = created.current.id;
      const s = await window.aiw.engineRequest('POST', `/runs/${id}/start`);
      if (s.status !== 200) {
        setError(errorOf(s, 'The fine-tuning run could not start.'));
        return;
      }
      props.onStarted(id);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="split">
      <div className="tools">
        {props.start}
        <Conversations value={dataset} onChange={setDataset} />
        <section className="group form">
          <h3>{props.title}</h3>
          {!props.fixedName && (
            <label className="field">
              <span>Name</span>
              <input type="text" className="wide" value={name} onChange={(e) => setName(e.target.value)} maxLength={200} />
            </label>
          )}
          <label className="field">
            <span>Fine-tuning steps</span>
            <input type="number" min={1} max={MAX_STEPS} value={stepsText} onChange={(e) => setSteps(e.target.value)} />
          </label>
          {!stepsOk && <p className="error-text small">Fine-tuning steps must be a whole number from 1 to 10,000,000.</p>}
          <details className="advanced">
            <summary>Advanced</summary>
            <label className="field">
              <span>Learning rate</span>
              <input type="text" value={lr} onChange={(e) => setLr(e.target.value)} />
            </label>
            {!lrOk && <p className="error-text small">The learning rate must be a number above 0 and at most 1.</p>}
            <label className="field">
              <span>Batch size</span>
              <input type="number" min={1} max={4096} value={batch} onChange={(e) => setBatch(e.target.value)} />
            </label>
            {!batchOk && <p className="error-text small">Batch size must be a whole number from 1 to 4096.</p>}
          </details>
          {error && (
            <p className="error-text" role="alert">
              {error}
            </p>
          )}
          <CloseAppsWarning params={props.params} />
          <div className="actions">
            <button className="primary" disabled={!ok || busy} onClick={() => void start()}>
              {busy ? 'Starting…' : 'Start fine-tuning'}
            </button>
          </div>
        </section>
      </div>
      {dataset && <ConversationPreview source={dataset.source} target={props.target} />}
    </div>
  );
}

/** Track 1: the user's own model, with everything it has learned so far. */
function OwnTrack({ onStarted }: { onStarted: (id: string, modelId: string) => void }) {
  const [draft, setDraft] = useDraft();
  const answer = useEngine<RunRow[]>('/runs', '');
  const models = answer.error !== null ? [] : answer.data && groupModels(answer.data).filter((m) => m.current.has_checkpoint && m.current.kind !== 'open');

  if (models === null) return <p className="muted">Loading your models…</p>;
  const model = chosenModel(models, draft);
  if (!model) return <p className="muted">Train a model in step 4 first, or choose an open model.</p>;
  const parent = model.current;

  return (
    <FinetuneForm
      start={
        <section className="group">
          <h3>Start from your model</h3>
          <label className="field">
            <span>Model</span>
            <select className="wide" value={model.id} onChange={(e) => setDraft((d) => ({ ...d, modelId: e.target.value }))}>
              {models.map((x) => (
                <option key={x.id} value={x.id}>
                  {x.name}
                </option>
              ))}
            </select>
          </label>
        </section>
      }
      title={`Fine-tune ${model.name}`}
      target={{ run_id: parent.id }}
      defaultName={model.name}
      fixedName
      defaultLr="1e-4"
      defaultBatch={Math.min(parent.settings.train.batch_size, 16)}
      chats={canPractise(parent).includes('chat')}
      params={parent.params ?? null}
      create={(body) => window.aiw.engineRequest<{ id: string }>('POST', `/runs/${parent.id}/finetune`, body)}
      onStarted={(id) => onStarted(id, model.id)}
    />
  );
}

type OpenModel = {
  key: string;
  name: string;
  params: number;
  license: string;
  approx_bytes: number;
  blurb: string;
  downloaded: boolean;
  /** The largest batch size (up to 4) at which the model fits this machine; the fit is judged at it. */
  batch_size: number;
  fit: PresetSummary['fit'];
};
type ModelDownload = { received: number; total: number | null } | { error: string };

/** Track 2: a small model others pretrained, downloaded once. */
function OpenTrack({ onStarted }: { onStarted: (id: string, modelId: string) => void }) {
  const { data: models, error } = useEngine<OpenModel[]>('/open-models', 'The open models could not be listed.');
  const [dl, setDl] = useState<Record<string, ModelDownload>>({});
  const [chosen, setChosen] = useState<OpenModel | null>(null);

  useEffect(() => {
    return window.aiw.onModelEvent((e: DatasetEvent) => {
      setDl((d) => {
        const next = { ...d };
        if (e.type === 'progress') next[e.key] = { received: e.receivedBytes, total: e.totalBytes };
        else if (e.type === 'error') next[e.key] = { error: e.message };
        else delete next[e.key];
        return next;
      });
      if (e.type === 'done' || e.type === 'cancelled' || e.type === 'error') void reload('/open-models');
    });
  }, []);

  if (error) return <p className="error-text">{error}</p>;
  if (!models) return <p className="muted">Loading the open models…</p>;
  if (chosen) {
    return (
      <FinetuneForm
        start={
          <section className="group">
            <h3>Start from {chosen.name}</h3>
            <p className="muted small">
              {formatParams(chosen.params)} parameters, pretrained by others. Licence: {chosen.license}.
            </p>
            <div className="row-actions">
              <button onClick={() => setChosen(null)}>Choose another model</button>
            </div>
          </section>
        }
        title={`Fine-tune ${chosen.name}`}
        target={{ open_model: chosen.key }}
        defaultName={`${chosen.name} (chat)`}
        defaultLr="3e-5"
        defaultBatch={chosen.batch_size}
        params={chosen.params}
        create={(body) => window.aiw.engineRequest<{ id: string }>('POST', `/open-models/${chosen.key}/runs`, body)}
        onStarted={(id) => onStarted(id, id)}
      />
    );
  }

  return (
    <div className="sizes">
      {models.map((m) => {
        const tooBig = m.fit.status === 'too_big';
        const state = dl[m.key];
        return (
          <article key={m.key} className={`size ${tooBig ? 'too-big' : ''}`} aria-label={m.name}>
            <div className="size-text">
              <div className="size-head">
                <h3>{m.name}</h3>
                <span className="params">{formatParams(m.params)} parameters</span>
              </div>
              <p className="muted small">{m.blurb}</p>
              <p className="small shape">
                Licence: {m.license}. Download: {formatBytes(m.approx_bytes)}
              </p>
            </div>
            <div className="size-side">
              <FitLine fit={m.fit} />
              {m.downloaded ? (
                <div className="row-actions">
                  <button className="primary" disabled={tooBig} onClick={() => setChosen(m)}>
                    Use {m.name}
                  </button>
                </div>
              ) : state && 'received' in state ? (
                <div className="row-actions">
                  <progress aria-label={`Downloading ${m.name}`} value={state.received} max={state.total ?? m.approx_bytes} />
                  <span className="muted small">{formatBytes(state.received)}</span>
                  <button onClick={() => void window.aiw.cancelModelDownload(m.key)}>Cancel</button>
                </div>
              ) : (
                <div className="row-actions">
                  <button
                    disabled={tooBig}
                    onClick={() => {
                      setDl((d) => ({ ...d, [m.key]: { received: 0, total: null } }));
                      void window.aiw.downloadOpenModel(m.key);
                    }}
                  >
                    Download (~{Math.round(m.approx_bytes / 1e6)} MB)
                  </button>
                  {state && 'error' in state && <p className="error-text small">{state.error}</p>}
                </div>
              )}
            </div>
          </article>
        );
      })}
    </div>
  );
}

type Track = 'own' | 'open';

function TrackChoice({ value, onChange }: { value: Track; onChange: (t: Track) => void }) {
  const options: { key: Track; label: string; note: ReactNode }[] = [
    { key: 'own', label: 'Your own model', note: 'The model you trained in step 4' },
    { key: 'open', label: 'An open model', note: 'A small model others pretrained, downloaded once' },
  ];
  return (
    <section className="group">
      <h3>Which model becomes your chatbot?</h3>
      <div className="choices tiles" role="radiogroup" aria-label="Start from">
        {options.map((o) => (
          <button key={o.key} role="radio" aria-label={o.label} aria-checked={value === o.key} className="choice" onClick={() => onChange(o.key)}>
            <span className="choice-name">{o.label}</span> <span className="muted small">{o.note}</span>
          </button>
        ))}
      </div>
    </section>
  );
}

export function FinetuneStep() {
  const [draft, setDraft] = useDraft();
  const [track, setTrack] = useState<Track>('own');
  // Reward learning comes after this again.
  const started = (id: string, modelId: string) => setDraft((d) => ({ ...d, modelId, finetuneRunId: id, practiceRunId: null, chatted: false }));
  return (
    <StepFrame title="Chat fine-tuning" learn={learn}>
      {draft.finetuneRunId ? (
        <LiveRun
          key={draft.finetuneRunId}
          runId={draft.finetuneRunId}
          onNewRun={() => setDraft((d) => ({ ...d, finetuneRunId: null }))}
        />
      ) : (
        <>
          <TrackChoice value={track} onChange={setTrack} />
          {track === 'own' ? <OwnTrack onStarted={started} /> : <OpenTrack onStarted={started} />}
        </>
      )}
    </StepFrame>
  );
}
