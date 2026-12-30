import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { reload, useEngine } from '../engine-cache';
import { shortDate } from '../format';
import { BotTest } from './BotTest';
import { useDraft } from './context';
import type { RunRow } from './FinetuneStep';
import { errorOf } from './LiveRun';
import { Memory, memoryPath } from './Memory';
import { groupModels, stepName, type Model } from './models';
import { StepFrame } from './StepFrame';

type Message = { role: 'user' | 'assistant'; content: string };
/** One bot's side of the chat: its history, whether it is answering, and its last error. */
type Column = { messages: Message[]; thinking: boolean; error: string | null };
const emptyColumn: Column = { messages: [], thinking: false, error: null };

const learn = (
  <>
    <p>
      A chat is the training format again. Each time you send a message, the whole conversation so far is written out as "User: …" and
      "Assistant: …" turns and sent to the model. The model continues after the last "Assistant: " one token at a time, until it writes
      a blank line, which ends its turn, or reaches the reply length.
    </p>
    <p>
      The model itself remembers nothing. It only sees what fits in its <strong>context</strong>, the number of tokens it can read at once.
      In a long chat the oldest turns are left out, so it forgets the start of the conversation.
    </p>
    <p>
      The <strong>memory</strong> helps with that. When you tell a bot something about you, like "My name is Tom" or "Remember that I have a
      test on Monday", the app saves it as a short note. Before each reply, the notes that fit your message best are written in front of the
      conversation, up to five, and the bot learned in fine-tuning to use them. So it still knows them in a new conversation, and after more
      training. Every model has notes of its own. They stay on this computer, and are left out when you share the model.
    </p>
    <p>
      Small models make things up. A reply can sound sure and still be wrong, and replies are shown exactly as the model wrote them.
    </p>
    <p>
      Try a model that was not fine-tuned, too: it has never seen a conversation, so it doesn't answer in turns. You can also
      compare your bot with one of its own earlier steps, to see what the last one changed.
    </p>
    <p>
      The <strong>test</strong> asks a bot fine-tuned on Everyday chat and instructions 50 small questions for each skill, like spelling or
      counting. Only the whole right answer counts. Every bot gets the same questions, and reward learning never practises them, so the
      scores show whether a bigger model or more training paid off. In the test a bot always gives its most likely answer; in the chat it
      picks a little at random, so there it can get a few more wrong.
    </p>
  </>
);

const NOT_TUNED = 'not fine-tuned';

export function botType(run: RunRow): string {
  if (run.kind === 'chat') return 'chat fine-tuned';
  if (run.kind === 'practice' && run.settings.dataset) return 'chat fine-tuned, practised';
  if (run.kind === 'open') return 'open model, chat fine-tuned';
  return NOT_TUNED;
}

/** The model the steps work on; before one was chosen, the newest that learned to chat. */
function defaultBot(models: Model<RunRow>[], modelId: string | null): Model<RunRow> | undefined {
  return models.find((m) => m.id === modelId) ?? models.find((m) => botType(m.current) !== NOT_TUNED) ?? models[0];
}

function BotSelect({
  label,
  bots,
  value,
  disabled,
  onChange,
}: {
  label: string;
  bots: { id: string; label: string }[];
  value: string;
  disabled: boolean;
  onChange: (id: string) => void;
}) {
  return (
    <label className="field">
      <span>{label}</span>
      <select className="wide" aria-label={label} value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
        {bots.map((b) => (
          <option key={b.id} value={b.id}>
            {b.label}
          </option>
        ))}
      </select>
    </label>
  );
}

function Conversation({ title, column }: { title: string | null; column: Column }) {
  const list = useRef<HTMLOListElement>(null);
  // The newest message stays in view.
  useEffect(() => {
    if (list.current) list.current.scrollTop = list.current.scrollHeight;
  }, [column.messages.length, column.thinking]);
  return (
    <div className="chat-column">
      {title && <h3>{title}</h3>}
      <ol className="conversation" aria-label="Conversation" ref={list}>
        {column.messages.map((m, i) =>
          m.role === 'user' ? (
            <li key={i} className="user">
              {m.content}
            </li>
          ) : (
            <li key={i} className="bot">
              {m.content === '' ? <span className="muted">(no answer)</span> : m.content}
            </li>
          ),
        )}
        {column.thinking && <li className="thinking muted">Thinking…</li>}
      </ol>
      {column.error && (
        <p className="error-text small" role="alert">
          {column.error}
        </p>
      )}
    </div>
  );
}

export function ChatStep() {
  const [draft, setDraft] = useDraft();
  const answer = useEngine<RunRow[]>('/runs', '');
  const models = answer.error !== null ? [] : answer.data && groupModels(answer.data).filter((m) => m.current.has_checkpoint);
  const model = defaultBot(models ?? [], draft.modelId);
  const first = model?.current.id ?? '';
  /** To compare with: every model, and the earlier steps of each. At first what the model was before its last step. */
  const others = (models ?? []).flatMap((m) =>
    m.runs
      .filter((r) => r.has_checkpoint)
      .map((r) => ({
        id: r.id,
        modelId: m.id,
        name: r === m.current ? m.name : `${m.name} (earlier: ${stepName(r)})`,
        label: r === m.current ? `${m.name} — ${botType(r)}` : `Earlier step: ${stepName(r)} — ${m.name}, ${shortDate(r.created_at)}`,
      })),
  );
  const [picked, setPicked] = useState<string | null>(null);
  const second = others.find((b) => b.id === picked) ?? others.find((b) => b.id === model?.current.settings.parent) ?? others.find((b) => b.id !== first) ?? others[0];
  const [compare, setCompare] = useState(false);
  const [columns, setColumns] = useState<[Column, Column]>([emptyColumn, emptyColumn]);
  const [text, setText] = useState('');
  const [temperature, setTemperature] = useState('0.8');
  const [useTopK, setUseTopK] = useState(true);
  const [topK, setTopK] = useState('40');
  const [length, setLength] = useState('200');

  const k = Number(topK);
  const topKOk = !useTopK || (Number.isInteger(k) && k >= 1 && k <= 200);
  const len = Number(length);
  const lengthOk = Number.isInteger(len) && len >= 1 && len <= 1000;
  const waiting = columns[0].thinking || columns[1].thinking;
  const canSend = text.trim() !== '' && first !== '' && topKOk && lengthOk && !waiting;

  const setColumn = (i: 0 | 1, f: (c: Column) => Column) =>
    setColumns((cs) => (i === 0 ? [f(cs[0]), cs[1]] : [cs[0], f(cs[1])]));

  async function ask(i: 0 | 1, runId: string, history: Message[]) {
    const r = await window.aiw.engineRequest<{ reply: string }>('POST', `/runs/${runId}/chat`, {
      messages: history,
      max_new_tokens: len,
      temperature: Number(temperature),
      top_k: useTopK ? k : null,
    });
    setColumn(i, (c) =>
      r.status === 200
        ? { messages: [...c.messages, { role: 'assistant', content: r.data.reply }], thinking: false, error: null }
        : { ...c, thinking: false, error: errorOf(r, 'The bot could not answer.') },
    );
    if (r.status === 200) setDraft((d) => ({ ...d, chatted: true }));
    void reload(memoryPath(runId)); // it may have learned something about the user
  }

  function send() {
    if (!canSend) return;
    const message: Message = { role: 'user', content: text.trim() };
    setText('');
    const bots: [0 | 1, string][] = compare ? [[0, first], [1, second.id]] : [[0, first]];
    for (const [i, runId] of bots) {
      const history = [...columns[i].messages, message];
      setColumn(i, () => ({ messages: history, thinking: true, error: null }));
      void ask(i, runId, history);
    }
  }

  function onKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  }

  return (
    <StepFrame title="Chat" learn={learn}>
      {models === null ? (
        <p className="muted">Loading your bots…</p>
      ) : !model ? (
        <p className="muted">Train or fine-tune a model first.</p>
      ) : (
        <div className="split chat-split">
          <div className="tools">
            <section className="group">
              <BotSelect
                label="Bot"
                bots={models.map((m) => ({ id: m.id, label: `${m.name} — ${botType(m.current)}` }))}
                value={model.id}
                disabled={waiting}
                onChange={(id) => {
                  // Switching the first bot leaves the second where it is.
                  if (compare) setPicked(second.id);
                  setDraft((d) => ({ ...d, modelId: id }));
                  setColumn(0, () => emptyColumn);
                }}
              />
              <label className="check">
                <input type="checkbox" checked={compare} disabled={waiting} onChange={(e) => setCompare(e.target.checked)} />
                <span>Compare with another bot</span>
              </label>
              {compare && (
                <BotSelect
                  label="Second bot"
                  bots={others}
                  value={second.id}
                  disabled={waiting}
                  onChange={(id) => {
                    setPicked(id);
                    setColumn(1, () => emptyColumn);
                  }}
                />
              )}
              <p className="muted small">Small models make things up, and a model that was not fine-tuned does not answer in turns.</p>
            </section>
            <Memory runId={first} title={compare && second.modelId !== model.id ? `Memory of ${model.name}` : 'Memory'} />
            {compare && second.modelId !== model.id && <Memory runId={second.id} title={`Memory of ${second.name}`} />}
            <BotTest key={`${first} ${compare ? second.id : ''}`} first={first} second={compare && second.id !== first ? second.id : null} />
            <details className="group advanced">
              <summary>Settings</summary>
              <label className="field">
                <span>Temperature</span>
                <input
                  type="range"
                  aria-label="Temperature"
                  min={0.1}
                  max={2}
                  step={0.1}
                  value={temperature}
                  onChange={(e) => setTemperature(e.target.value)}
                />
                <span className="tabular">{Number(temperature).toFixed(1)}</span>
              </label>
              <div className="field">
                <label className="check">
                  <input type="checkbox" checked={useTopK} onChange={(e) => setUseTopK(e.target.checked)} />
                  <span>Only pick from the top k tokens</span>
                </label>
                <input type="number" min={1} max={200} value={topK} disabled={!useTopK} aria-label="k" onChange={(e) => setTopK(e.target.value)} />
              </div>
              {!topKOk && <p className="error-text small">k must be a whole number from 1 to 200.</p>}
              <label className="field">
                <span>Reply length</span>
                <input type="number" min={1} max={1000} value={length} onChange={(e) => setLength(e.target.value)} />
                <span className="muted small">tokens</span>
              </label>
              {!lengthOk && <p className="error-text small">The reply length must be a whole number from 1 to 1000.</p>}
            </details>
          </div>

          <div className={`chat ${compare ? 'two' : ''}`}>
            <div className="chat-columns">
              <Conversation title={compare ? model.name : null} column={columns[0]} />
              {compare && <Conversation title={second.name} column={columns[1]} />}
            </div>
            <label className="field stacked">
              <span>Message</span>
              <textarea
                className="on-paper"
                rows={2}
                value={text}
                maxLength={10_000}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={onKey}
                placeholder="Write a message. Enter sends, Shift+Enter starts a new line."
              />
            </label>
            <div className="actions">
              <button disabled={waiting} onClick={() => setColumns([emptyColumn, emptyColumn])}>
                New conversation
              </button>
              <button className="primary" disabled={!canSend} onClick={send}>
                Send
              </button>
            </div>
          </div>
        </div>
      )}
    </StepFrame>
  );
}
