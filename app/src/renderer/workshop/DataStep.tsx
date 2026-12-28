import { useEffect, useState } from 'react';
import { DOWNLOADABLE } from '../../shared/catalog';
import type { DatasetEvent } from '../../shared/types';
import { formatBytes } from '../format';
import { reload, useEngine, useLast } from '../engine-cache';
import { sourceOf, withData, type CleanChoice, type TextChoice } from './draft';
import { StepFrame } from './StepFrame';
import { useDraft, useGoTo } from './context';

interface Dataset { key: string; name: string; source: string; size_bytes: number; builtin: boolean }
interface Preview { chars: number; lines: number; distinct_chars: number; size_bytes: number; previews: { source: string; text: string }[] }
type Download = { phase: 'running'; received: number; total: number | null } | { phase: 'error'; message: string };

const CLEANING: { key: keyof CleanChoice; label: string; note: string }[] = [
  { key: 'lowercase', label: 'Lowercase everything', note: 'The model no longer has to learn capital letters, so it has less to learn.' },
  {
    key: 'collapse_whitespace',
    label: 'Collapse extra spaces and blank lines',
    note: 'Runs of spaces and blank lines carry little meaning but cost training time.',
  },
  {
    key: 'ascii_only',
    label: 'Keep only ASCII characters (é becomes e)',
    note: 'Fewer different characters to learn. Text in other alphabets is removed.',
  },
];

function SplitDiagram() {
  return (
    <svg viewBox="0 0 300 74" role="img" aria-label="The text is split: 90 % for training, 10 % for validation">
      <rect x="0" y="8" width="266" height="28" rx="2" fill="var(--paper)" />
      <rect x="272" y="8" width="28" height="28" rx="2" fill="var(--scrap-1)" />
      <text x="133" y="27" textAnchor="middle" fill="var(--ink)" fontSize="12">90 % training text</text>
      <text x="286" y="54" textAnchor="middle" fill="var(--text)" fontSize="11">10 %</text>
      <text x="300" y="70" textAnchor="end" fill="var(--muted)" fontSize="11">validation, never trained on</text>
    </svg>
  );
}

const learn = (
  <>
    <p>A language model learns only from the text you give it. It picks up the spelling, the words and the style of that text, and nothing else.</p>
    <p>Shakespeare in, Shakespeare out. More text usually gives a better model, but training takes longer.</p>
    <p>You can choose several texts. The model then learns from all of them mixed together, and a long text counts for more than a short one.</p>
    <SplitDiagram />
    <p>
      Before training, the text is split. The model trains on the first 90 %. The last 10 % of each text is kept aside as <em>validation</em> text: the model
      never trains on it, so its score there shows whether it learned the language or just memorised its training text.
    </p>
  </>
);

export function DataStep() {
  const [draft, setDraft] = useDraft();
  const goTo = useGoTo();
  const datasets = useEngine<Dataset[]>('/datasets', '').data;
  /** The ticked texts, and every text of the user's own that was added on this visit. */
  const [chosen, setChosen] = useState<TextChoice[]>(draft.data ?? []);
  const [added, setAdded] = useState<TextChoice[]>(draft.data ?? []);
  const [clean, setClean] = useState<CleanChoice>(draft.clean);
  const [downloads, setDownloads] = useState<Record<string, Download>>({});
  const { data: preview, error } = useEngine<Preview>(
    chosen.length ? '/datasets/preview' : null,
    'The text could not be read.',
    chosen.length ? { source: sourceOf(chosen), clean } : undefined,
  );
  // The text shown before stays until the new one is there.
  const shown = useLast(preview);

  useEffect(
    () =>
      window.aiw.onDatasetEvent((e: DatasetEvent) => {
        setDownloads((d) => {
          const next = { ...d };
          if (e.type === 'progress') next[e.key] = { phase: 'running', received: e.receivedBytes, total: e.totalBytes };
          else if (e.type === 'error') next[e.key] = { phase: 'error', message: e.message };
          else delete next[e.key];
          return next;
        });
        if (e.type === 'done') void reload('/datasets');
      }),
    [],
  );

  const named = (d: Dataset) => DOWNLOADABLE.find((x) => x.key === d.key && !d.builtin)?.name ?? d.name;
  const chooseOwn = async (kind: 'file' | 'folder') => {
    const path = await window.aiw.chooseTextSource(kind);
    if (!path) return;
    const text = { name: path.split(/[\\/]/).pop() || path, source: path };
    const without = (texts: TextChoice[]) => texts.filter((t) => t.source !== path);
    setAdded((a) => [...without(a), text]);
    setChosen((c) => [...without(c), text]);
  };
  const own = datasets ? added.filter((t) => !datasets.some((d) => d.source === t.source)) : [];
  const rows = [
    ...(datasets ?? []).map((d) => ({ name: named(d), source: d.source, note: formatBytes(d.size_bytes), path: undefined })),
    ...own.map((t) => ({ ...t, note: 'Your own text', path: t.source })),
  ];
  /** In the order of the list, so ticking a text off and on again changes nothing. */
  const toggle = (source: string) => {
    const on = (r: TextChoice) => (r.source === source) !== chosen.some((c) => c.source === r.source);
    setChosen(rows.filter(on).map(({ name, source }) => ({ name, source })));
  };
  const nameOf = (source: string) => rows.find((r) => r.source === source)?.name ?? source;
  const startDownload = (key: string) => {
    setDownloads((d) => ({ ...d, [key]: { phase: 'running', received: 0, total: null } }));
    void window.aiw.downloadDataset(key);
  };

  const next = (
    <button
      className="primary"
      data-tour="next"
      disabled={!chosen.length || !preview}
      onClick={() => {
        setDraft(withData(draft, chosen, clean));
        goTo('tokenizer');
      }}
    >
      Next: Tokenizer
    </button>
  );

  return (
    <StepFrame title="Data" learn={learn} next={next}>
      <div className="split">
        <div className="tools">
          <section className="group">
            <h3>Choose one or more texts to learn from</h3>
            <div className="choices listed" role="group" aria-label="Datasets">
              {rows.map((r) => (
                <label
                  key={r.source}
                  className="choice"
                  title={r.path}
                  data-tour={r.source === 'shakespeare' ? 'shakespeare' : undefined}
                >
                  <input type="checkbox" checked={chosen.some((c) => c.source === r.source)} onChange={() => toggle(r.source)} />
                  <span className="choice-name">{r.name}</span> <span className="muted small">{r.note}</span>
                </label>
              ))}
            </div>
          </section>

          {DOWNLOADABLE.filter((x) => x.folder === 'datasets' && !datasets?.some((d) => !d.builtin && d.key === x.key)).map((x) => {
            const dl = downloads[x.key];
            return (
              <section className="group" key={x.key}>
                <h3>{x.name}</h3>
                <p className="muted small">
                  {x.blurb} Licence: {x.license}. Downloaded from the internet once, then stored on this computer.
                </p>
                {dl?.phase === 'running' ? (
                  <div className="row-actions">
                    <progress aria-label={`Downloading ${x.name}`} value={dl.received} max={dl.total ?? x.approxBytes} />
                    <span className="muted small tabular">{formatBytes(dl.received)}</span>
                    <button onClick={() => void window.aiw.cancelDownload(x.key)}>Cancel</button>
                  </div>
                ) : (
                  <div className="row-actions">
                    <button onClick={() => startDownload(x.key)}>Download (~{Math.round(x.approxBytes / 1e6)} MB)</button>
                    {dl?.phase === 'error' && <p className="error-text">{dl.message}</p>}
                  </div>
                )}
              </section>
            );
          })}

          <section className="group">
            <h3>Use your own text</h3>
            <p className="muted small">Plain-text files (.txt, UTF-8). A folder uses every .txt file inside it.</p>
            <div className="row-actions">
              <button onClick={() => void chooseOwn('file')}>Choose a text file…</button>
              <button onClick={() => void chooseOwn('folder')}>Choose a folder…</button>
            </div>
          </section>

          {chosen.length > 0 && (
            <section className="group">
              <h3>Cleaning</h3>
              <div className="checks">
                {CLEANING.map((c) => (
                  <label key={c.key} className="check">
                    <input type="checkbox" checked={clean[c.key]} onChange={(e) => setClean({ ...clean, [c.key]: e.target.checked })} />
                    <span>
                      {c.label}
                      <span className="muted small"> {c.note}</span>
                    </span>
                  </label>
                ))}
              </div>
            </section>
          )}
        </div>

        <section className="group reading">
          <h3>What the model will read</h3>
          {error ? (
            <p className="error-text">{error}</p>
          ) : chosen.length > 0 && shown ? (
            <div className="paper sheet-of-text" aria-busy={!preview}>
              <p className="muted small">
                {shown.chars.toLocaleString('en')} characters, {shown.lines.toLocaleString('en')} lines,{' '}
                {shown.distinct_chars} different characters ({formatBytes(shown.size_bytes)})
              </p>
              {shown.previews.length === 1 ? (
                <pre className="preview" aria-label="Preview">{shown.previews[0].text}</pre>
              ) : (
                <ol className="previews" aria-label="Preview">
                  {shown.previews.map((p) => (
                    <li key={p.source}>
                      <p className="muted small">{nameOf(p.source)}</p>
                      <pre className="preview">{p.text}</pre>
                    </li>
                  ))}
                </ol>
              )}
            </div>
          ) : (
            <div className="paper sheet-of-text">{chosen.length > 0 && <p className="muted small">Reading the text…</p>}</div>
          )}
        </section>
      </div>
    </StepFrame>
  );
}
