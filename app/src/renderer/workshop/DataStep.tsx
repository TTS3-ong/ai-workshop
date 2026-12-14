import { useEffect, useState } from 'react';
import { DOWNLOADABLE } from '../../shared/catalog';
import type { DatasetEvent } from '../../shared/types';
import { formatBytes } from '../format';
import { withData, type CleanChoice } from './draft';
import { StepFrame } from './StepFrame';
import { useDraft, useGoTo } from './context';

interface Dataset { key: string; name: string; source: string; size_bytes: number; builtin: boolean }
interface Preview { chars: number; lines: number; distinct_chars: number; size_bytes: number; preview: string }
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
      <rect x="0" y="10" width="270" height="26" rx="0" fill="#222222" />
      <rect x="272" y="10" width="28" height="26" rx="0" fill="#f2f2f2" />
      <text x="135" y="28" textAnchor="middle" fill="#f2f2f2" fontSize="12">90 % training text</text>
      <text x="286" y="56" textAnchor="middle" fill="#f2f2f2" fontSize="11">10 %</text>
      <text x="300" y="70" textAnchor="end" fill="#8f8f8f" fontSize="11">validation, never trained on</text>
    </svg>
  );
}

const learn = (
  <>
    <p>A language model learns only from the text you give it. It picks up the spelling, the words and the style of that text, and nothing else.</p>
    <p>Shakespeare in, Shakespeare out. More text usually gives a better model, but training takes longer.</p>
    <SplitDiagram />
    <p>
      Before training, the text is split. The model trains on the first 90 %. The last 10 % is kept aside as <em>validation</em> text: the model
      never trains on it, so its score there shows whether it learned the language or just memorised its training text.
    </p>
  </>
);

export function DataStep() {
  const [draft, setDraft] = useDraft();
  const goTo = useGoTo();
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [choice, setChoice] = useState(draft.data);
  const [clean, setClean] = useState<CleanChoice>(draft.clean);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [downloads, setDownloads] = useState<Record<string, Download>>({});

  const loadDatasets = async () => {
    const r = await window.aiw.engineRequest<Dataset[]>('GET', '/datasets');
    if (r.status === 200 && Array.isArray(r.data)) setDatasets(r.data);
  };
  useEffect(() => {
    void loadDatasets();
    return window.aiw.onDatasetEvent((e: DatasetEvent) => {
      setDownloads((d) => {
        const next = { ...d };
        if (e.type === 'progress') next[e.key] = { phase: 'running', received: e.receivedBytes, total: e.totalBytes };
        else if (e.type === 'error') next[e.key] = { phase: 'error', message: e.message };
        else delete next[e.key];
        return next;
      });
      if (e.type === 'done') void loadDatasets();
    });
  }, []);

  useEffect(() => {
    if (!choice) return;
    let current = true;
    setPreview(null);
    setError(null);
    void window.aiw.engineRequest<Preview & { error?: string }>('POST', '/datasets/preview', { source: choice.source, clean }).then((r) => {
      if (!current) return;
      if (r.status === 200) setPreview(r.data);
      else setError(r.data?.error ?? 'The text could not be read.');
    });
    return () => {
      current = false;
    };
  }, [choice, clean]);

  const named = (d: Dataset) => DOWNLOADABLE.find((x) => x.key === d.key && !d.builtin)?.name ?? d.name;
  const chooseOwn = async (kind: 'file' | 'folder') => {
    const path = await window.aiw.chooseTextSource(kind);
    if (path) setChoice({ name: path.split(/[\\/]/).pop() || path, source: path });
  };
  const startDownload = (key: string) => {
    setDownloads((d) => ({ ...d, [key]: { phase: 'running', received: 0, total: null } }));
    void window.aiw.downloadDataset(key);
  };

  const next = (
    <button
      className="primary"
      data-tour="next"
      disabled={!choice || !preview || !!error}
      onClick={() => {
        setDraft(withData(draft, choice, clean));
        goTo('tokenizer');
      }}
    >
      Next: Tokenizer
    </button>
  );

  return (
    <StepFrame title="Data" learn={learn} next={next}>
      <div className="card">
        <h3>Choose the text to learn from</h3>
        <div className="choices" role="radiogroup" aria-label="Datasets">
          {datasets.map((d) => (
            <button
              key={d.source}
              role="radio"
              aria-checked={choice?.source === d.source}
              className="choice"
              data-tour={d.key === 'shakespeare' ? 'shakespeare' : undefined}
              onClick={() => setChoice({ name: named(d), source: d.source })}
            >
              <span className="choice-name">{named(d)}</span> <span className="muted small">{formatBytes(d.size_bytes)}</span>
            </button>
          ))}
        </div>
      </div>

      {DOWNLOADABLE.filter((x) => x.folder === 'datasets' && !datasets.some((d) => !d.builtin && d.key === x.key)).map((x) => {
        const dl = downloads[x.key];
        return (
          <div className="card" key={x.key}>
            <h3>{x.name}</h3>
            <p className="muted small">
              {x.blurb} Licence: {x.license}. Downloaded from the internet once, then stored on this computer.
            </p>
            {dl?.phase === 'running' ? (
              <div className="row-actions">
                <progress
                  aria-label={`Downloading ${x.name}`}
                  value={dl.received}
                  max={dl.total ?? x.approxBytes}
                />
                <span className="muted small">{formatBytes(dl.received)}</span>
                <button onClick={() => void window.aiw.cancelDownload(x.key)}>Cancel</button>
              </div>
            ) : (
              <div className="row-actions">
                <button onClick={() => startDownload(x.key)}>Download (~{Math.round(x.approxBytes / 1e6)} MB)</button>
                {dl?.phase === 'error' && <p className="error-text">{dl.message}</p>}
              </div>
            )}
          </div>
        );
      })}

      <div className="card">
        <h3>Use your own text</h3>
        <p className="muted small">Plain-text files (.txt, UTF-8). A folder uses every .txt file inside it.</p>
        <div className="row-actions">
          <button onClick={() => void chooseOwn('file')}>Choose a text file…</button>
          <button onClick={() => void chooseOwn('folder')}>Choose a folder…</button>
          {choice && !datasets.some((d) => d.source === choice.source) && <span className="muted small">{choice.source}</span>}
        </div>
      </div>

      {choice && (
        <div className="card">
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
        </div>
      )}

      {choice && (
        <div className="card">
          <h3>What the model will read</h3>
          {error ? (
            <p className="error-text">{error}</p>
          ) : preview ? (
            <>
              <p className="muted small">
                {preview.chars.toLocaleString('en')} characters, {preview.lines.toLocaleString('en')} lines,{' '}
                {preview.distinct_chars} different characters ({formatBytes(preview.size_bytes)})
              </p>
              <pre className="preview" aria-label="Preview">{preview.preview}</pre>
            </>
          ) : (
            <p className="muted small">Reading the text…</p>
          )}
        </div>
      )}
    </StepFrame>
  );
}
