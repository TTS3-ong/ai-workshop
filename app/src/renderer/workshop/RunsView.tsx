import { useEffect, useState } from 'react';
import type { SharePathKind } from '../../shared/types';
import { formatParams } from '../format';
import { useDraft, useGoTo, useRunsChanged } from './context';
import { LossChart, SERIES_COLORS } from './LossChart';
import { aiwFileName, importedMessage } from './share';
import { StepFrame } from './StepFrame';
import { ProjectCards, UpgradeDialog, type ProjectRun } from './Projects';
import { groupProjects, type Project } from './project-list';

interface RunRow {
  id: string;
  name: string;
  status: 'created' | 'running' | 'paused' | 'finished' | 'error';
  created_at: string;
  has_checkpoint: boolean;
  size_name: string | null;
  params: number | null;
  kind?: 'pretrain' | 'chat' | 'practice' | 'open';
  parent_name?: string | null;
  project?: string | null;
  version?: number | null;
  grown_from?: string | null;
  val_loss?: number | null;
  settings: {
    source: string;
    dataset?: string;
    tokenizer: { kind: 'char' | 'bpe'; vocab_size: number };
    model?: { n_layer: number; n_head: number; n_embd: number; block_size: number };
    train: { max_steps: number; batch_size: number; learning_rate: number };
    clean?: { lowercase?: boolean; collapse_whitespace?: boolean; ascii_only?: boolean };
  };
}

type RunDetail = RunRow & {
  metrics: { step: number; train_loss: number; val_loss: number | null }[];
  samples: { step: number; text: string }[];
};

/** Distinct colours come from a fixed palette of this many. */
const MAX_COMPARE = SERIES_COLORS.length;

const STATUS: Record<RunRow['status'], string> = {
  created: 'Not started',
  running: 'Training',
  paused: 'Paused',
  finished: 'Finished',
  error: 'Error',
};

const learn = (
  <>
    <p>
      A <strong>project</strong> is a model you named and the bigger versions grown out of it. <strong>Upgrade</strong> copies what the newest
      version learned into a bigger model, which then trains on the same text: it starts far ahead of a new model of that size.
    </p>
    <p>Every training run is saved here with its settings, its loss curves and what it wrote along the way.</p>
    <p>
      Comparing runs is how you find out how far your computer can go. Change <strong>one thing at a time</strong>, such as the model size, the
      number of steps or the learning rate, and compare the validation loss: lower is better. If two things change at once, you can't tell which one
      made the difference.
    </p>
  </>
);

function sizeOf(r: RunRow): string {
  if (r.size_name) return r.size_name;
  return r.params !== null ? `Custom (${formatParams(r.params)})` : 'Custom';
}

function typeOf(r: RunRow): string {
  if (r.kind === 'open') return 'Open model, chat fine-tune';
  if (r.kind === 'chat') return `Chat fine-tune of ${r.parent_name ?? 'a deleted run'}`;
  if (r.kind === 'practice') return `Reward learning of ${r.parent_name ?? 'a deleted run'}`;
  return 'Pretrained';
}

function tokenizerOf(r: RunRow): string {
  if (r.kind === 'open') return "Open model's";
  return r.settings.tokenizer.kind === 'char' ? 'Characters' : `Word pieces, ${r.settings.tokenizer.vocab_size}`;
}

function cleaningOf(r: RunRow): string {
  const c = r.settings.clean ?? {};
  const parts = [c.lowercase && 'Lowercase', c.collapse_whitespace && 'Collapsed spaces', c.ascii_only && 'ASCII only'].filter(Boolean);
  return parts.length ? parts.join(', ') : 'None';
}

function bestValidation(d: RunDetail): string {
  const vals = d.metrics.map((m) => m.val_loss).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  return vals.length ? Math.min(...vals).toFixed(3) : '—';
}

function formatDate(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('en', { dateStyle: 'medium', timeStyle: 'short' });
}

function Compare({ ids, dataName }: { ids: string[]; dataName: (r: RunRow) => string }) {
  const [details, setDetails] = useState<RunDetail[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let current = true;
    void Promise.all(ids.map((id) => window.aiw.engineRequest<RunDetail & { error?: string }>('GET', `/runs/${id}`))).then((rs) => {
      if (!current) return;
      const bad = rs.find((r) => r.status !== 200);
      if (bad) setError(bad.data?.error ?? 'A run could not be loaded.');
      else setDetails(rs.map((r) => r.data));
    });
    return () => {
      current = false;
    };
  }, [ids]);

  if (error) return <p className="error-text">{error}</p>;
  if (!details) return <p className="muted">Loading the runs…</p>;

  const series = details.map((d, i) => ({
    name: d.name,
    color: SERIES_COLORS[i],
    points: d.metrics.map((m) => ({ x: m.step, y: m.val_loss ?? NaN })),
  }));
  const rows: [string, (d: RunDetail) => string][] = [
    ['Type', typeOf],
    ['Model size', sizeOf],
    ['Parameters', (d) => (d.params !== null ? formatParams(d.params) : '—')],
    ['Context length', (d) => (d.kind === 'open' ? '512' : String(d.settings.model?.block_size ?? '—'))],
    ['Batch size', (d) => String(d.settings.train.batch_size)],
    ['Steps', (d) => d.settings.train.max_steps.toLocaleString('en')],
    ['Learning rate', (d) => String(d.settings.train.learning_rate)],
    ['Data', dataName],
    ['Cleaning', cleaningOf],
    ['Tokenizer', tokenizerOf],
    ['Best validation loss', bestValidation],
    ['Status', (d) => STATUS[d.status] ?? d.status],
  ];

  return (
    <section className="compare" aria-label="Comparison">
      <h3>Validation loss</h3>
      <LossChart series={series} />
      <div className="card table-wrap">
        <table className="compare-table" aria-label="Compared runs">
          <thead>
            <tr>
              <th scope="col">
                <span className="visually-hidden">Setting</span>
              </th>
              {details.map((d, i) => (
                <th key={d.id} scope="col">
                  <span className="swatch" style={{ background: SERIES_COLORS[i] }} aria-hidden="true" /> {d.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(([label, value]) => (
              <tr key={label}>
                <th scope="row">{label}</th>
                {details.map((d) => (
                  <td key={d.id}>{value(d)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="compare-samples">
        {details.map((d) => {
          const newest = d.samples[d.samples.length - 1];
          return (
            <div key={d.id} className="card">
              <h3>{d.name}</h3>
              {newest ? (
                <>
                  <span className="muted small">Step {newest.step.toLocaleString('en')}</span>
                  <pre className="written">{newest.text}</pre>
                </>
              ) : (
                <p className="muted small">No sample yet.</p>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}

export function RunsView() {
  const [draft, setDraft] = useDraft();
  const goTo = useGoTo();
  const [runs, setRuns] = useState<RunRow[] | null>(null);
  const [names, setNames] = useState<Record<string, string>>({});
  const [chatNames, setChatNames] = useState<Record<string, string>>({});
  const [error, setError] = useState<string | null>(null);
  const [checked, setChecked] = useState<string[]>([]);
  const [compared, setCompared] = useState<string[] | null>(null);

  const [notice, setNotice] = useState<{ text: string; error: boolean } | null>(null);
  const [sharing, setSharing] = useState(false);
  /** The run whose Delete button was pressed and now waits for "Delete for good". */
  const [confirming, setConfirming] = useState<string | null>(null);
  const [upgrading, setUpgrading] = useState<Project<ProjectRun> | null>(null);
  const runsChanged = useRunsChanged();

  async function loadRuns() {
    const r = await window.aiw.engineRequest<RunRow[] & { error?: string }>('GET', '/runs');
    if (r.status === 200 && Array.isArray(r.data)) setRuns(r.data);
    else {
      setError((r.data as { error?: string } | null)?.error ?? 'The runs could not be loaded.');
      setRuns((old) => old ?? []);
    }
  }

  /** Ask for a path, then send it to the engine; says how it went. */
  async function share(
    kind: SharePathKind,
    defaultName: string | undefined,
    request: (path: string) => Promise<{ status: number; data: unknown }>,
    done: (data: unknown, path: string) => string,
  ) {
    const path = await window.aiw.chooseSharePath(kind, defaultName);
    if (!path) return;
    setSharing(true);
    setNotice(null);
    try {
      const r = await request(path);
      if (r.status === 200) setNotice({ text: done(r.data, path), error: false });
      else setNotice({ text: (r.data as { error?: string } | null)?.error ?? 'That did not work. Try again.', error: true });
    } finally {
      setSharing(false);
    }
  }

  const exportAiw = (r: RunRow) =>
    share('save-aiw', aiwFileName(r.name), (path) => window.aiw.engineRequest('POST', `/runs/${r.id}/export`, { path }),
      (_d, path) => `Saved ${r.name} to ${path}. Send this file to a friend: they open it with Import.`);

  const exportHf = (r: RunRow) =>
    share('hf-folder', undefined, (path) => window.aiw.engineRequest('POST', `/runs/${r.id}/export-hf`, { path }),
      (_d, path) => `Saved ${r.name} for Hugging Face in ${path}. Upload the files in that folder to a new model on huggingface.co.`);

  const importAiw = () =>
    share('open-aiw', undefined, (path) => window.aiw.engineRequest('POST', '/runs/import', { path }), (data) => {
      void loadRuns();
      return importedMessage(data as { name: string; needs_model: { key: string; name: string } | null });
    });

  async function deleteRun(r: RunRow) {
    setConfirming(null);
    setNotice(null);
    const res = await window.aiw.engineRequest('POST', `/runs/${r.id}/delete`);
    if (res.status !== 200) {
      setNotice({ text: (res.data as { error?: string } | null)?.error ?? 'The run could not be deleted. Try again.', error: true });
      return;
    }
    setNotice({ text: `Deleted ${r.name}.`, error: false });
    setChecked((c) => c.filter((x) => x !== r.id));
    setCompared((c) => (c && c.includes(r.id) ? null : c));
    if (draft.activeRunId === r.id) setDraft({ ...draft, activeRunId: null });
    runsChanged();
    void loadRuns();
  }

  useEffect(() => {
    void loadRuns();
    void window.aiw.engineRequest<{ source: string; name: string }[]>('GET', '/datasets').then((r) => {
      if (r.status === 200 && Array.isArray(r.data)) setNames(Object.fromEntries(r.data.map((d) => [d.source, d.name])));
    });
    void window.aiw.engineRequest<{ source: string; name: string }[]>('GET', '/chat-datasets').then((r) => {
      if (r.status === 200 && Array.isArray(r.data)) setChatNames(Object.fromEntries(r.data.map((d) => [d.source, d.name])));
    });
  }, []);

  const dataName = (r: RunRow) => {
    if ((r.kind === 'chat' || r.kind === 'open') && r.settings.dataset) {
      const d = r.settings.dataset;
      return chatNames[d] ?? d.replace(/\.jsonl$/, '');
    }
    const source = r.settings.source;
    return names[source] ?? source.split(/[\\/]/).filter(Boolean).pop() ?? source;
  };

  function toggle(id: string, on: boolean) {
    setChecked((c) => (on ? [...c, id] : c.filter((x) => x !== id)));
  }

  function open(id: string) {
    setDraft({ ...draft, activeRunId: id });
    goTo('training');
  }

  // Keep the list's order (newest first), so each run keeps its colour.
  const selected = runs ? runs.filter((r) => checked.includes(r.id)).map((r) => r.id) : [];

  return (
    <StepFrame title="Projects" learn={learn}>
      {error && <p className="error-text">{error}</p>}
      <div className="row-actions">
        <button disabled={sharing} onClick={() => void importAiw()}>
          Import a model
        </button>
        <span className="muted small">Open an .aiw file a friend shared with you.</span>
      </div>
      {sharing && <p className="muted">Working on it… Big models take a while.</p>}
      {notice && (
        <p className={notice.error ? 'error-text' : 'muted'} role={notice.error ? 'alert' : 'status'}>
          {notice.text}
        </p>
      )}
      {runs === null ? (
        <p className="muted">Loading the runs…</p>
      ) : runs.length === 0 ? (
        <p className="muted">No runs yet. Train a model in step 4 to see it here.</p>
      ) : (
        <>
          <ProjectCards projects={groupProjects(runs)} onUpgrade={setUpgrading} />
          <h3 className="section-title">All runs</h3>
          <div className="card table-wrap">
            <table className="runs-table" aria-label="Runs">
              <thead>
                <tr>
                  <th scope="col">
                    <span className="visually-hidden">Select</span>
                  </th>
                  <th scope="col">Name</th>
                  <th scope="col">Type</th>
                  <th scope="col">Model size</th>
                  <th scope="col">Data</th>
                  <th scope="col">Tokenizer</th>
                  <th scope="col">Status</th>
                  <th scope="col">Created</th>
                  <th scope="col">
                    <span className="visually-hidden">Open</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => {
                  const on = checked.includes(r.id);
                  return (
                    <tr key={r.id}>
                      <td>
                        <input
                          type="checkbox"
                          aria-label={`Select ${r.name}`}
                          checked={on}
                          disabled={!on && checked.length >= MAX_COMPARE}
                          onChange={(e) => toggle(r.id, e.target.checked)}
                        />
                      </td>
                      <td>{r.name}</td>
                      <td>{typeOf(r)}</td>
                      <td>{sizeOf(r)}</td>
                      <td>{dataName(r)}</td>
                      <td>{tokenizerOf(r)}</td>
                      <td>{STATUS[r.status] ?? r.status}</td>
                      <td className="muted">{formatDate(r.created_at)}</td>
                      <td className="run-buttons">
                        <button onClick={() => open(r.id)}>Open</button>
                        {r.has_checkpoint && r.status !== 'running' && (
                          <>
                            <button disabled={sharing} aria-label={`Export ${r.name}`} onClick={() => void exportAiw(r)}>
                              Export
                            </button>
                            <button disabled={sharing} aria-label={`Export ${r.name} for Hugging Face`} onClick={() => void exportHf(r)}>
                              Hugging Face
                            </button>
                          </>
                        )}
                        {r.status !== 'running' &&
                          (confirming === r.id ? (
                            <>
                              <button className="danger" aria-label={`Delete ${r.name} for good`} onClick={() => void deleteRun(r)}>
                                Delete for good
                              </button>
                              <button onClick={() => setConfirming(null)}>Cancel</button>
                            </>
                          ) : (
                            <button aria-label={`Delete ${r.name}`} onClick={() => setConfirming(r.id)}>
                              Delete
                            </button>
                          ))}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="row-actions">
            <button className="primary" disabled={selected.length < 2} onClick={() => setCompared(selected)}>
              Compare selected
            </button>
            <span className="muted small">
              {checked.length >= MAX_COMPARE ? `Up to ${MAX_COMPARE} runs can be compared at once.` : 'Tick two or more runs to compare them.'}
            </span>
          </div>
          {compared && <Compare key={compared.join()} ids={compared} dataName={dataName} />}
        </>
      )}
      {upgrading && (
        <UpgradeDialog
          project={upgrading}
          onClose={() => setUpgrading(null)}
          onStarted={(id) => {
            setUpgrading(null);
            runsChanged();
            open(id);
          }}
        />
      )}
    </StepFrame>
  );
}
