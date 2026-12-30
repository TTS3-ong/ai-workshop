import { Fragment, useEffect, useMemo, useState } from 'react';
import type { SharePathKind } from '../../shared/types';
import { useEngine } from '../engine-cache';
import { formatParams, shortDate } from '../format';
import { textNames, withNewModel } from './draft';
import { useDraft, useGoTo, useRunsChanged } from './context';
import { LossChart, SERIES_COLORS } from './LossChart';
import { groupModels, openRun, pathText, pathTo, stepName, stepOf, type Model, type ModelRun } from './models';
import { exportFileName, importedMessage } from './share';
import { StepFrame } from './StepFrame';
import { ProjectCards, UpgradeDialog, type ProjectRun } from './Projects';
import { groupProjects, type Project } from './project-list';

interface RunRow extends ModelRun {
  status: 'created' | 'running' | 'paused' | 'finished' | 'error';
  created_at: string;
  size_name: string | null;
  params: number | null;
  kind?: 'pretrain' | 'chat' | 'practice' | 'open';
  project?: string | null;
  version?: number | null;
  grown_from?: string | null;
  val_loss?: number | null;
  settings: {
    parent?: string | null;
    source: string | string[];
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
      Below, every model has one row. Training, chat fine-tuning and reward learning all continue the same model. If one of them made it
      worse, open its <strong>Steps</strong> and go back to an earlier one: Chat then uses that one, and the next step starts from it.
    </p>
    <p>
      Comparing models is how you find out how far your computer can go. Change <strong>one thing at a time</strong>, such as the model size, the
      number of steps or the learning rate, and compare the validation loss: lower is better. If two things change at once, you can't tell which one
      made the difference.
    </p>
  </>
);

function sizeOf(r: RunRow): string {
  if (r.size_name) return r.size_name;
  return r.params !== null ? `Custom (${formatParams(r.params)})` : 'Custom';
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

/** A run as it is named next to runs of other models: training is what a model is compared by. */
const nameOf = (r: RunRow) => ((r.kind ?? 'pretrain') === 'pretrain' ? r.model_name : `${r.model_name} (${stepName(r)})`);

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

  const series = useMemo(
    () =>
      (details ?? []).map((d, i) => ({
        name: nameOf(d),
        color: SERIES_COLORS[i],
        points: d.metrics.map((m) => ({ x: m.step, y: m.val_loss ?? NaN })),
      })),
    [details],
  );

  if (error) return <p className="error-text">{error}</p>;
  if (!details) return <p className="muted">Loading the runs…</p>;

  const rows: [string, (d: RunDetail) => string][] = [
    ['Step', stepName],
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
      <div className="table-wrap">
        <table className="compare-table" aria-label="Compared runs">
          <thead>
            <tr>
              <th scope="col">
                <span className="visually-hidden">Setting</span>
              </th>
              {details.map((d, i) => (
                <th key={d.id} scope="col">
                  <span className="swatch" style={{ background: SERIES_COLORS[i] }} aria-hidden="true" /> {nameOf(d)}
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
            <div key={d.id} className="group">
              <h3>{nameOf(d)}</h3>
              {newest ? (
                <div className="paper sheet-of-text">
                  <span className="muted small">Step {newest.step.toLocaleString('en')}</span>
                  <pre className="written">{newest.text}</pre>
                </div>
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
  const [, setDraft] = useDraft();
  const goTo = useGoTo();
  const { data, error } = useEngine<RunRow[]>('/runs', 'The runs could not be loaded.');
  const runs = data ?? (error === null ? null : []);
  const datasets = useEngine<{ source: string; name: string }[]>('/datasets', '').data;
  const chatSets = useEngine<{ source: string; name: string }[]>('/chat-datasets', '').data;
  const [checked, setChecked] = useState<string[]>([]);
  const [compared, setCompared] = useState<string[] | null>(null);

  const [notice, setNotice] = useState<{ text: string; error: boolean } | null>(null);
  const [sharing, setSharing] = useState(false);
  /** The model (or the one step of it) whose Delete button was pressed and now waits for "Delete for good". */
  const [confirming, setConfirming] = useState<string | null>(null);
  /** The model whose steps are shown. */
  const [unfolded, setUnfolded] = useState<string | null>(null);
  const [upgrading, setUpgrading] = useState<Project<ProjectRun> | null>(null);
  const runsChanged = useRunsChanged();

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
    share('save-aiw', exportFileName(r.model_name, '.aiw'), (path) => window.aiw.engineRequest('POST', `/runs/${r.id}/export`, { path }),
      (_d, path) => `Saved ${r.model_name} to ${path}. Send this file to a friend: they open it with Import.`);

  const exportHf = (r: RunRow) =>
    share('hf-folder', undefined, (path) => window.aiw.engineRequest('POST', `/runs/${r.id}/export-hf`, { path }),
      (_d, path) => `Saved ${r.model_name} for Hugging Face in ${path}. Upload the files in that folder to a new model on huggingface.co.`);

  const exportGguf = (r: RunRow) =>
    share('save-gguf', exportFileName(r.model_name, '.gguf'), (path) => window.aiw.engineRequest('POST', `/runs/${r.id}/export-gguf`, { path }),
      (_d, path) =>
        `Saved ${r.model_name} for LM Studio to ${path}. Put the file in LM Studio's models folder, inside two folders such as me/my-model, then choose it in LM Studio's chat.`);

  const importAiw = () =>
    share('open-aiw', undefined, (path) => window.aiw.engineRequest('POST', '/runs/import', { path }), (data) => {
      runsChanged();
      return importedMessage(data as { name: string; needs_model: { key: string; name: string } | null });
    });

  /** Delete a whole model, or one step of it. */
  async function remove(what: 'delete-model' | 'delete', r: RunRow, gone: RunRow[], label: string) {
    setConfirming(null);
    setNotice(null);
    const res = await window.aiw.engineRequest('POST', `/runs/${r.id}/${what}`);
    if (res.status !== 200) {
      setNotice({ text: (res.data as { error?: string } | null)?.error ?? 'It could not be deleted. Try again.', error: true });
      return;
    }
    setNotice({ text: `Deleted ${label}.`, error: false });
    const isGone = (id: string | null) => gone.some((x) => x.id === id);
    setChecked((c) => c.filter((x) => !isGone(x)));
    setCompared((c) => (c && c.some(isGone) ? null : c));
    const kept = (id: string | null) => (isGone(id) ? null : id);
    setDraft((d) => ({ ...d, activeRunId: kept(d.activeRunId), finetuneRunId: kept(d.finetuneRunId), practiceRunId: kept(d.practiceRunId) }));
    runsChanged();
  }

  async function goBack(m: Model<RunRow>, r: RunRow) {
    setNotice(null);
    const res = await window.aiw.engineRequest('POST', `/runs/${r.id}/use`);
    if (res.status === 200) {
      setNotice({ text: `${m.name} is back at this step: ${stepName(r)}, ${shortDate(r.created_at)}.`, error: false });
      setDraft((d) => (d.modelId === m.id ? openRun(d, m, r) : d));
    } else setNotice({ text: (res.data as { error?: string } | null)?.error ?? 'That did not work. Try again.', error: true });
    runsChanged();
  }

  const dataName = (r: RunRow) => {
    if ((r.kind === 'chat' || r.kind === 'open') && r.settings.dataset) {
      const d = r.settings.dataset;
      return chatSets?.find((x) => x.source === d)?.name ?? d.replace(/\.jsonl$/, '');
    }
    const nameOf = (source: string) =>
      datasets?.find((x) => x.source === source)?.name ?? source.split(/[\\/]/).filter(Boolean).pop() ?? source;
    return textNames([r.settings.source].flat().map(nameOf));
  };

  function toggle(id: string, on: boolean) {
    setChecked((c) => (on ? [...c, id] : c.filter((x) => x !== id)));
  }

  function open(m: Model<RunRow>, r: RunRow) {
    setDraft((d) => openRun(d, m, r));
    goTo(stepOf(r));
  }

  const models = groupModels(runs ?? []);
  /** What a model learned from: the texts it read, and the conversations of its last chat fine-tuning. */
  const dataOf = (path: RunRow[]) => {
    const chat = path.filter((x) => x.kind === 'chat').at(-1);
    return [...new Set([path[0], ...(chat ? [chat] : [])].map(dataName))].join('; ');
  };
  const tick = (r: RunRow, label: string) => (
    <input
      type="checkbox"
      aria-label={`Select ${label}`}
      checked={checked.includes(r.id)}
      disabled={!checked.includes(r.id) && checked.length >= MAX_COMPARE}
      onChange={(e) => toggle(r.id, e.target.checked)}
    />
  );
  /** "Delete", which first asks. `key` tells the buttons of the page apart. */
  const deleteButton = (key: string, label: string, act: () => Promise<void>) =>
    confirming === key ? (
      <>
        <button className="danger" aria-label={`Delete ${label} for good`} onClick={() => void act()}>
          Delete for good
        </button>
        <button onClick={() => setConfirming(null)}>Cancel</button>
      </>
    ) : (
      <button aria-label={`Delete ${label}`} onClick={() => setConfirming(key)}>
        Delete
      </button>
    );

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
        <p className="muted">No models yet. Train one in step 4 to see it here.</p>
      ) : (
        <>
          <ProjectCards projects={groupProjects(runs)} onUpgrade={setUpgrading} />
          <h3 className="section-title">Your models</h3>
          <div className="table-wrap">
            <table className="runs-table" aria-label="Models">
              <thead>
                <tr>
                  <th scope="col">
                    <span className="visually-hidden">Select</span>
                  </th>
                  <th scope="col">Name</th>
                  <th scope="col">Steps</th>
                  <th scope="col">Model size</th>
                  <th scope="col">Data</th>
                  <th scope="col">Tokenizer</th>
                  <th scope="col">Status</th>
                  <th scope="col">Changed</th>
                  <th scope="col">
                    <span className="visually-hidden">Open</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => {
                  // A step that is training right now is what the row is about; else the step in use.
                  const r = m.runs.find((x) => x.status === 'running') ?? m.current;
                  const path = pathTo(m, r);
                  return (
                    <Fragment key={m.id}>
                      <tr>
                        <td>{tick(path[0], m.name)}</td>
                        <td className="run-name">{m.name}</td>
                        <td>
                          {pathText(path)}
                          {m.runs.length > 1 && (
                            <button
                              className="link steps-link"
                              aria-expanded={unfolded === m.id}
                              aria-label={`Steps of ${m.name}`}
                              onClick={() => setUnfolded(unfolded === m.id ? null : m.id)}
                            >
                              {unfolded === m.id ? 'Hide steps' : `Steps (${m.runs.length})`}
                            </button>
                          )}
                        </td>
                        <td>{sizeOf(r)}</td>
                        <td>{dataOf(path)}</td>
                        <td>{tokenizerOf(r)}</td>
                        <td>{STATUS[r.status] ?? r.status}</td>
                        <td className="muted">{shortDate(r.created_at)}</td>
                        <td className="run-buttons">
                          <button onClick={() => open(m, r)}>Open</button>
                          {r.has_checkpoint && r.status !== 'running' && (
                            <>
                              <button disabled={sharing} aria-label={`Export ${m.name}`} onClick={() => void exportAiw(r)}>
                                Export
                              </button>
                              <button disabled={sharing} aria-label={`Export ${m.name} for Hugging Face`} onClick={() => void exportHf(r)}>
                                Hugging Face
                              </button>
                              {r.kind !== 'open' && (
                                <button disabled={sharing} aria-label={`Export ${m.name} for LM Studio`} onClick={() => void exportGguf(r)}>
                                  LM Studio
                                </button>
                              )}
                            </>
                          )}
                          {r.status !== 'running' && deleteButton(m.id, m.name, () => remove('delete-model', r, m.runs, m.name))}
                        </td>
                      </tr>
                      {unfolded === m.id && m.runs.length > 1 && (
                        <tr className="steps-row">
                          <td />
                          <td colSpan={8}>
                            <ol className="steps" aria-label={`Steps of ${m.name}`}>
                              {m.runs.map((x) => {
                                const label = `${stepName(x)}, ${shortDate(x.created_at)}`;
                                return (
                                  <li key={x.id}>
                                    {tick(x, `${m.name}: ${label}`)}
                                    <span className="step-name">{stepName(x)}</span>
                                    <span className="muted small">{x.kind === 'practice' ? '' : dataName(x)}</span>
                                    <span className="muted small">{shortDate(x.created_at)}</span>
                                    <span className="muted small">{x === m.current ? 'In use' : (STATUS[x.status] ?? x.status)}</span>
                                    <span className="run-buttons">
                                      {x !== m.current && x.has_checkpoint && x.status !== 'running' && (
                                        <button aria-label={`Go back to ${label}`} onClick={() => void goBack(m, x)}>
                                          Go back to this
                                        </button>
                                      )}
                                      <button aria-label={`Open ${label}`} onClick={() => open(m, x)}>
                                        Open
                                      </button>
                                      {x.status !== 'running' && deleteButton(x.id, label, () => remove('delete', x, [x], `this step of ${m.name}: ${label}`))}
                                    </span>
                                  </li>
                                );
                              })}
                            </ol>
                          </td>
                        </tr>
                      )}
                    </Fragment>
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
              {checked.length >= MAX_COMPARE ? `Up to ${MAX_COMPARE} can be compared at once.` : 'Tick two or more models to compare how they trained.'}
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
            setDraft((d) => withNewModel(d, id));
            goTo('training');
          }}
        />
      )}
    </StepFrame>
  );
}
