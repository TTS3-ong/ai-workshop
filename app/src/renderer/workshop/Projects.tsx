import { useEffect, useState } from 'react';
import { formatParams } from '../format';
import { canUpgrade, upgradeName, type Project, type VersionRow } from './project-list';

/** What the project cards need of a run. */
export interface ProjectRun extends VersionRow {
  size_name: string | null;
  params: number | null;
  val_loss?: number | null;
  settings: { model?: { n_layer: number; n_head: number; n_embd: number; block_size: number } };
}

interface UpgradeChoice {
  key: string;
  name: string;
  params: number;
  suggested_steps: number;
  fit: { status: 'fits' | 'tight' | 'too_big'; reason: string };
  problem: string | null;
}

const STATUS: Record<VersionRow['status'], string> = {
  created: 'Not started',
  running: 'Training',
  paused: 'Paused',
  finished: 'Finished',
  error: 'Error',
};

function sizeOf(r: ProjectRun): string {
  const params = r.params !== null ? formatParams(r.params) : null;
  if (r.size_name) return params ? `${r.size_name}, ${params}` : r.size_name;
  return params ? `Custom, ${params}` : 'Custom';
}

/** One card per project: its versions in order, and Upgrade on the newest one. */
export function ProjectCards({ projects, onUpgrade }: { projects: Project<ProjectRun>[]; onUpgrade: (p: Project<ProjectRun>) => void }) {
  return (
    <section className="projects" aria-label="Projects">
      {projects.map((p) => {
        const newest = p.versions[p.versions.length - 1];
        return (
          <article key={p.id} className="card project" aria-label={p.name}>
            <div className="project-head">
              <h3>{p.name}</h3>
              <button aria-label={`Upgrade ${p.name}`} disabled={!canUpgrade(newest)} onClick={() => onUpgrade(p)}>
                Upgrade
              </button>
            </div>
            <ol className="versions" aria-label={`Versions of ${p.name}`}>
              {p.versions.map((v) => (
                <li key={v.id}>
                  <span className="num">v{v.version}</span>
                  <span className="version-name">{v.name}</span>
                  <span className="muted small">{sizeOf(v)}</span>
                  <span className="muted small">{typeof v.val_loss === 'number' ? `loss ${v.val_loss.toFixed(3)}` : 'no loss yet'}</span>
                  <span className="muted small">{STATUS[v.status] ?? v.status}</span>
                </li>
              ))}
            </ol>
            {!canUpgrade(newest) && (
              <p className="muted small">
                {newest.status === 'running' ? 'It can be upgraded once training is paused or finished.' : 'Train the newest version first, then upgrade it.'}
              </p>
            )}
          </article>
        );
      })}
    </section>
  );
}

const SHAPE_FIELDS = [
  ['n_layer', 'Layers'],
  ['n_head', 'Heads'],
  ['n_embd', 'Embedding size'],
  ['block_size', 'Context'],
] as const;

/** Grow the newest version of a project into a bigger model, then train it. */
export function UpgradeDialog({
  project,
  onClose,
  onStarted,
}: {
  project: Project<ProjectRun>;
  onClose: () => void;
  onStarted: (runId: string) => void;
}) {
  const newest = project.versions[project.versions.length - 1];
  const shape = newest.settings.model ?? { n_layer: 1, n_head: 1, n_embd: 8, block_size: 8 };
  const [choices, setChoices] = useState<UpgradeChoice[] | null>(null);
  const [choice, setChoice] = useState<string | null>(null); // a preset key, or 'custom'
  const [custom, setCustom] = useState<Record<string, string>>(
    Object.fromEntries(SHAPE_FIELDS.map(([k]) => [k, String(shape[k])])),
  );
  const [name, setName] = useState(upgradeName(project));
  const [steps, setSteps] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    void window.aiw.engineRequest<UpgradeChoice[] & { error?: string }>('GET', `/runs/${newest.id}/upgrades`).then((r) => {
      if (r.status === 200 && Array.isArray(r.data)) setChoices(r.data);
      else setError((r.data as { error?: string } | null)?.error ?? 'The sizes could not be loaded.');
    });
  }, [newest.id]);

  const usable = (c: UpgradeChoice) => !c.problem && c.fit.status !== 'too_big';
  const pick = (c: UpgradeChoice | 'custom') => {
    setError(null);
    if (c === 'custom') {
      setChoice('custom');
      setSteps('');
    } else {
      setChoice(c.key);
      setSteps(String(c.suggested_steps));
    }
  };

  async function upgrade() {
    if (!choice) return;
    setBusy(true);
    setError(null);
    const stepsNum = Number(steps);
    const train = steps.trim() && Number.isInteger(stepsNum) && stepsNum > 0 ? { max_steps: stepsNum } : {};
    const size =
      choice === 'custom'
        ? { model: Object.fromEntries(SHAPE_FIELDS.map(([k]) => [k, Number(custom[k])])) }
        : { preset: choice };
    const r = await window.aiw.engineRequest<{ id: string; error?: string }>('POST', `/runs/${newest.id}/upgrade`, {
      name: name.trim(),
      train,
      ...size,
    });
    if (r.status !== 200) {
      setBusy(false);
      setError(r.data?.error ?? 'The upgrade did not work. Try again.');
      return;
    }
    // Training shows the new version either way; if it could not start, its Start button is there.
    await window.aiw.engineRequest('POST', `/runs/${r.data.id}/start`);
    onStarted(r.data.id);
  }

  return (
    <div className="overlay" role="dialog" aria-modal="true" aria-label={`Upgrade ${project.name}`}>
      <div className="sheet upgrade-sheet">
        <h2>Upgrade {project.name}</h2>
        <p className="muted">
          {newest.name} grows into a bigger model. It keeps what it has learned, gets more layers and wider vectors, and then trains on the
          same text with the same tokenizer.
        </p>
        <div className="field">
          <span className="label">New size</span>
          {choices === null && !error && <p className="muted small">Loading the sizes…</p>}
          <div className="upgrade-choices" role="radiogroup" aria-label="New size">
            {(choices ?? []).map((c) => (
              <button
                key={c.key}
                role="radio"
                className="choice"
                aria-checked={choice === c.key}
                disabled={!usable(c)}
                onClick={() => pick(c)}
              >
                <span className="choice-name">{c.name}</span> <span className="muted small">{formatParams(c.params)}</span>
                {!usable(c) && <span className="muted small reason">{c.problem ?? c.fit.reason}</span>}
              </button>
            ))}
            {choices && (
              <button role="radio" className="choice" aria-checked={choice === 'custom'} onClick={() => pick('custom')}>
                <span className="choice-name">Custom size</span>
              </button>
            )}
          </div>
        </div>
        {choice === 'custom' && (
          <div className="custom-shape">
            {SHAPE_FIELDS.map(([k, label]) => (
              <label key={k} className="field">
                <span>{label}</span>
                <input type="number" min={1} value={custom[k]} onChange={(e) => setCustom({ ...custom, [k]: e.target.value })} />
              </label>
            ))}
            <p className="hint">
              None of these can be smaller than in {newest.name} ({shape.n_layer} layers, {shape.n_head} heads, embedding size {shape.n_embd},
              context {shape.block_size}).
            </p>
          </div>
        )}
        <label className="field">
          <span className="label">Name</span>
          <input type="text" value={name} maxLength={200} onChange={(e) => setName(e.target.value)} />
        </label>
        <label className="field">
          <span className="label">Training steps</span>
          <input
            type="number"
            min={1}
            value={steps}
            placeholder={choice === 'custom' ? 'Suggested' : undefined}
            onChange={(e) => setSteps(e.target.value)}
          />
        </label>
        {error && (
          <p className="field-error" role="alert">
            {error}
          </p>
        )}
        <div className="actions">
          <button onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button className="primary" disabled={!choice || !name.trim() || busy} onClick={() => void upgrade()}>
            {busy ? 'Upgrading…' : 'Upgrade and train'}
          </button>
        </div>
      </div>
    </div>
  );
}
