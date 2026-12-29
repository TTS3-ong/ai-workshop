import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { look, reload, useEngine } from '../renderer/engine-cache';
import { formatParams } from '../renderer/format';
import { Logo } from '../renderer/Logo';
import { RunsChangedContext } from '../renderer/workshop/context';
import { LiveRun } from '../renderer/workshop/LiveRun';
import { groupProjects, type VersionRow } from '../renderer/workshop/project-list';
import { getConnection, onConnection, runEnded, scan, sleep, type Connection } from './native';

interface RunRow extends VersionRow {
  size_name: string | null;
  params: number | null;
}

const STATUS: Record<RunRow['status'], string> = {
  created: 'Not started',
  running: 'Training',
  paused: 'Paused',
  finished: 'Finished',
  error: 'Error',
};

/** How often the list is looked at while the computer answers, and while it doesn't. */
const LOOK_EVERY_MS = 5000;
const RETRY_EVERY_MS = 2000;

const runInAddress = () => /^#run\/(.+)$/.exec(window.location.hash)?.[1] ?? null;

/** The open run is part of the address, so the phone's back button returns to the list. */
function useOpenRun(): string | null {
  return useSyncExternalStore((cb) => {
    window.addEventListener('hashchange', cb);
    return () => window.removeEventListener('hashchange', cb);
  }, runInAddress);
}

function Pair({ connection }: { connection: Connection }) {
  return (
    <main className="pair">
      <Logo size={72} />
      <h1>Watch your training from your phone</h1>
      <ol>
        <li>Open AI Workshop on your computer.</li>
        <li>
          Choose <strong>Menu</strong>, then <strong>Settings</strong>, and switch on <strong>Phone access</strong>.
        </li>
        <li>Scan the code it shows. Both need to be in the same Wi-Fi.</li>
      </ol>
      {connection.pairError && (
        <p className="error-text" role="alert">
          {connection.pairError}
        </p>
      )}
      <button className="primary" disabled={connection.pairing} onClick={scan}>
        {connection.pairing ? 'Connecting…' : 'Scan the code'}
      </button>
    </main>
  );
}

function ConnectionNotice({ connection }: { connection: Connection }) {
  const { link, computer, pairError } = connection;
  if (pairError) {
    return (
      <p className="notice error-text" role="alert">
        {pairError}
      </p>
    );
  }
  if (link === 'unreachable') {
    return (
      <div className="notice" role="alert">
        <p>
          Can't reach {computer}. Check that it is on, that AI Workshop is running there, and that both are in the same Wi-Fi.
        </p>
      </div>
    );
  }
  if (link === 'engine-down') {
    return (
      <p className="notice" role="status">
        The engine on {computer} is not running at the moment. This page continues as soon as it is.
      </p>
    );
  }
  return null;
}

function RunButton({ run }: { run: RunRow }) {
  const params = run.params !== null ? formatParams(run.params) : null;
  const size = [run.size_name ?? 'Custom', params].filter(Boolean).join(', ');
  return (
    <li>
      <button className="run-row" onClick={() => (window.location.hash = `run/${run.id}`)}>
        <span className="run-row-name">{run.name}</span>
        <span className={`run-status ${run.status}`}>{STATUS[run.status] ?? run.status}</span>
        <span className="muted small">{size}</span>
      </button>
    </li>
  );
}

function Runs({ runs, error, connection }: { runs: RunRow[] | null; error: string | null; connection: Connection }) {
  const projects = groupProjects(runs ?? []);
  const others = (runs ?? []).filter((r) => !projects.some((p) => p.versions.includes(r)));
  return (
    <main>
      <header className="phone-head">
        <h1>
          <Logo size={30} /> ai workshop
        </h1>
      </header>
      <ConnectionNotice connection={connection} />
      {runs === null && error === null && <p className="muted">Loading the runs…</p>}
      {runs === null && error !== null && connection.link === 'ok' && <p className="error-text">{error}</p>}
      {runs?.length === 0 && <p className="muted">No runs yet. Train a model on your computer to see it here.</p>}
      {projects.map((p) => (
        <section key={p.id} className="run-group" aria-label={p.name}>
          <h2>{p.name}</h2>
          <ul>
            {[...p.versions].reverse().map((r) => (
              <RunButton key={r.id} run={r} />
            ))}
          </ul>
        </section>
      ))}
      {others.length > 0 && (
        <section className="run-group" aria-label="Fine-tuning and practice">
          <h2>Fine-tuning and practice</h2>
          <ul>
            {others.map((r) => (
              <RunButton key={r.id} run={r} />
            ))}
          </ul>
        </section>
      )}
      <footer>
        <span className="muted small">Paired with {connection.computer}</span>
        <button className="link small" disabled={connection.pairing} onClick={scan}>
          Pair with another computer
        </button>
      </footer>
    </main>
  );
}

function DeleteRun({ run }: { run: RunRow }) {
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function remove() {
    setBusy(true);
    setError(null);
    const r = await window.aiw.engineRequest<{ error?: string }>('POST', `/runs/${run.id}/delete`);
    setBusy(false);
    setAsking(false);
    if (r.status !== 200) setError(r.data?.error ?? 'The run could not be deleted. Try again.');
    else await reload('/runs'); // the run is gone from the list: this screen closes
  }

  return (
    <section className="delete-run">
      {error && (
        <p className="error-text" role="alert">
          {error}
        </p>
      )}
      {asking ? (
        <>
          <p>Delete {run.name} from your computer, with its model, curves and samples?</p>
          <div className="actions">
            <button className="danger" disabled={busy} onClick={() => void remove()}>
              {busy ? 'Deleting…' : 'Delete for good'}
            </button>
            <button disabled={busy} onClick={() => setAsking(false)}>
              Cancel
            </button>
          </div>
        </>
      ) : (
        <button onClick={() => setAsking(true)}>Delete run</button>
      )}
    </section>
  );
}

function RunScreen({ id, run, connection }: { id: string; run: RunRow | undefined; connection: Connection }) {
  return (
    <main>
      <header className="phone-head">
        <button onClick={() => window.history.back()}>All runs</button>
      </header>
      <ConnectionNotice connection={connection} />
      <LiveRun key={id} runId={id} onNewRun={null} />
      {run && run.status !== 'running' && connection.link === 'ok' && <DeleteRun run={run} />}
    </main>
  );
}

export function App() {
  const connection = useSyncExternalStore(onConnection, getConnection);
  const paired = connection.computer !== null;
  return paired ? <Paired key={connection.computer} connection={connection} /> : <Pair connection={connection} />;
}

function Paired({ connection }: { connection: Connection }) {
  const open = useOpenRun();
  const { data: runs, error } = useEngine<RunRow[]>('/runs', 'The runs could not be loaded.');
  const runsChanged = useCallback(() => void reload('/runs'), []);

  const up = connection.link === 'ok';
  useEffect(() => {
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') look('/runs');
    }, up ? LOOK_EVERY_MS : RETRY_EVERY_MS);
    return () => window.clearInterval(timer);
  }, [up]);

  useEffect(() => {
    const onChange = () => (document.visibilityState === 'visible' ? look('/runs') : sleep());
    document.addEventListener('visibilitychange', onChange);
    return () => document.removeEventListener('visibilitychange', onChange);
  }, []);

  // A run ended on the computer while it was not training sends no event.
  const before = useRef<RunRow[]>([]);
  useEffect(() => {
    if (!runs) return;
    for (const r of runs) {
      const was = before.current.find((b) => b.id === r.id)?.status;
      if (r.status === 'finished' && (was === 'paused' || was === 'error')) runEnded(r.id);
    }
    before.current = runs;
  }, [runs]);

  // The open run was deleted, here or on the computer.
  const gone = open !== null && runs !== null && !runs.some((r) => r.id === open);
  useEffect(() => {
    if (gone) window.history.back(); // an open run was always opened from the list
  }, [gone]);

  return (
    <RunsChangedContext.Provider value={runsChanged}>
      {open !== null && !gone ? (
        <RunScreen id={open} run={runs?.find((r) => r.id === open)} connection={connection} />
      ) : (
        <Runs runs={runs} error={error} connection={connection} />
      )}
    </RunsChangedContext.Provider>
  );
}
