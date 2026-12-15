import type { LauncherModel } from '../launcher/useLauncher';

/** Shown while the engine is not running (crashed, restarting, stopped, being installed). */
export function EngineBanner({ launcher }: { launcher: LauncherModel }) {
  const { state, install, busy, restart } = launcher;
  if (!state) return null;
  if (install?.phase === 'running') {
    return (
      <div className="engine-banner starting" role="status">
        <span>Installing the engine: {install.label}…</span>
      </div>
    );
  }
  const status = state.engine.status;
  if (status === 'ready') return null;
  if (status === 'starting') {
    return (
      <div className="engine-banner starting" role="status">
        <span>Starting the engine…</span>
      </div>
    );
  }
  return (
    <div className="engine-banner" role="alert">
      <span>{status === 'crashed' ? 'The engine stopped unexpectedly.' : 'The engine is not running.'}</span>
      <button onClick={() => void restart()} disabled={busy}>
        Restart engine
      </button>
    </div>
  );
}
