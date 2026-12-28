import type { LauncherModel } from '../launcher/useLauncher';

/** Shown while the engine is not running (crashed, stopped, being installed). A start shows in the sidebar. */
export function EngineBanner({ launcher }: { launcher: LauncherModel }) {
  const { state, install, busy, restart } = launcher;
  if (!state) return null;
  if (install?.phase === 'running') {
    return (
      <div className="engine-banner installing" role="status">
        <span>Installing the engine: {install.label}…</span>
      </div>
    );
  }
  const status = state.engine.status;
  if (status === 'ready' || status === 'starting') return null;
  return (
    <div className="engine-banner" role="alert">
      <span>{status === 'crashed' ? 'The engine stopped unexpectedly.' : 'The engine is not running.'}</span>
      <button onClick={() => void restart()} disabled={busy}>
        Restart engine
      </button>
    </div>
  );
}
