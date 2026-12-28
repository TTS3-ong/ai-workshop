import type { LauncherState } from '../../shared/types';
import type { InstallProgress } from './SetupPanel';

type Model = { state: LauncherState | null; install: InstallProgress | null };

function engineStatus(m: Model) {
  return m.state && !m.state.needsInstall && m.install?.phase !== 'running' ? m.state.engine.status : null;
}

/** The engine runs and nothing is being installed. */
export function engineReady(m: Model): boolean {
  return engineStatus(m) === 'ready';
}

/** Whether the Workshop can be shown: also while the engine still starts, as its requests wait for it. */
export function workshopOpens(m: Model): boolean {
  return engineReady(m) || engineStatus(m) === 'starting';
}
