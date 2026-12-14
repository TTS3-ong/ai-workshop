import type { LauncherState } from '../../shared/types';
import type { InstallProgress } from './SetupPanel';

/** Whether the Workshop can be shown: the engine runs and nothing is being installed. */
export function engineReady(m: { state: LauncherState | null; install: InstallProgress | null }): boolean {
  return !!m.state && !m.state.needsInstall && m.state.engine.status === 'ready' && m.install?.phase !== 'running';
}
