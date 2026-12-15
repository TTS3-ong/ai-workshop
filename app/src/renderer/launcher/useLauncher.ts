import { useEffect, useState } from 'react';
import type { LauncherState } from '../../shared/types';
import { reduceInstall, type InstallProgress } from './SetupPanel';

/** The engine, the hardware and the install, kept in step with the main process. */
export function useLauncher() {
  const [state, setState] = useState<LauncherState | null>(null);
  const [install, setInstall] = useState<InstallProgress | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const offState = window.aiw.onLauncherState(setState);
    const offInstall = window.aiw.onInstallEvent((e) => setInstall((p) => reduceInstall(p, e)));
    void window.aiw.getLauncherState().then((s) => setState((cur) => cur ?? s));
    return () => {
      offState();
      offInstall();
    };
  }, []);

  const runInstall = async (fromStep?: Parameters<typeof window.aiw.installEngine>[0], useCpu?: boolean) => {
    setInstall({ phase: 'running', index: 1, label: 'Preparing', log: [] });
    const ok = await window.aiw.installEngine(fromStep, useCpu);
    // Refused (another install is running): no events came, so drop the placeholder view.
    if (!ok) setInstall((p) => (p?.phase === 'running' && p.label === 'Preparing' ? null : p));
  };
  const restart = async () => {
    setBusy(true);
    setState(await window.aiw.restartEngine());
    setBusy(false);
  };
  const recheck = async () => setState(await window.aiw.recheckHardware());

  return { state, install, busy, runInstall, restart, recheck };
}

export type LauncherModel = ReturnType<typeof useLauncher>;
