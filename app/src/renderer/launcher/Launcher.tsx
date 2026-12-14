import { useEffect, useState } from 'react';
import type { LauncherState } from '../../shared/types';
import { formatParams } from '../format';
import { HardwareCard } from './HardwareCard';
import { SettingsPanel } from './SettingsPanel';
import { EngineUpdate, InstallFailed, Installing, NeedsSetup, reduceInstall, UseGpu, type InstallProgress } from './SetupPanel';
import { SizeLadder } from './SizeLadder';
import { UpdateBanner, UpdateCheck, UpdateNotes, useUpdates } from './UpdatePanel';
import { Logo } from '../Logo';
import { TypedName } from './TypedName';

export function Launcher() {
  const [state, setState] = useState<LauncherState | null>(null);
  const [install, setInstall] = useState<InstallProgress | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const updates = useUpdates();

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

  let body: React.ReactNode;
  let ready = false;
  if (!state) {
    body = <p className="status">Checking your computer…</p>;
  } else if (install?.phase === 'running') {
    body = <Installing progress={install} />;
  } else if (install?.phase === 'failed') {
    body = (
      <InstallFailed
        progress={install}
        onRetry={() => runInstall(install.step)}
        onUseCpu={
          state.torch.variant.startsWith('rocm-')
            ? () => runInstall(install.step === 'python' ? 'python' : 'venv', true)
            : undefined
        }
      />
    );
  } else if (state.needsInstall && state.engineUpdate) {
    const { fromStep } = state.engineUpdate;
    body = (
      <>
        <HardwareCard state={state} />
        <EngineUpdate fromStep={fromStep} onUpdate={() => runInstall(fromStep)} />
      </>
    );
  } else if (state.needsInstall) {
    body = (
      <>
        <HardwareCard state={state} />
        <NeedsSetup state={state} onInstall={() => runInstall()} />
      </>
    );
  } else if (state.engine.status === 'crashed') {
    body = (
      <section className="setup failed" aria-label="Engine stopped">
        <h2>The engine stopped unexpectedly.</h2>
        <p className="muted">{state.engine.message}</p>
        <details>
          <summary>Show details</summary>
          <pre className="log">{state.engine.logTail.join('\n')}</pre>
        </details>
        <button className="primary" onClick={restart} disabled={busy}>
          Restart engine
        </button>
      </section>
    );
  } else if (state.engine.status !== 'ready') {
    body = <p className="status">Starting the engine…</p>;
  } else {
    ready = true;
    const hw = state.hardware as { device?: string } | null;
    const fitting = (state.presets ?? []).filter((p) => p.fit.status !== 'too_big');
    body = (
      <>
        <HardwareCard state={state} />
        <section className="capability" aria-label="What it can train">
          <h2>What it can train</h2>
          {state.presets && <SizeLadder presets={state.presets} />}
          {fitting.length === 1 && fitting[0].key === 'tiny' ? (
            <p className="headline">Your computer can train the Tiny model</p>
          ) : state.canTrainUpTo ? (
            <p className="headline">
              <span>You can train up to:</span>{' '}
              <strong>
                ~{formatParams(state.canTrainUpTo.params)} parameters ({state.canTrainUpTo.name})
              </strong>
            </p>
          ) : (
            <p className="headline">This computer doesn't have enough free memory for the smallest model.</p>
          )}
        </section>
        <p className="engine-line">
          Engine: ready (PyTorch {state.marker?.torchVersion ?? '?'}, {hw?.device ?? '?'})
        </p>
        <button className="primary big" onClick={() => window.aiw.openWorkshop()} disabled={!state.canTrainUpTo}>
          ▶ Start Workshop
        </button>
      </>
    );
  }

  return (
    <main className="launcher">
      <header>
        <div>
          <h1>
            <Logo size={28} /> <TypedName text="AI Workshop" />
          </h1>
          <p className="tagline">Learn how language models are made by building your own.</p>
        </div>
        <div className="header-buttons">
          {state && !state.needsInstall && (
            <button className="link" onClick={() => setSettingsOpen(true)}>
              Settings
            </button>
          )}
          <button className="link" onClick={() => void window.aiw.quitApp()}>
            Quit AI Workshop
          </button>
        </div>
      </header>
      <UpdateBanner updates={updates} />
      {/* The venv step recreates the environment, so the CPU build can't stay installed next to the card's build. */}
      {state?.canUseGpu && install?.phase !== 'running' && <UseGpu onSwitch={() => runInstall('venv')} />}
      {body}
      <div className="links">
        {ready && (
          <button className="link" onClick={async () => setState(await window.aiw.recheckHardware())}>
            Re-check hardware
          </button>
        )}
        <UpdateCheck updates={updates} />
      </div>
      <UpdateNotes updates={updates} />
      {settingsOpen && state && (
        <SettingsPanel cpuCores={state.system.cpuCores} onClose={() => setSettingsOpen(false)} />
      )}
    </main>
  );
}
