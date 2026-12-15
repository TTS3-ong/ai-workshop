import { formatParams } from '../format';
import { HardwareCard } from './HardwareCard';
import { EngineUpdate, InstallFailed, Installing, NeedsSetup, UseGpu } from './SetupPanel';
import { SizeLadder } from './SizeLadder';
import type { LauncherModel } from './useLauncher';

/** The computer, the engine and what it can train; or the install, its failure, or a stopped engine. */
export function ComputerStatus({ launcher }: { launcher: LauncherModel }) {
  const { state, install, busy, runInstall, restart, recheck } = launcher;
  let body: React.ReactNode;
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
        <button className="link" onClick={() => void recheck()}>
          Re-check hardware
        </button>
      </>
    );
  }
  return (
    <>
      {/* The venv step recreates the environment, so the CPU build can't stay installed next to the card's build. */}
      {state?.canUseGpu && install?.phase !== 'running' && <UseGpu onSwitch={() => runInstall('venv')} />}
      {body}
    </>
  );
}
