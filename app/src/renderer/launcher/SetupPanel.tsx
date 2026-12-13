import type { InstallEvent, InstallStep, LauncherState } from '../../shared/types';

export type InstallProgress =
  | { phase: 'running'; index: number; label: string; log: string[] }
  | { phase: 'failed'; step: InstallStep; label: string; message: string; logTail: string[] };

export function NeedsSetup({ state, onInstall }: { state: LauncherState; onInstall: () => void }) {
  const v = state.torch.variant;
  const gpuWord =
    v === 'mps' ? 'your Apple Silicon GPU'
    : v.startsWith('cu') ? 'your NVIDIA GPU'
    : v.startsWith('rocm-') ? 'your AMD GPU'
    : 'your processor (CPU)';
  return (
    <section className="setup" aria-label="First-time setup">
      <h2>First-time setup</h2>
      {state.torch.note && <p className="notice">{state.torch.note}</p>}
      {state.torch.supported && (
        <>
          <ul className="what">
            <li>Python, the programming language the engine is written in.</li>
            <li>PyTorch, the library that does the maths of training, in the version built for {gpuWord}.</li>
            <li>The AI Workshop engine, which trains and runs your models.</li>
          </ul>
          <p className="muted">This downloads a few gigabytes once. Everything stays on this computer.</p>
          <button className="primary" onClick={onInstall}>
            Install engine
          </button>
        </>
      )}
    </section>
  );
}

/** The engine was set up for the CPU and a supported AMD card is found: switch PyTorch to the card's build. */
export function UseGpu({ onSwitch }: { onSwitch: () => void }) {
  return (
    <section className="setup notice" aria-label="Use your GPU">
      <p>Your AMD card can be used for training.</p>
      <p className="muted">PyTorch is downloaded again in the version for your card. Python, your models and runs are kept.</p>
      <button className="primary" onClick={onSwitch}>
        Use my GPU
      </button>
    </section>
  );
}

/** An engine of another version is installed: update it, keeping Python and PyTorch when they are there. */
export function EngineUpdate({ fromStep, onUpdate }: { fromStep: 'engine' | 'python'; onUpdate: () => void }) {
  return (
    <section className="setup" aria-label="Engine update">
      <h2>The engine needs an update</h2>
      <p>
        {fromStep === 'engine'
          ? 'This version of AI Workshop comes with a new engine. Python and PyTorch are kept, so this takes a minute or two. Your models and runs are not touched.'
          : "This version of AI Workshop comes with a new engine. Parts of the engine's folder are missing, so Python and PyTorch are downloaded again (a few gigabytes). Your models and runs are not touched."}
      </p>
      <button className="primary" onClick={onUpdate}>
        Update engine
      </button>
    </section>
  );
}

export function Installing({ progress }: { progress: Extract<InstallProgress, { phase: 'running' }> }) {
  return (
    <section className="setup" aria-label="Installing">
      <p className="step-line">
        Step {progress.index} of 5: {progress.label}
        <span className="busy" aria-hidden="true"></span>
      </p>
      <progress max={5} value={progress.index - 0.5} aria-label="Setup progress" />
      <details>
        <summary>Show details</summary>
        <pre className="log">{progress.log.slice(-200).join('\n')}</pre>
      </details>
    </section>
  );
}

export function InstallFailed({
  progress,
  onRetry,
  onUseCpu,
}: {
  progress: Extract<InstallProgress, { phase: 'failed' }>;
  onRetry: () => void;
  /** Offered when the failed setup was for an AMD GPU. */
  onUseCpu?: () => void;
}) {
  return (
    <section className="setup failed" aria-label="Setup failed">
      <h2>Setup failed at: {progress.label}</h2>
      <p>{progress.message}</p>
      <details>
        <summary>Show details</summary>
        <pre className="log">{progress.logTail.join('\n')}</pre>
      </details>
      <button className="primary" onClick={onRetry}>
        Retry
      </button>
      {onUseCpu && <button onClick={onUseCpu}>Use the processor (CPU) instead</button>}
    </section>
  );
}

/** Fold one installer event into the progress shown on screen. */
export function reduceInstall(prev: InstallProgress | null, e: InstallEvent): InstallProgress | null {
  switch (e.type) {
    case 'step':
      return { phase: 'running', index: e.index, label: e.label, log: prev?.phase === 'running' ? prev.log : [] };
    case 'log':
      return prev?.phase === 'running' ? { ...prev, log: [...prev.log.slice(-999), e.line] } : prev;
    case 'error':
      return {
        phase: 'failed',
        step: e.step,
        label: prev?.phase === 'running' ? prev.label : e.step,
        message: e.message,
        logTail: e.logTail,
      };
    case 'done':
      return null;
  }
}
