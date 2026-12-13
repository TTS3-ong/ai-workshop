import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { REQUIRED_ENGINE_VERSION, type EngineMarker, type InstallEvent, type InstallStep, type TorchChoice } from '../shared/types';
import type { AppPaths } from './paths';
import type { CommandRunner } from './runner';

export type { EngineMarker, InstallEvent, InstallStep };

export const STEPS: InstallStep[] = ['python', 'venv', 'torch', 'engine', 'verify'];
const PYTHON_VERSION = '3.12';
const LOG_TAIL = 40;

/** Runs a real CUDA operation: is_available() is also true for cards this build has no kernels for. */
export const VERIFY_SCRIPT = [
  'import json, torch, aiw_engine',
  'def cuda_works():',
  '    try:',
  '        return torch.cuda.is_available() and (torch.ones(1, device="cuda") + 1).item() == 2',
  '    except Exception:',
  '        return False',
  'print(json.dumps({"torch": torch.__version__, "engine": aiw_engine.__version__,',
  '                  "cuda": cuda_works(), "mps": torch.backends.mps.is_available()}))',
].join('\n');

export function readMarker(markerFile: string): EngineMarker | null {
  try {
    const m = JSON.parse(readFileSync(markerFile, 'utf8'));
    const ok =
      typeof m?.variant === 'string' &&
      typeof m.torchVersion === 'string' &&
      typeof m.engineVersion === 'string' &&
      typeof m.cuda === 'boolean' &&
      typeof m.mps === 'boolean' &&
      typeof m.installedAt === 'string';
    return ok ? (m as EngineMarker) : null;
  } catch {
    return null;
  }
}

/**
 * Setup is needed when there is no working installation, or when the installed
 * engine is another version than this app needs (a new engine can bring new
 * libraries). A different PyTorch build than today's choice is not a reason:
 * GPU detection can fail for a while (e.g. after a driver update), and a
 * reinstall deletes a working setup.
 */
export function needsInstall(marker: EngineMarker | null): boolean {
  return marker === null || marker.engineVersion !== REQUIRED_ENGINE_VERSION;
}

class StepFailed extends Error {}

export interface InstallerDeps {
  run: CommandRunner;
  uv: string;
  paths: AppPaths;
  choice: TorchChoice;
}

/** First-run setup: Python, a private venv, the matching PyTorch build, the engine, and a check. */
export class Installer {
  constructor(private deps: InstallerDeps) {}

  private label(step: InstallStep): string {
    switch (step) {
      case 'python':
        return 'Downloading Python';
      case 'venv':
        return "Creating the engine's private folder";
      case 'torch':
        return `Downloading PyTorch (${this.deps.choice.variant}), the AI library — this is the big one`;
      case 'engine':
        return 'Installing the AI Workshop engine';
      case 'verify':
        return 'Checking that everything works';
    }
  }

  /** Runs the steps from `fromStep` on. Returns true when the engine is ready to use. */
  async install(onEvent: (e: InstallEvent) => void, fromStep: InstallStep = 'python'): Promise<boolean> {
    const { paths } = this.deps;
    const log: string[] = [];
    const onLine = (line: string) => {
      log.push(line);
      if (log.length > 1000) log.splice(0, log.length - 1000);
      onEvent({ type: 'log', line });
    };
    const start = STEPS.indexOf(fromStep);
    let current: InstallStep = fromStep;
    try {
      // From now on the old installation (if any) no longer counts as installed.
      rmSync(paths.markerFile, { force: true });
      mkdirSync(paths.engineDir, { recursive: true });
      let marker: EngineMarker | null = null;
      for (let i = start; i < STEPS.length; i++) {
        current = STEPS[i];
        onEvent({ type: 'step', step: current, index: i + 1, total: 5, label: this.label(current) });
        marker = await this.runStep(current, onLine);
      }
      if (!marker) throw new StepFailed('The final check did not run.');
      writeMarker(paths.markerFile, marker);
      onEvent({ type: 'done', marker });
      return true;
    } catch (err) {
      const message =
        err instanceof StepFailed ? err.message : `Something went wrong: ${err instanceof Error ? err.message : String(err)}`;
      onEvent({ type: 'error', step: current, message, logTail: log.slice(-LOG_TAIL) });
      return false;
    }
  }

  private async runStep(step: InstallStep, onLine: (l: string) => void): Promise<EngineMarker | null> {
    const { run, uv, paths, choice } = this.deps;
    const env = { UV_PYTHON_INSTALL_DIR: paths.pythonDir, UV_CACHE_DIR: paths.cacheDir, UV_NO_CONFIG: '1', UV_NO_PROGRESS: '1' };
    const exec = async (cmd: string, args: string[]) => {
      const r = await run(cmd, args, { env, onLine });
      if (r.code !== 0) {
        throw new StepFailed(
          r.code === -1 && cmd === uv
            ? "The setup tool (uv) could not be started. Reinstalling the app usually fixes this."
            : `This step did not finish (exit code ${r.code}). The details below show why.`,
        );
      }
      return r.output;
    };

    switch (step) {
      case 'python':
        await exec(uv, ['python', 'install', PYTHON_VERSION]);
        return null;
      case 'venv':
        await exec(uv, ['venv', paths.venvDir, '--python', PYTHON_VERSION, '--python-preference', 'only-managed', '--clear']);
        return null;
      case 'torch':
        await exec(uv, ['pip', 'install', '--python', paths.venvPython, ...torchInstallArgs(choice)]);
        return null;
      case 'engine':
        await exec(uv, ['pip', 'install', '--python', paths.venvPython, paths.engineSource]);
        return null;
      case 'verify': {
        const out = await exec(paths.venvPython, ['-c', VERIFY_SCRIPT]);
        const line = out.split('\n').reverse().find((l) => l.trim().startsWith('{'));
        let info: { torch?: unknown; engine?: unknown; cuda?: unknown; mps?: unknown };
        try {
          info = JSON.parse(line ?? '');
        } catch {
          throw new StepFailed('The engine was installed but did not report back. The details below show why.');
        }
        if (choice.variant.startsWith('cu') && info.cuda !== true) {
          throw new StepFailed(
            "PyTorch was installed but can't use your NVIDIA GPU. Updating the NVIDIA driver usually fixes this.",
          );
        }
        if (choice.variant.startsWith('rocm-') && info.cuda !== true) {
          throw new StepFailed(
            "PyTorch was installed but can't use your AMD GPU. Updating the AMD graphics driver usually fixes this. " +
              'On Linux, your user also needs to be in the render and video groups.',
          );
        }
        if (choice.variant === 'mps' && info.mps !== true) {
          throw new StepFailed("PyTorch was installed but can't use the Apple Silicon GPU. Updating macOS usually fixes this.");
        }
        return {
          variant: choice.variant,
          torchVersion: String(info.torch),
          engineVersion: String(info.engine),
          cuda: info.cuda === true,
          mps: info.mps === true,
          installedAt: new Date().toISOString(),
        };
      }
    }
  }
}

/**
 * What `uv pip install` gets for PyTorch. AMD's build is torch[device-<gfx>] from AMD's index; uv
 * prefers --extra-index-url over --index-url, so torch and ROCm come from AMD and the rest from PyPI.
 */
function torchInstallArgs(choice: TorchChoice): string[] {
  if (choice.variant.startsWith('rocm-') && choice.indexUrl) {
    const gfx = choice.variant.slice('rocm-'.length);
    return [`torch[device-${gfx}]`, '--index-url', 'https://pypi.org/simple', '--extra-index-url', choice.indexUrl];
  }
  return ['torch', ...(choice.indexUrl ? ['--index-url', choice.indexUrl] : [])];
}

function writeMarker(file: string, marker: EngineMarker): void {
  const tmp = `${file}.tmp`;
  writeFileSync(tmp, JSON.stringify(marker, null, 2), 'utf8');
  renameSync(tmp, file);
}
