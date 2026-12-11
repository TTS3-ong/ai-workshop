/** Types and constants shared by the main process, preload script and UI. */

export const APP_NAME = 'AI Workshop';

/** User settings, stored in <userData>/settings.json. */
export interface Settings {
  /** Where Python, the engine, datasets and models are stored (can be many GB). */
  dataDir: string;
  /** Share of GPU memory (or RAM on CPU/Apple) the app may plan to use, 10–100. */
  gpuMemoryPercent: number;
  /** CPU threads for training; null = let PyTorch decide. */
  cpuThreads: number | null;
}

export type ValidationResult = { ok: true } | { ok: false; field: keyof Settings; message: string };

/** Graphics card found before the engine is installed. */
export interface GpuInfo {
  kind: 'nvidia' | 'apple' | 'none';
  name: string | null;
  vramBytes: number | null;
  driverVersion: string | null;
}

/** Which PyTorch build to install for this machine. */
export interface TorchChoice {
  variant: 'cu130' | 'cu128' | 'cu126' | 'mps' | 'cpu';
  /** Package index to install torch from; null = the default (PyPI). */
  indexUrl: string | null;
  /** False when this machine can't run the engine at all. */
  supported: boolean;
  /** Explanation shown to the user, or null. */
  note: string | null;
}

/** The five first-run setup steps, in order. */
export type InstallStep = 'python' | 'venv' | 'torch' | 'engine' | 'verify';

/** Written to <dataDir>/engine/engine.json only after a successful setup. */
export interface EngineMarker {
  variant: string;
  torchVersion: string;
  engineVersion: string;
  cuda: boolean;
  mps: boolean;
  installedAt: string;
}

export type InstallEvent =
  | { type: 'step'; step: InstallStep; index: number; total: 5; label: string }
  | { type: 'log'; line: string }
  | { type: 'done'; marker: EngineMarker }
  | { type: 'error'; step: InstallStep; message: string; logTail: string[] };

export type EngineState =
  | { status: 'stopped' }
  | { status: 'starting' }
  | { status: 'ready'; port: number; version: string }
  | { status: 'crashed'; message: string; logTail: string[] };

export interface EngineResponse<T = unknown> {
  status: number;
  data: T;
}
