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
  /** NVIDIA compute capability, e.g. 8.6; null when the driver can't tell. */
  computeCapability?: number | null;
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

/** One item of the engine's GET /presets. */
export interface PresetSummary {
  key: string;
  name: string;
  params: number;
  blurb: string;
  batch_size: number;
  block_size: number;
  fit: { status: 'fits' | 'tight' | 'too_big'; needed_bytes: number; available_bytes: number; reason: string };
}

/** Everything the launcher window shows. */
export interface LauncherState {
  gpu: GpuInfo;
  torch: TorchChoice;
  marker: EngineMarker | null;
  system: { ramBytes: number; cpuCores: number; diskFreeBytes: number };
  needsInstall: boolean;
  engine: EngineState;
  /** Engine GET /hardware, when the engine is ready. */
  hardware: Record<string, unknown> | null;
  /** Engine GET /presets, when the engine is ready. */
  presets: PresetSummary[] | null;
  /** Largest model size that fits on this machine. */
  canTrainUpTo: { name: string; params: number } | null;
}

/** The API the UI gets as window.aiw (from the preload script). */
export interface AiwApi {
  version: string;
  getLauncherState(): Promise<LauncherState>;
  recheckHardware(): Promise<LauncherState>;
  installEngine(fromStep?: InstallStep): Promise<boolean>;
  restartEngine(): Promise<LauncherState>;
  getSettings(): Promise<Settings>;
  saveSettings(s: Settings): Promise<ValidationResult>;
  chooseDataDir(): Promise<string | null>;
  engineRequest<T = unknown>(method: 'GET' | 'POST', path: string, body?: unknown): Promise<EngineResponse<T>>;
  subscribeRun(runId: string, onEvent: (e: unknown) => void): () => void;
  openWorkshop(): Promise<void>;
  onLauncherState(cb: (s: LauncherState) => void): () => void;
  onInstallEvent(cb: (e: InstallEvent) => void): () => void;
  /** The app is quitting and saving training progress. */
  onQuitting(cb: () => void): () => void;
}
