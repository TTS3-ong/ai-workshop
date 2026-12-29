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
  /** The beginner tutorial has been shown once, so it doesn't open by itself again. */
  tutorialSeen: boolean;
}

export type ValidationResult = { ok: true } | { ok: false; field: keyof Settings; message: string };

/** Graphics card found before the engine is installed. */
export interface GpuInfo {
  /** NVIDIA compute capability, e.g. 8.6; null when the driver can't tell. */
  computeCapability?: number | null;
  kind: 'nvidia' | 'amd' | 'apple' | 'none';
  name: string | null;
  vramBytes: number | null;
  driverVersion: string | null;
  /** AMD only: the chip's gfx target (e.g. gfx1100); null when the chip isn't known. */
  gfxTarget?: string | null;
}

/** Which PyTorch build to install for this machine. */
export interface TorchChoice {
  /** rocm-<gfx target>: AMD's build for that chip, e.g. rocm-gfx1100. */
  variant: 'cu130' | 'cu128' | 'cu126' | `rocm-${string}` | 'mps' | 'cpu';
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
  /**
   * Set when an engine of another version is installed: it is updated instead of set up from scratch.
   * 'engine' keeps Python and PyTorch; 'python' is a full setup, for when the engine's Python is gone.
   */
  engineUpdate: { fromStep: 'engine' | 'python' } | null;
  /** The engine was set up for the CPU and a supported AMD card is found now: offer to switch. */
  canUseGpu: boolean;
  engine: EngineState;
  /** Engine GET /hardware, when the engine is ready. */
  hardware: Record<string, unknown> | null;
  /** Engine GET /presets, when the engine is ready. */
  presets: PresetSummary[] | null;
  /** Largest model size that fits on this machine. */
  canTrainUpTo: { name: string; params: number } | null;
}

/** The engine version this app needs. An installed engine of another version is set up again. */
export const REQUIRED_ENGINE_VERSION = '0.4.8';

/** Progress of a dataset or open-model download. */
export type DatasetEvent =
  | { key: string; type: 'progress'; receivedBytes: number; totalBytes: number | null }
  | { key: string; type: 'done' }
  | { key: string; type: 'error'; message: string }
  | { key: string; type: 'cancelled' };

/** The app's own updates (electron-updater, from the public releases repository). */
export type UpdateState =
  | { status: 'unsupported' }
  | { status: 'idle'; current: string }
  | { status: 'checking'; current: string }
  | { status: 'latest'; current: string }
  | { status: 'available'; current: string; version: string; canInstall: boolean }
  | { status: 'downloading'; current: string; version: string; percent: number }
  | { status: 'ready'; current: string; version: string }
  | { status: 'error'; current: string; message: string; during: 'check' | 'download' };

/** What Settings shows about phone access. */
export interface PhoneAccessState {
  enabled: boolean;
  /** Why phones can't connect although it is on, or null. */
  error: string | null;
  phones: { id: string; name: string }[];
}

/** The phone app started, paused, ended or deleted a run. */
export interface PhoneChange {
  runId: string;
  action: 'start' | 'stop' | 'finish' | 'delete';
}

export interface AiwApi {
  version: string;
  getLauncherState(): Promise<LauncherState>;
  recheckHardware(): Promise<LauncherState>;
  /** useCpu installs the processor (CPU) build even when a GPU was found. */
  installEngine(fromStep?: InstallStep, useCpu?: boolean): Promise<boolean>;
  restartEngine(): Promise<LauncherState>;
  getSettings(): Promise<Settings>;
  saveSettings(s: Settings): Promise<ValidationResult>;
  chooseDataDir(): Promise<string | null>;
  engineRequest<T = unknown>(method: 'GET' | 'POST', path: string, body?: unknown): Promise<EngineResponse<T>>;
  subscribeRun(runId: string, onEvent: (e: unknown) => void): () => void;
  onLauncherState(cb: (s: LauncherState) => void): () => void;
  onInstallEvent(cb: (e: InstallEvent) => void): () => void;
  /** The app is quitting and saving training progress. */
  onQuitting(cb: () => void): () => void;
  /** Download a dataset from the catalog into the data folder. Resolves true when it is complete. */
  downloadDataset(key: string): Promise<boolean>;
  cancelDownload(key: string): Promise<void>;
  /** Ask the user for their own text: one .txt file, or a folder of them. */
  chooseTextSource(kind: 'file' | 'folder'): Promise<string | null>;
  /** Ask where to save a shared model, which .aiw file to import, or which folder gets the Hugging Face files. */
  chooseSharePath(kind: SharePathKind, defaultName?: string): Promise<string | null>;
  onDatasetEvent(cb: (e: DatasetEvent) => void): () => void;
  /** Download an open model's files (fine-tuning step). Resolves true when every file is complete. */
  downloadOpenModel(key: string): Promise<boolean>;
  cancelModelDownload(key: string): Promise<void>;
  onModelEvent(cb: (e: DatasetEvent) => void): () => void;
  /** Close everything: the window and the engine (training progress is saved first). */
  quitApp(): Promise<void>;
  /** Remember that the beginner tutorial was shown. */
  markTutorialSeen(): Promise<void>;
  getUpdateState(): Promise<UpdateState>;
  /** A check the user started: unlike the automatic one, it reports failures. */
  checkForUpdates(): Promise<UpdateState>;
  downloadUpdate(): Promise<void>;
  /** Stops the engine (checkpointing a training run), then closes the app and runs the installer. */
  installUpdate(): Promise<void>;
  openDownloadPage(): Promise<void>;
  onUpdateState(cb: (s: UpdateState) => void): () => void;
  getPhoneAccess(): Promise<PhoneAccessState>;
  setPhoneAccess(on: boolean): Promise<PhoneAccessState>;
  /** A new QR code to pair one phone with, as an image URL; null while phones can't connect. */
  newPhoneCode(): Promise<string | null>;
  unpairPhone(id: string): Promise<PhoneAccessState>;
  onPhoneAccess(cb: (s: PhoneAccessState) => void): () => void;
  onRunsChanged(cb: (change: PhoneChange) => void): () => void;
}

export type SharePathKind = 'save-aiw' | 'open-aiw' | 'hf-folder';
