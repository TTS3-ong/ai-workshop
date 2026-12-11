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
