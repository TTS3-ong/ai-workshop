import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { isAbsolute, join } from 'node:path';
import type { Settings, ValidationResult } from '../shared/types';

export function defaultSettings(userDataDir: string): Settings {
  return { dataDir: join(userDataDir, 'data'), gpuMemoryPercent: 90, cpuThreads: null, tutorialSeen: false };
}

const isInt = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v);
const validPercent = (v: unknown): v is number => isInt(v) && v >= 10 && v <= 100;
const validThreads = (v: unknown): v is number | null => v === null || (isInt(v) && v >= 1 && v <= cpus().length);

/** Read settings. Anything missing, broken or out of range falls back to its default. Never throws. */
export function loadSettings(file: string, userDataDir: string): Settings {
  const d = defaultSettings(userDataDir);
  let raw: Record<string, unknown> = {};
  try {
    const parsed = JSON.parse(readFileSync(file, 'utf8'));
    if (parsed && typeof parsed === 'object') raw = parsed;
  } catch {
    return d;
  }
  return {
    dataDir: typeof raw.dataDir === 'string' && isAbsolute(raw.dataDir) ? raw.dataDir : d.dataDir,
    gpuMemoryPercent: validPercent(raw.gpuMemoryPercent) ? raw.gpuMemoryPercent : d.gpuMemoryPercent,
    cpuThreads: validThreads(raw.cpuThreads) ? raw.cpuThreads : d.cpuThreads,
    tutorialSeen: typeof raw.tutorialSeen === 'boolean' ? raw.tutorialSeen : d.tutorialSeen,
  };
}

/** Write settings via a temp file and rename, so a crash never leaves half a file. */
export function saveSettings(file: string, s: Settings): void {
  const tmp = `${file}.tmp`;
  writeFileSync(tmp, JSON.stringify(s, null, 2), 'utf8');
  renameSync(tmp, file);
}

export function validateSettings(s: Settings): ValidationResult {
  if (!validPercent(s.gpuMemoryPercent)) {
    return { ok: false, field: 'gpuMemoryPercent', message: 'Choose a value between 10 and 100 %.' };
  }
  if (!validThreads(s.cpuThreads)) {
    return { ok: false, field: 'cpuThreads', message: `Choose Auto or between 1 and ${cpus().length} threads.` };
  }
  if (!isAbsolute(s.dataDir)) {
    return { ok: false, field: 'dataDir', message: 'Choose a full folder path.' };
  }
  try {
    mkdirSync(s.dataDir, { recursive: true });
    const probe = join(s.dataDir, `.aiw-write-test-${process.pid}`);
    writeFileSync(probe, 'ok');
    rmSync(probe);
  } catch {
    return { ok: false, field: 'dataDir', message: "The app can't write to this folder. Choose another one." };
  }
  return { ok: true };
}
