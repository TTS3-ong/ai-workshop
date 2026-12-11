import { join, resolve } from 'node:path';
import type { Settings } from '../shared/types';

export interface PathOptions {
  resourcesPath: string;
  isPackaged: boolean;
  repoRoot: string;
  platform?: NodeJS.Platform;
}

/** Where everything lives, derived from the settings. */
export function appPaths(settings: Settings, opts: PathOptions) {
  const platform = opts.platform ?? process.platform;
  const win = platform === 'win32';
  const engineDir = join(settings.dataDir, 'engine');
  const venvDir = join(engineDir, '.venv');
  return {
    pythonDir: join(settings.dataDir, 'python'),
    cacheDir: join(settings.dataDir, 'cache'),
    engineDir,
    venvDir,
    venvPython: win ? join(venvDir, 'Scripts', 'python.exe') : join(venvDir, 'bin', 'python'),
    markerFile: join(engineDir, 'engine.json'),
    workshopDataDir: join(settings.dataDir, 'workshop'),
    engineSource: opts.isPackaged ? join(opts.resourcesPath, 'engine') : join(opts.repoRoot, 'engine'),
    uvCandidates: [...(opts.isPackaged ? [join(opts.resourcesPath, 'bin', win ? 'uv.exe' : 'uv')] : []), 'uv'],
  };
}

export type AppPaths = ReturnType<typeof appPaths>;

/**
 * The repository root in development, from the folder of the built main
 * process (`<repo>/app/out/main`). app.getAppPath() is no use here: it depends
 * on how Electron was started.
 */
export function repoRootFromMain(mainDir: string): string {
  return resolve(mainDir, '..', '..', '..');
}
