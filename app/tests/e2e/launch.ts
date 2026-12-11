import { _electron as electron, type ElectronApplication, type Page } from '@playwright/test';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

export const APP_DIR = resolve(__dirname, '../..');
export const REPO_ROOT = resolve(APP_DIR, '..');
export const ENGINE_PYTHON = join(REPO_ROOT, 'engine', '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');

/** Start the built app with a fresh, private user-data folder. */
export async function launchApp(
  env: Record<string, string> = {},
  userData: string = mkdtempSync(join(tmpdir(), 'aiw-e2e-')),
): Promise<{ app: ElectronApplication; launcher: Page; userData: string }> {
  const baseEnv = { ...process.env } as Record<string, string>;
  delete baseEnv.NODE_OPTIONS; // Electron rejects some Node options (e.g. --use-openssl-ca)
  const app = await electron.launch({
    args: [join(APP_DIR, 'out/main/index.js'), ...(process.platform === 'linux' ? ['--no-sandbox'] : [])],
    env: { ...baseEnv, AIW_USER_DATA: userData, AIW_E2E: '1', ...env },
  });
  const launcher = await app.firstWindow();
  return { app, launcher, userData };
}

/** Start the app with the development engine, wait for it, and open the Workshop window. */
export async function openWorkshop(env: Record<string, string> = {}, userData?: string) {
  const started = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON, ...env }, userData);
  await started.launcher.getByText('Engine: ready').waitFor({ timeout: 60_000 });
  const opened = started.app.waitForEvent('window');
  await started.launcher.getByRole('button', { name: '▶ Start Workshop' }).click();
  const workshop = await opened;
  await workshop.getByRole('navigation', { name: 'Steps' }).waitFor();
  const close = async () => {
    await started.app.evaluate(async () => (globalThis as any).__aiwTest.shutdown());
    await started.app.close();
  };
  return { ...started, workshop, close };
}
