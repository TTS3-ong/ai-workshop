import { _electron as electron, type ElectronApplication, type Page } from '@playwright/test';
import { existsSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

export const APP_DIR = resolve(__dirname, '../..');
export const REPO_ROOT = resolve(APP_DIR, '..');
export const ENGINE_PYTHON = join(REPO_ROOT, 'engine', '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');

/**
 * Start the built app with a fresh, private user-data folder. `launcher` is its one window.
 * The beginner tutorial counts as seen in a new folder, unless `tutorial` is true.
 */
export async function launchApp(
  env: Record<string, string> = {},
  userData: string = mkdtempSync(join(tmpdir(), 'aiw-e2e-')),
  opts: { tutorial?: boolean } = {},
): Promise<{ app: ElectronApplication; launcher: Page; userData: string }> {
  const settings = join(userData, 'settings.json');
  if (!opts.tutorial && !existsSync(settings)) writeFileSync(settings, JSON.stringify({ tutorialSeen: true }));
  const baseEnv = { ...process.env } as Record<string, string>;
  delete baseEnv.NODE_OPTIONS; // Electron rejects some Node options (e.g. --use-openssl-ca)
  const app = await electron.launch({
    args: [join(APP_DIR, 'out/main/index.js'), ...(process.platform === 'linux' ? ['--no-sandbox'] : [])],
    env: { ...baseEnv, AIW_USER_DATA: userData, AIW_E2E: '1', ...env },
  });
  const launcher = await app.firstWindow();
  return { app, launcher, userData };
}

/** The Workshop shows by itself while the engine starts; this waits until the engine is ready too. */
export function workshopShown(page: Page, timeout = 60_000) {
  return page.getByRole('navigation', { name: 'Steps' }).getByText('Connected to the engine').waitFor({ timeout });
}

/** Open the menu at the top right and choose one of its items. */
export async function fromMenu(page: Page, item: string) {
  await page.getByRole('button', { name: 'Menu' }).click();
  await page.getByRole('menuitem', { name: item }).click();
}

/** Start the app with the development engine and wait for the Workshop. */
export async function openWorkshop(env: Record<string, string> = {}, userData?: string, opts: { tutorial?: boolean } = {}) {
  const started = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON, ...env }, userData, opts);
  await workshopShown(started.launcher);
  const close = async () => {
    await started.app.evaluate(async () => (globalThis as any).__aiwTest.shutdown());
    await started.app.close();
  };
  return { ...started, workshop: started.launcher, close };
}
