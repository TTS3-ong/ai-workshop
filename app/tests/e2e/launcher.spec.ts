import { expect, test, type ElectronApplication } from '@playwright/test';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { ENGINE_PYTHON, launchApp } from './launch';

async function shutdown(app: ElectronApplication) {
  await app.evaluate(async () => (globalThis as any).__aiwTest.shutdown());
  await app.close();
}

test('ready state shows the machine and what it can train', async () => {
  const { app, launcher } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await expect(launcher.getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });
  await expect(launcher.getByText('You can train up to:')).toBeVisible();
  await expect(launcher.getByText('No dedicated GPU (CPU will be used)')).toBeVisible();
  await expect(launcher.getByRole('button', { name: '▶ Start Workshop' })).toBeEnabled();
  await shutdown(app);
});

test('settings: saving restarts the engine; a bad folder shows an inline error', async () => {
  const { app, launcher } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await expect(launcher.getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });

  await launcher.getByRole('button', { name: 'Settings' }).click();
  await launcher.getByLabel('CPU threads').selectOption('1');
  await launcher.getByRole('button', { name: 'Save' }).click();
  await expect(launcher.getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });
  expect(await launcher.evaluate(() => (window as any).aiw.getSettings())).toMatchObject({ cpuThreads: 1 });

  const dir = mkdtempSync(join(tmpdir(), 'aiw-bad-'));
  writeFileSync(join(dir, 'file'), 'x');
  const bad = join(dir, 'file', 'sub');
  await app.evaluate((_e, p) => ((globalThis as any).__aiwTest.nextChosenFolder = p), bad);
  await launcher.getByRole('button', { name: 'Settings' }).click();
  await launcher.getByRole('button', { name: 'Change…' }).click();
  await launcher.getByRole('button', { name: 'Save' }).click();
  await expect(launcher.getByText("can't write")).toBeVisible();
  await launcher.getByRole('button', { name: 'Cancel' }).click();
  await shutdown(app);
});

test('an engine crash can be recovered with Restart engine', async () => {
  const { app, launcher } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await expect(launcher.getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });
  const pid = await app.evaluate(() => (globalThis as any).__aiwTest.enginePid());
  process.kill(pid);
  await expect(launcher.getByText('The engine stopped unexpectedly.')).toBeVisible({ timeout: 10_000 });
  await launcher.getByRole('button', { name: 'Restart engine' }).click();
  await expect(launcher.getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });
  await shutdown(app);
});

test('a fresh machine is offered the first-time setup', async () => {
  const { app, launcher } = await launchApp();
  await expect(launcher.getByText('First-time setup')).toBeVisible({ timeout: 30_000 });
  await expect(launcher.getByRole('button', { name: 'Install engine' })).toBeVisible();
  await app.close();
});

test('an engine of another version is updated from the engine step', async () => {
  const userData = mkdtempSync(join(tmpdir(), 'aiw-e2e-'));
  const engineDir = join(userData, 'data', 'engine');
  const python = process.platform === 'win32' ? join(engineDir, '.venv', 'Scripts', 'python.exe') : join(engineDir, '.venv', 'bin', 'python');
  mkdirSync(dirname(python), { recursive: true });
  writeFileSync(python, ''); // not a real Python: the update fails at once, but only after starting at the engine step
  writeFileSync(
    join(engineDir, 'engine.json'),
    JSON.stringify({ variant: 'cpu', torchVersion: '2.9.0', engineVersion: '0.1.0', cuda: false, mps: false, installedAt: 'x' }),
  );
  const { app, launcher } = await launchApp({}, userData);
  await expect(launcher.getByRole('heading', { name: 'The engine needs an update' })).toBeVisible({ timeout: 30_000 });
  await expect(launcher.getByText('First-time setup')).toHaveCount(0);
  await launcher.getByRole('button', { name: 'Update engine' }).click();
  await expect(launcher.getByText('Setup failed at: Installing the AI Workshop engine')).toBeVisible({ timeout: 60_000 });
  await app.close();
});
