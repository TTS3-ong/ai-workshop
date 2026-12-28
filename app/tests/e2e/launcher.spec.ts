import { expect, test, type ElectronApplication } from '@playwright/test';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { ENGINE_PYTHON, fromMenu, launchApp, workshopShown } from './launch';
import { REQUIRED_ENGINE_VERSION } from '../../src/shared/types';

async function shutdown(app: ElectronApplication) {
  await app.evaluate(async () => (globalThis as any).__aiwTest.shutdown());
  await app.close();
}

test('once the engine is ready the Workshop opens; the menu shows the machine and what it can train', async () => {
  const { app, launcher } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await workshopShown(launcher);
  expect(await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().length)).toBe(1);
  await fromMenu(launcher, 'Your computer');
  const panel = launcher.getByRole('dialog', { name: 'Your computer' });
  await expect(panel.getByText('Engine: ready')).toBeVisible();
  await expect(panel.getByText('You can train up to:')).toBeVisible();
  await expect(panel.getByText('No dedicated GPU (CPU will be used)')).toBeVisible();
  await panel.getByRole('button', { name: 'Close' }).click();
  await expect(panel).toBeHidden();
  await shutdown(app);
});

test('settings: saving restarts the engine; a bad folder shows an inline error', async () => {
  const { app, launcher } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await workshopShown(launcher);

  await fromMenu(launcher, 'Settings');
  const settings = launcher.getByRole('dialog', { name: 'Settings' });
  await settings.getByLabel('CPU threads').selectOption('1');
  await settings.getByRole('button', { name: 'Save' }).click();
  await fromMenu(launcher, 'Your computer');
  await expect(launcher.getByRole('dialog', { name: 'Your computer' }).getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });
  await launcher.getByRole('button', { name: 'Close' }).click();
  expect(await launcher.evaluate(() => (window as any).aiw.getSettings())).toMatchObject({ cpuThreads: 1 });

  const dir = mkdtempSync(join(tmpdir(), 'aiw-bad-'));
  writeFileSync(join(dir, 'file'), 'x');
  const bad = join(dir, 'file', 'sub');
  await app.evaluate((_e, p) => ((globalThis as any).__aiwTest.nextChosenFolder = p), bad);
  await fromMenu(launcher, 'Settings');
  await settings.getByRole('button', { name: 'Change…' }).click();
  await settings.getByRole('button', { name: 'Save' }).click();
  await expect(settings.getByText("can't write")).toBeVisible();
  await settings.getByRole('button', { name: 'Cancel' }).click();
  await shutdown(app);
});

test('an engine crash can be recovered with Restart engine', async () => {
  const { app, launcher } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await workshopShown(launcher);
  const pid = await app.evaluate(() => (globalThis as any).__aiwTest.enginePid());
  process.kill(pid);
  const banner = launcher.getByRole('alert').filter({ hasText: 'The engine stopped unexpectedly.' });
  await expect(banner).toBeVisible({ timeout: 10_000 });
  await banner.getByRole('button', { name: 'Restart engine' }).click();
  await expect(banner).toBeHidden({ timeout: 60_000 });
  await expect(launcher.getByRole('navigation', { name: 'Steps' })).toBeVisible();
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

const AMD_XTX = { kind: 'amd', name: 'AMD Radeon RX 7900 XTX', vramBytes: 25753026560, driverVersion: null, gfxTarget: 'gfx1100' };

test("a fresh machine with an AMD card gets AMD's PyTorch", async () => {
  test.skip(process.platform === 'darwin', 'Apple Silicon Macs have no AMD cards: the app never looks for one there');
  const { app, launcher } = await launchApp({ AIW_E2E_GPU: JSON.stringify(AMD_XTX) });
  await expect(launcher.getByText('First-time setup')).toBeVisible({ timeout: 30_000 });
  await expect(launcher.getByText('AMD Radeon RX 7900 XTX with 24.0 GB of video memory')).toBeVisible();
  await expect(launcher.getByText('in the version built for your AMD GPU', { exact: false })).toBeVisible();
  await app.close();
});

test('an unsupported AMD card is shown and the CPU is used', async () => {
  test.skip(process.platform === 'darwin', 'Apple Silicon Macs have no AMD cards: the app never looks for one there');
  const rx580 = { ...AMD_XTX, name: 'Radeon RX 580', vramBytes: 8589934592, gfxTarget: null };
  const { app, launcher } = await launchApp({ AIW_E2E_GPU: JSON.stringify(rx580) });
  await expect(
    launcher.getByText("Your AMD card (Radeon RX 580) isn't supported by AMD's PyTorch, so training uses the processor (CPU)."),
  ).toBeVisible({ timeout: 30_000 });
  await expect(launcher.getByText('Radeon RX 580 (not usable for training, CPU will be used)')).toBeVisible();
  await app.close();
});

test('an engine installed for the CPU offers Use my GPU', async () => {
  test.skip(process.platform === 'darwin', 'Apple Silicon Macs have no AMD cards: the app never looks for one there');
  const userData = mkdtempSync(join(tmpdir(), 'aiw-e2e-'));
  const engineDir = join(userData, 'data', 'engine');
  const python = process.platform === 'win32' ? join(engineDir, '.venv', 'Scripts', 'python.exe') : join(engineDir, '.venv', 'bin', 'python');
  mkdirSync(dirname(python), { recursive: true });
  writeFileSync(python, '');
  writeFileSync(
    join(engineDir, 'engine.json'),
    JSON.stringify({ variant: 'cpu', torchVersion: '2.9.0', engineVersion: REQUIRED_ENGINE_VERSION, cuda: false, mps: false, installedAt: 'x' }),
  );
  const { app, launcher } = await launchApp({ AIW_E2E_GPU: JSON.stringify(AMD_XTX) }, userData);
  const panel = launcher.getByRole('region', { name: 'Use your GPU' });
  await expect(panel).toBeVisible({ timeout: 30_000 });
  await expect(panel.getByText('Your AMD card can be used for training.')).toBeVisible();
  await expect(panel.getByText('PyTorch is downloaded again in the version for your card. Python, your models and runs are kept.')).toBeVisible();
  await panel.getByRole('button', { name: 'Use my GPU' }).click();
  // The switch starts at the venv step, so Python is kept: the step line shows while it runs, the failure if it ends quickly.
  await expect(launcher.getByText(/^(Step 2 of 5: |Setup failed at: )Creating the engine's private folder/)).toBeVisible({ timeout: 30_000 });
  await app.close();
});

test('a failed AMD setup offers the processor (CPU) instead', async () => {
  test.skip(process.platform === 'darwin', 'Apple Silicon Macs have no AMD cards: the app never looks for one there');
  const userData = mkdtempSync(join(tmpdir(), 'aiw-e2e-'));
  const engineDir = join(userData, 'data', 'engine');
  const python = process.platform === 'win32' ? join(engineDir, '.venv', 'Scripts', 'python.exe') : join(engineDir, '.venv', 'bin', 'python');
  mkdirSync(dirname(python), { recursive: true });
  writeFileSync(python, '');
  writeFileSync(
    join(engineDir, 'engine.json'),
    JSON.stringify({ variant: 'cpu', torchVersion: '2.9.0', engineVersion: REQUIRED_ENGINE_VERSION, cuda: false, mps: false, installedAt: 'x' }),
  );
  // No Python for uv to find and none to download: the venv step fails at once.
  const { app, launcher } = await launchApp(
    {
      AIW_E2E_GPU: JSON.stringify(AMD_XTX),
      UV_PYTHON_DOWNLOADS: 'never',
      UV_PYTHON_INSTALL_DIR: mkdtempSync(join(tmpdir(), 'aiw-e2e-uvpy-')),
    },
    userData,
  );
  await launcher.getByRole('region', { name: 'Use your GPU' }).getByRole('button', { name: 'Use my GPU' }).click({ timeout: 30_000 });
  const failed = launcher.getByRole('region', { name: 'Setup failed' });
  await expect(failed.getByText("Setup failed at: Creating the engine's private folder")).toBeVisible({ timeout: 60_000 });
  await failed.getByRole('button', { name: 'Use the processor (CPU) instead' }).click();
  await expect(launcher.getByText(/^(Step 2 of 5: |Setup failed at: )Creating the engine's private folder/)).toBeVisible({ timeout: 30_000 });
  await app.close();
});
