import { expect, test, type ElectronApplication } from '@playwright/test';
import { createConnection } from 'node:net';
import { ENGINE_PYTHON, launchApp } from './launch';

function portRefuses(port: number): Promise<boolean> {
  return new Promise((done) => {
    const s = createConnection({ host: '127.0.0.1', port });
    s.once('connect', () => (s.destroy(), done(false)));
    s.once('error', () => done(true));
  });
}

const launcherShown = (app: ElectronApplication) =>
  app.evaluate(({ BrowserWindow }) =>
    BrowserWindow.getAllWindows().find((w) => w.webContents.getURL().includes('#/launcher'))?.isVisible() ?? null,
  );

async function readyApp() {
  const started = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await expect(started.launcher.getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });
  const port: number = await started.launcher.evaluate(async () => (await (window as any).aiw.getLauncherState()).engine.port);
  return { ...started, port };
}

test('closing the launcher keeps the app and the engine running; the tray icon brings it back', async () => {
  const { app, port } = await readyApp();

  await app.evaluate(({ BrowserWindow }) =>
    BrowserWindow.getAllWindows().find((w) => w.webContents.getURL().includes('#/launcher'))!.close(),
  );
  await expect.poll(() => launcherShown(app)).toBe(false);
  expect(await portRefuses(port)).toBe(false);

  await app.evaluate(() => (globalThis as any).__aiwTest.trayOpen());
  await expect.poll(() => launcherShown(app)).toBe(true);

  await app.evaluate(async () => (globalThis as any).__aiwTest.shutdown());
  await app.close();
});

test('"Quit AI Workshop" in the launcher closes the app and stops the engine', async () => {
  const { app, launcher, port } = await readyApp();
  const closed = app.waitForEvent('close');
  await launcher.getByRole('button', { name: 'Quit AI Workshop' }).click();
  await closed;
  expect(await portRefuses(port)).toBe(true);
});

test('"Quit AI Workshop" in the Workshop closes both windows and stops the engine', async () => {
  const { app, launcher, port } = await readyApp();
  const opened = app.waitForEvent('window');
  await launcher.getByRole('button', { name: '▶ Start Workshop' }).click();
  const workshop = await opened;
  await workshop.getByRole('navigation', { name: 'Steps' }).waitFor();

  const closed = app.waitForEvent('close');
  await workshop.getByRole('button', { name: 'Quit AI Workshop' }).click();
  await closed;
  expect(await portRefuses(port)).toBe(true);
});
