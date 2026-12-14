import { expect, test } from '@playwright/test';
import { createConnection } from 'node:net';
import { ENGINE_PYTHON, fromMenu, launchApp, workshopShown } from './launch';

function portRefuses(port: number): Promise<boolean> {
  return new Promise((done) => {
    const s = createConnection({ host: '127.0.0.1', port });
    s.once('connect', () => (s.destroy(), done(false)));
    s.once('error', () => done(true));
  });
}

async function readyApp() {
  const started = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await workshopShown(started.launcher);
  const port: number = await started.launcher.evaluate(async () => (await (window as any).aiw.getLauncherState()).engine.port);
  return { ...started, port };
}

test('closing the window keeps the app and the engine running; the tray icon brings it back', async () => {
  const { app, port } = await readyApp();
  const shown = () => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]?.isVisible() ?? null);

  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].close());
  await expect.poll(shown).toBe(false);
  expect(await portRefuses(port)).toBe(false);

  await app.evaluate(() => (globalThis as any).__aiwTest.trayOpen());
  await expect.poll(shown).toBe(true);

  await app.evaluate(async () => (globalThis as any).__aiwTest.shutdown());
  await app.close();
});

test('"Quit AI Workshop" in the menu closes the app and stops the engine', async () => {
  const { app, launcher, port } = await readyApp();
  const closed = app.waitForEvent('close');
  await fromMenu(launcher, 'Quit AI Workshop');
  await closed;
  expect(await portRefuses(port)).toBe(true);
});

test('"Quit AI Workshop" works on the setup screen too', async () => {
  const { app, launcher } = await launchApp();
  await expect(launcher.getByText('First-time setup')).toBeVisible({ timeout: 30_000 });
  const closed = app.waitForEvent('close');
  await launcher.getByRole('button', { name: 'Quit AI Workshop' }).click();
  await closed;
});
