import { expect, test, type ElectronApplication } from '@playwright/test';
import { ENGINE_PYTHON, launchApp } from './launch';

/** Put a fake electron-updater into the main process. It records its calls on globalThis.__fakeUpdates. */
async function installFakeUpdater(app: ElectronApplication, opts: { version: string | null; checkError?: string }) {
  await app.evaluate((_e, o) => {
    const g = globalThis as any;
    const listeners: ((p: { percent: number }) => void)[] = [];
    g.__fakeUpdates = { calls: [] as string[], pidAtInstall: 'not called' as unknown, finishDownload: null };
    g.__aiwTest.updater = {
      autoDownload: true,
      autoInstallOnAppQuit: true,
      async checkForUpdates() {
        g.__fakeUpdates.calls.push('check');
        if (o.checkError) throw new Error(o.checkError);
        return o.version ? { updateInfo: { version: o.version } } : null;
      },
      async downloadUpdate() {
        g.__fakeUpdates.calls.push('download');
        for (const cb of listeners) cb({ percent: 50 });
        await new Promise((resolve) => (g.__fakeUpdates.finishDownload = resolve));
        return [];
      },
      quitAndInstall() {
        g.__fakeUpdates.calls.push('quitAndInstall');
        g.__fakeUpdates.pidAtInstall = g.__aiwTest.enginePid() ?? null;
      },
      on(_event: string, cb: (p: { percent: number }) => void) {
        listeners.push(cb);
        return this;
      },
    };
  }, opts);
}

test('a newer version is downloaded and installed after the engine has stopped', async () => {
  const { app, launcher } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await expect(launcher.getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });
  await installFakeUpdater(app, { version: '0.3.0' });

  await launcher.getByRole('button', { name: 'Check for updates' }).click();
  await expect(launcher.getByText('Version 0.3.0 is available. You have 0.2.0.')).toBeVisible();

  await launcher.getByRole('button', { name: 'Download and install' }).click();
  await expect(launcher.getByRole('progressbar', { name: 'Update download' })).toBeVisible();
  await app.evaluate(() => (globalThis as any).__fakeUpdates.finishDownload());
  await expect(
    launcher.getByText('Version 0.3.0 is ready to install. AI Workshop will close, install it and start again.'),
  ).toBeVisible();

  await launcher.getByRole('button', { name: 'Restart and install' }).click();
  await expect
    .poll(() => app.evaluate(() => (globalThis as any).__fakeUpdates.calls.at(-1)))
    .toBe('quitAndInstall');
  // The engine (and its training run) was stopped before the installer was started.
  expect(await app.evaluate(() => (globalThis as any).__fakeUpdates.pidAtInstall)).toBeNull();
  await app.close();
});

test('the same version reports that the app is up to date', async () => {
  const { app, launcher } = await launchApp();
  await installFakeUpdater(app, { version: '0.2.0' });
  await launcher.getByRole('button', { name: 'Check for updates' }).click();
  await expect(launcher.getByText('You have the latest version (0.2.0).')).toBeVisible();
  await app.close();
});

test('a check that cannot reach GitHub says so', async () => {
  const { app, launcher } = await launchApp();
  await installFakeUpdater(app, { version: null, checkError: 'offline' });
  await launcher.getByRole('button', { name: 'Check for updates' }).click();
  await expect(launcher.getByText("Couldn't check for updates: offline")).toBeVisible();
  await app.close();
});
