import { expect, test, type ElectronApplication } from '@playwright/test';
import { version as CURRENT } from '../../package.json';
import { ENGINE_PYTHON, fromMenu, launchApp, workshopShown } from './launch';

/** A version one minor step above the app's own. */
const NEWER = CURRENT.replace(/^(\d+)\.(\d+)\.\d+$/, (_m, major, minor) => `${major}.${Number(minor) + 1}.0`);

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

test('on macOS a newer version is fetched from the download page', async () => {
  test.skip(process.platform !== 'darwin', 'the other systems install updates themselves');
  const { app, launcher } = await launchApp();
  await installFakeUpdater(app, { version: NEWER });
  await launcher.getByRole('button', { name: 'Check for updates' }).click();
  await expect(launcher.getByText(`Version ${NEWER} is available. You have ${CURRENT}.`)).toBeVisible();
  await expect(launcher.getByRole('button', { name: 'Open the download page' })).toBeVisible();
  await expect(launcher.getByRole('button', { name: 'Download and install' })).toHaveCount(0);
  await app.close();
});

test('a newer version is downloaded and installed after the engine has stopped', async () => {
  test.skip(process.platform === 'darwin', 'on macOS the app opens the download page instead');
  const { app, launcher } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await workshopShown(launcher);
  await installFakeUpdater(app, { version: NEWER });

  await fromMenu(launcher, 'Check for updates');
  await expect(launcher.getByText(`Version ${NEWER} is available. You have ${CURRENT}.`)).toBeVisible();

  await launcher.getByRole('button', { name: 'Download and install' }).click();
  await expect(launcher.getByRole('progressbar', { name: 'Update download' })).toBeVisible();
  await app.evaluate(() => (globalThis as any).__fakeUpdates.finishDownload());
  await expect(
    launcher.getByText(`Version ${NEWER} is ready to install. AI Workshop will close, install it and start again.`),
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
  await installFakeUpdater(app, { version: CURRENT });
  await launcher.getByRole('button', { name: 'Check for updates' }).click();
  await expect(launcher.getByText(`You have the latest version (${CURRENT}).`)).toBeVisible();
  await app.close();
});

test('a check that cannot reach GitHub says so', async () => {
  const { app, launcher } = await launchApp();
  await installFakeUpdater(app, { version: null, checkError: 'offline' });
  await launcher.getByRole('button', { name: 'Check for updates' }).click();
  await expect(launcher.getByText("Couldn't check for updates: offline")).toBeVisible();
  await app.close();
});
