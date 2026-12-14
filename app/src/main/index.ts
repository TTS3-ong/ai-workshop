import { app, BrowserWindow, dialog, ipcMain, Menu, nativeImage, net, shell, Tray } from 'electron';
import { autoUpdater } from 'electron-updater';
import { join } from 'node:path';
import { version as APP_VERSION } from '../../package.json';
import { DOWNLOADABLE } from '../shared/catalog';
import { APP_NAME } from '../shared/types';
import { windowIcon } from './app-icon';
import { hideOnClose, trayIconPath, trayMenu } from './background';
import { withAiwExtension } from './share-path';
import { EngineProcess } from './engine';
import { Installer } from './installer';
import { createHandlers, type Handlers } from './ipc';
import { repoRootFromMain } from './paths';
import { realRunner } from './runner';
import { createUpdates, type UpdaterLike } from './updater';

// Tests (and power users) can point the app at a separate user-data folder.
if (process.env.AIW_USER_DATA) app.setPath('userData', process.env.AIW_USER_DATA);

// One copy per data folder: two would fight over the engine install and the runs.
const isPrimary = app.requestSingleInstanceLock();
if (!isPrimary) app.exit(0);

function secureWebPreferences(): Electron.WebPreferences {
  return {
    preload: join(__dirname, '../preload/index.js'),
    contextIsolation: true,
    nodeIntegration: false,
    sandbox: true,
  };
}

export function loadView(win: BrowserWindow, view: 'launcher' | 'workshop'): Promise<void> {
  if (process.env.ELECTRON_RENDERER_URL) return win.loadURL(`${process.env.ELECTRON_RENDERER_URL}#/${view}`);
  return win.loadFile(join(__dirname, '../renderer/index.html'), { hash: `/${view}` });
}

/** End-to-end test hooks, reachable from Playwright's app.evaluate(). Only with AIW_E2E=1 in development. */
interface TestHooks {
  nextChosenFolder: string | null;
  /** Answers the next "choose your own text" dialog. */
  nextChosenPath: string | null;
  /** Replaces catalog download URLs, by dataset key. */
  datasetUrls: Record<string, string>;
  /** Replaces https://huggingface.co in open-model file URLs. */
  openModelBaseUrl: string | null;
  enginePid: () => number | undefined;
  shutdown: () => Promise<void>;
  /** A fake electron-updater; development builds have no updates without it. */
  updater: UpdaterLike | null;
  /** Does what clicking the tray icon does. */
  trayOpen: () => void;
}
const testHooks: TestHooks | null =
  process.env.AIW_E2E === '1' && !app.isPackaged
    ? { nextChosenFolder: null, nextChosenPath: null, datasetUrls: {}, openModelBaseUrl: null, enginePid: () => undefined, shutdown: async () => {}, updater: null, trayOpen: () => {} }
    : null;
if (testHooks) (globalThis as unknown as { __aiwTest: TestHooks }).__aiwTest = testHooks;

let launcher: BrowserWindow | null = null;
let workshop: BrowserWindow | null = null;
let handlers: Handlers | null = null;
let quitting = false;
let tray: Tray | null = null;

/** Bring the app back from the background: the Workshop if it is open, otherwise the launcher. */
function showApp(): void {
  const win = workshop ?? launcher;
  if (!win) return;
  if (win.isMinimized()) win.restore();
  win.show();
  win.focus();
}

/** The icon in the system tray that keeps the app reachable while its windows are closed. */
function createTray(): void {
  const icon = nativeImage
    .createFromPath(trayIconPath(app.isPackaged, process.resourcesPath, app.getAppPath()))
    .resize({ width: process.platform === 'darwin' ? 16 : 32 });
  tray = new Tray(icon);
  tray.setToolTip(APP_NAME);
  tray.setContextMenu(Menu.buildFromTemplate(trayMenu({ open: showApp, quit: () => app.quit() })));
  tray.on('click', showApp);
}

function createLauncherWindow(): BrowserWindow {
  const win = new BrowserWindow({
    width: 560,
    height: 720,
    resizable: false,
    title: APP_NAME,
    icon: windowIcon(process.platform, app.isPackaged, process.resourcesPath, app.getAppPath()),
    backgroundColor: '#0f1115',
    webPreferences: secureWebPreferences(),
  });
  void loadView(win, 'launcher');
  hideOnClose(win, () => quitting); // the app keeps running in the background, with its tray icon
  win.on('closed', () => (launcher = null));
  return win;
}

async function openWorkshopWindow(): Promise<void> {
  if (workshop) {
    workshop.focus();
    return;
  }
  workshop = new BrowserWindow({
    width: 1280,
    height: 800,
    resizable: true,
    title: APP_NAME,
    icon: windowIcon(process.platform, app.isPackaged, process.resourcesPath, app.getAppPath()),
    backgroundColor: '#151b26',
    webPreferences: secureWebPreferences(),
  });
  workshop.on('closed', () => {
    workshop = null;
    if (!quitting) launcher?.show();
  });
  launcher?.hide();
  await loadView(workshop, 'workshop');
}

function broadcast(channel: string, payload: unknown) {
  for (const w of BrowserWindow.getAllWindows()) w.webContents.send(`aiw:${channel}`, payload);
}

type Updates = ReturnType<typeof createUpdates>;

function registerIpc(h: Handlers, u: Updates) {
  const simple = [
    'getLauncherState', 'recheckHardware', 'installEngine', 'restartEngine', 'getSettings', 'saveSettings',
    'chooseDataDir', 'engineRequest', 'openWorkshop', 'downloadDataset', 'cancelDownload', 'chooseTextSource',
    'downloadOpenModel', 'cancelModelDownload', 'chooseSharePath',
  ] as const;
  for (const name of simple) {
    ipcMain.handle(`aiw:${name}`, (_e, ...args: unknown[]) => (h[name] as (...a: unknown[]) => unknown)(...args));
  }
  ipcMain.handle('aiw:subscribe', (e, runId: string) => {
    const sender = e.sender;
    const id = h.subscribe(runId, (event) => {
      if (!sender.isDestroyed()) sender.send('aiw:run-event', { subId: id, event });
    });
    return id;
  });
  ipcMain.handle('aiw:unsubscribe', (_e, id: number) => h.unsubscribe(id));
  ipcMain.handle('aiw:getUpdateState', () => u.state());
  ipcMain.handle('aiw:checkForUpdates', () => u.check(true));
  ipcMain.handle('aiw:downloadUpdate', () => u.download());
  ipcMain.handle('aiw:installUpdate', () => u.install());
  ipcMain.handle('aiw:openDownloadPage', () => u.openDownloadPage());
  ipcMain.handle('aiw:quitApp', () => app.quit());
  ipcMain.handle('aiw:showLauncher', () => {
    launcher?.show();
    launcher?.focus();
  });
}

app.on('second-instance', showApp);
app.on('activate', showApp); // macOS: clicking the app in the Dock

app.whenReady().then(async () => {
  if (!isPrimary) return;
  const userDataDir = app.getPath('userData');
  const h = createHandlers({
    settingsFile: join(userDataDir, 'settings.json'),
    userDataDir,
    pathOptions: {
      resourcesPath: process.resourcesPath,
      isPackaged: app.isPackaged,
      repoRoot: repoRootFromMain(__dirname),
    },
    run: realRunner,
    platform: process.platform,
    arch: process.arch,
    env: {
      torchIndexUrl: process.env.AIW_TORCH_INDEX_URL,
      enginePython: process.env.AIW_ENGINE_PYTHON,
      gpu: testHooks ? process.env.AIW_E2E_GPU : undefined,
    },
    openModelBaseUrl: () => testHooks?.openModelBaseUrl ?? null,
    engineFactory: (o) => new EngineProcess(o),
    installerFactory: (d) => new Installer(d),
    chooseFolder: async () => {
      if (testHooks && testHooks.nextChosenFolder !== null) {
        const f = testHooks.nextChosenFolder;
        testHooks.nextChosenFolder = null;
        return f;
      }
      const r = await dialog.showOpenDialog({ properties: ['openDirectory', 'createDirectory'] });
      return r.canceled ? null : (r.filePaths[0] ?? null);
    },
    openWorkshopWindow,
    broadcast,
    fetch: net.fetch as unknown as typeof fetch, // respects the system's proxy settings
    catalog: () => DOWNLOADABLE.map((d) => ({ ...d, url: testHooks?.datasetUrls[d.key] ?? d.url })),
    chooseTextSource: async (kind) => {
      if (testHooks && testHooks.nextChosenPath !== null) {
        const p = testHooks.nextChosenPath;
        testHooks.nextChosenPath = null;
        return p;
      }
      const r = await dialog.showOpenDialog(
        kind === 'file'
          ? { properties: ['openFile'], filters: [{ name: 'Text files', extensions: ['txt'] }] }
          : { properties: ['openDirectory'] },
      );
      return r.canceled ? null : (r.filePaths[0] ?? null);
    },
    chooseSharePath: async (kind, defaultName) => {
      if (testHooks && testHooks.nextChosenPath !== null) {
        const p = testHooks.nextChosenPath;
        testHooks.nextChosenPath = null;
        return p;
      }
      const aiw = [{ name: 'AI Workshop models', extensions: ['aiw'] }];
      if (kind === 'save-aiw') {
        const r = await dialog.showSaveDialog({ defaultPath: defaultName, filters: aiw });
        return r.canceled || !r.filePath ? null : withAiwExtension(r.filePath);
      }
      const r = await dialog.showOpenDialog(
        kind === 'open-aiw'
          ? { properties: ['openFile'], filters: aiw }
          : { title: 'Choose an empty folder for the Hugging Face files', properties: ['openDirectory', 'createDirectory'] },
      );
      return r.canceled ? null : (r.filePaths[0] ?? null);
    },
  });
  handlers = h;
  const updates = createUpdates({
    updater: () => (app.isPackaged ? (autoUpdater as unknown as UpdaterLike) : (testHooks?.updater ?? null)),
    current: APP_VERSION,
    platform: process.platform,
    broadcast: (s) => broadcast('update-state', s),
    beforeInstall: async () => {
      // Set before quitAndInstall: the before-quit handler below then lets electron-updater's quit through.
      quitting = true;
      broadcast('quitting', null);
      await h.shutdown().catch(() => {});
    },
    openExternal: (url) => shell.openExternal(url),
  });
  registerIpc(h, updates);
  if (testHooks) {
    testHooks.enginePid = () => h.enginePid();
    testHooks.shutdown = () => h.shutdown();
  }
  launcher = createLauncherWindow();
  createTray();
  if (testHooks) testHooks.trayOpen = showApp;
  void h.startEngineIfInstalled();
  // The only automatic network call: it shows a banner when a new version is out, nothing more.
  if (app.isPackaged) void updates.check(false);
});

// Windows only close for good while the app quits (closing the launcher just hides it).
app.on('window-all-closed', () => app.quit());

// Stop the engine before exiting, so a training run is checkpointed and can be resumed.
app.on('before-quit', (e) => {
  if (quitting) return;
  quitting = true;
  e.preventDefault();
  broadcast('quitting', null);
  const stop = handlers ? handlers.shutdown() : Promise.resolve();
  void stop.catch(() => {}).finally(() => app.exit(0));
});
