import { app, BrowserWindow, dialog, ipcMain } from 'electron';
import { join, resolve } from 'node:path';
import { APP_NAME } from '../shared/types';
import { EngineProcess } from './engine';
import { Installer } from './installer';
import { createHandlers, type Handlers } from './ipc';
import { realRunner } from './runner';

// Tests (and power users) can point the app at a separate user-data folder.
if (process.env.AIW_USER_DATA) app.setPath('userData', process.env.AIW_USER_DATA);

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

let launcher: BrowserWindow | null = null;
let workshop: BrowserWindow | null = null;

function createLauncherWindow(): BrowserWindow {
  const win = new BrowserWindow({
    width: 560,
    height: 720,
    resizable: false,
    title: APP_NAME,
    backgroundColor: '#0f1115',
    webPreferences: secureWebPreferences(),
  });
  void loadView(win, 'launcher');
  win.on('closed', () => (launcher = null));
  return win;
}

async function openWorkshopWindow(): Promise<void> {
  // Filled in by the workshop task.
}

function broadcast(channel: string, payload: unknown) {
  for (const w of BrowserWindow.getAllWindows()) w.webContents.send(`aiw:${channel}`, payload);
}

function registerIpc(h: Handlers) {
  const simple = [
    'getLauncherState', 'recheckHardware', 'installEngine', 'restartEngine', 'getSettings', 'saveSettings',
    'chooseDataDir', 'engineRequest', 'openWorkshop',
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
}

app.whenReady().then(async () => {
  const userDataDir = app.getPath('userData');
  const handlers = createHandlers({
    settingsFile: join(userDataDir, 'settings.json'),
    userDataDir,
    pathOptions: {
      resourcesPath: process.resourcesPath,
      isPackaged: app.isPackaged,
      repoRoot: resolve(app.getAppPath(), '..'),
    },
    run: realRunner,
    platform: process.platform,
    arch: process.arch,
    env: { torchIndexUrl: process.env.AIW_TORCH_INDEX_URL, enginePython: process.env.AIW_ENGINE_PYTHON },
    engineFactory: (o) => new EngineProcess(o),
    installerFactory: (d) => new Installer(d),
    chooseFolder: async () => {
      const r = await dialog.showOpenDialog({ properties: ['openDirectory', 'createDirectory'] });
      return r.canceled ? null : (r.filePaths[0] ?? null);
    },
    openWorkshopWindow,
    broadcast,
  });
  registerIpc(handlers);
  launcher = createLauncherWindow();
  void handlers.startEngineIfInstalled();
});

app.on('window-all-closed', () => app.quit());
