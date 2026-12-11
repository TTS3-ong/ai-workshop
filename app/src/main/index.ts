import { app, BrowserWindow } from 'electron';
import { join } from 'node:path';
import { APP_NAME } from '../shared/types';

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
  return win;
}

app.whenReady().then(() => {
  createLauncherWindow();
});

app.on('window-all-closed', () => app.quit());
