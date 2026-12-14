import type { MenuItemConstructorOptions } from 'electron';
import { join } from 'node:path';
import { APP_NAME } from '../shared/types';

interface ClosableWindow {
  on(event: 'close', listener: (e: { preventDefault(): void }) => void): unknown;
  hide(): void;
}

/** Closing the window hides it, so the app and its engine keep running in the background. */
export function hideOnClose(win: ClosableWindow, quitting: () => boolean): void {
  win.on('close', (e) => {
    if (quitting()) return;
    e.preventDefault();
    win.hide();
  });
}

/** The menu of the app's icon in the system tray. */
export function trayMenu(actions: { open(): void; quit(): void }): MenuItemConstructorOptions[] {
  return [
    { label: `Open ${APP_NAME}`, click: () => actions.open() },
    { label: `Quit ${APP_NAME}`, click: () => actions.quit() },
  ];
}

/** The picture for the tray icon: the app icon shipped with the installed app, or the build icon in development. */
export function trayIconPath(packaged: boolean, resourcesPath: string, appPath: string): string {
  return packaged ? join(resourcesPath, 'icon.png') : join(appPath, 'build', 'icon.png');
}
