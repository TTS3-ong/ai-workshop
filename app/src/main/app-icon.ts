import { join } from 'node:path';

/**
 * The icon file a window should carry. Only Linux needs one: Windows and macOS take the icon from the
 * installed app itself, while a Linux taskbar often reads it from the window.
 */
export function windowIcon(platform: NodeJS.Platform, packaged: boolean, resourcesPath: string, appPath: string): string | undefined {
  if (platform !== 'linux') return undefined;
  return packaged ? join(resourcesPath, 'icon.png') : join(appPath, 'build', 'icon.png');
}
