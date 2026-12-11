import { expect, test } from '@playwright/test';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { APP_DIR, launchApp } from './launch';

test('a second start of the app exits and leaves the first one running', async () => {
  const { app, launcher, userData } = await launchApp();
  await expect(launcher.getByText('First-time setup')).toBeVisible({ timeout: 30_000 });

  const electronBin = createRequire(__filename)('electron') as string;
  const env = { ...process.env, AIW_USER_DATA: userData, AIW_E2E: '1' } as Record<string, string>;
  delete env.NODE_OPTIONS;
  const second = spawn(electronBin, [join(APP_DIR, 'out/main/index.js'), ...(process.platform === 'linux' ? ['--no-sandbox'] : [])], { env });
  const code = await Promise.race([
    new Promise<number | null>((r) => second.on('exit', (c) => r(c))),
    new Promise<string>((r) => setTimeout(() => r('still running'), 15_000)),
  ]);
  if (code === 'still running') second.kill();
  expect(code).toBe(0);
  expect(await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().length)).toBe(1);
  await app.close();
});
