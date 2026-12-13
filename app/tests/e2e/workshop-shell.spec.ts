import { expect, test } from '@playwright/test';
import { ENGINE_PYTHON, launchApp } from './launch';

test('the workshop shows the guided path and locks steps until they are ready', async () => {
  const { app, launcher } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await expect(launcher.getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });
  const opened = app.waitForEvent('window');
  await launcher.getByRole('button', { name: '▶ Start Workshop' }).click();
  const w = await opened;

  const nav = w.getByRole('navigation', { name: 'Steps' });
  const steps = ['Data', 'Tokenizer', 'Model', 'Training', 'Generate', 'Chat fine-tuning', 'Chat'];
  for (const [i, name] of steps.entries()) {
    await expect(nav.getByRole('button', { name: new RegExp(`^${i + 1} ${name}( |$)`) })).toBeVisible();
  }
  await expect(nav.getByRole('button', { name: /^Runs/ })).toBeVisible();
  const mark = (n: string) => nav.getByRole('listitem').filter({ hasText: n }).first().locator('.mark');
  await expect(mark('Data')).toHaveText('[-]');
  await expect(mark('Tokenizer')).toHaveText('[ ]');
  await expect(w.getByRole('heading', { level: 1, name: 'ai workshop' })).toBeVisible();
  const color = (n: string) =>
    nav.getByRole('listitem').filter({ hasText: n }).first().locator('.title').evaluate((e) => getComputedStyle(e).color);
  expect(await color('Tokenizer')).toBe('rgb(94, 94, 94)'); // locked: --dim
  expect(await color('Data')).toBe('rgb(242, 242, 242)'); // current: --text
  expect(await nav.evaluate((e) => e.scrollWidth <= e.clientWidth)).toBe(true);
  await expect(nav.getByRole('button', { name: /^Runs/ }).locator('.mark')).toHaveText('[ ]');
  await expect(w.getByRole('heading', { level: 2, name: 'Data' })).toBeVisible();
  await expect(nav.getByRole('button', { name: /^2 Tokenizer/ })).toBeDisabled();
  await expect(nav.getByText('Choose your data first.')).toBeVisible();
  await expect(nav.getByRole('button', { name: /^6 Chat fine-tuning/ })).toBeEnabled();
  await expect(nav.getByRole('button', { name: /^7 Chat\b/ })).toBeDisabled();
  await expect(nav.getByText('Train or fine-tune a model first.')).toBeVisible();

  const pid = await app.evaluate(() => (globalThis as any).__aiwTest.enginePid());
  process.kill(pid);
  await expect(w.getByText('The engine is not running.')).toBeVisible({ timeout: 10_000 });
  await w.getByRole('button', { name: 'Show launcher' }).click();
  await expect
    .poll(() => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find((x) => x.webContents.getURL().includes('#/launcher'))?.isVisible()))
    .toBe(true);
  await app.close();
});
