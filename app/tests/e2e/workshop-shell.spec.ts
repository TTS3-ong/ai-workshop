import { expect, test } from '@playwright/test';
import { ENGINE_PYTHON, launchApp, workshopShown } from './launch';

test('the workshop shows the guided path and locks steps until they are ready', async () => {
  const { app, launcher: w } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await workshopShown(w);

  const nav = w.getByRole('navigation', { name: 'Steps' });
  const steps = ['Data', 'Tokenizer', 'Model', 'Training', 'Generate', 'Chat fine-tuning', 'Chat'];
  for (const [i, name] of steps.entries()) {
    await expect(nav.getByRole('button', { name: new RegExp(`^${i + 1} ${name}( |$)`) })).toBeVisible();
  }
  await expect(nav.getByRole('button', { name: /^Projects/ })).toBeVisible();
  // The yellow pointer stands at the current step only.
  const pointer = (n: string) =>
    nav.getByRole('listitem').filter({ hasText: n }).first().evaluate((e) => getComputedStyle(e, '::after').backgroundColor);
  await expect(nav.getByRole('button', { name: /^1 Data/ })).toHaveAttribute('aria-current', 'step');
  expect(await pointer('Data')).toBe('rgb(255, 213, 74)');
  expect(await pointer('Tokenizer')).not.toBe('rgb(255, 213, 74)');
  await expect(w.getByRole('heading', { level: 1, name: 'ai workshop' })).toBeVisible();
  const color = (n: string) =>
    nav.getByRole('listitem').filter({ hasText: n }).first().locator('.title').evaluate((e) => getComputedStyle(e).color);
  expect(await color('Tokenizer')).toBe('rgb(123, 154, 144)'); // locked: --dim
  expect(await color('Data')).toBe('rgb(238, 244, 238)'); // current: --text
  expect(await nav.evaluate((e) => e.scrollWidth <= e.clientWidth)).toBe(true);
  await expect(w.getByRole('heading', { level: 2, name: 'Data' })).toBeVisible();
  await expect(nav.getByRole('button', { name: /^2 Tokenizer/ })).toBeDisabled();
  await expect(nav.getByText('Choose your data first.')).toBeVisible();
  await expect(nav.getByRole('button', { name: /^6 Chat fine-tuning/ })).toBeEnabled();
  await expect(nav.getByRole('button', { name: /^7 Chat\b/ })).toBeDisabled();
  await expect(nav.getByText('Train or fine-tune a model first.')).toBeVisible();

  const pid = await app.evaluate(() => (globalThis as any).__aiwTest.enginePid());
  process.kill(pid);
  await expect(w.getByText('The engine stopped unexpectedly.')).toBeVisible({ timeout: 10_000 });
  await expect(w.getByRole('button', { name: 'Restart engine' })).toBeVisible();
  await app.close();
});

test('a step shows only what to do; the explanation opens on request and Next stays at the bottom', async () => {
  const { app, launcher: w } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await workshopShown(w);
  const step = w.getByRole('region', { name: 'Data' });
  await expect(step.getByRole('complementary', { name: 'Learn' })).toHaveCount(0);
  const toggle = step.getByRole('button', { name: "What's happening here?" });
  await expect(toggle).toHaveAttribute('aria-expanded', 'false');
  await toggle.click();
  await expect(step.getByRole('complementary', { name: 'Learn' })).toBeVisible();
  await step.getByRole('button', { name: 'Hide the explanation' }).click();
  await expect(step.getByRole('complementary', { name: 'Learn' })).toHaveCount(0);

  // The Next button sits in the bar at the bottom of the window, wherever the step's content ends.
  const next = w.getByRole('button', { name: 'Next: Tokenizer' });
  const bar = w.locator('.next-bar');
  await expect(bar.getByRole('button', { name: 'Next: Tokenizer' })).toBeVisible();
  const box = await next.boundingBox();
  const height = await w.evaluate(() => window.innerHeight);
  expect(box!.y + box!.height).toBeGreaterThan(height - 60);
  await app.close();
});
