import { expect, test, type Page } from '@playwright/test';
import { openWorkshop } from './launch';

test.setTimeout(240_000);

async function toTraining(w: Page) {
  await w.getByRole('radio', { name: /Tiny Shakespeare/ }).click();
  await w.getByLabel('Preview').waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Tokenizer' }).click();
  await w.getByRole('list', { name: 'Tokens' }).waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Model' }).click();
  await w.getByRole('button', { name: 'Use Tiny' }).click({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Training' }).click();
  await w.getByRole('heading', { level: 2, name: 'Training' }).waitFor();
}

async function start(w: Page, steps: number) {
  await w.getByLabel('Training steps').fill(String(steps));
  await w.getByRole('button', { name: 'Start training' }).click();
}

const progress = (w: Page) => w.getByLabel('Training progress');
const validationPath = (w: Page) => w.locator('svg path').filter({ has: w.locator('title', { hasText: 'Validation loss' }) });

async function stepNow(w: Page): Promise<number> {
  const t = (await progress(w).textContent()) ?? '';
  return Number(/Step ([\d,]+) of/.exec(t)?.[1].replace(/,/g, '') ?? NaN);
}

test('a short run trains live to the end', async () => {
  const { workshop: w, close } = await openWorkshop();
  await toTraining(w);
  await start(w, 60);
  await expect(progress(w)).toContainText('Step 60 of 60', { timeout: 120_000 });
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 120_000 });
  await expect(w.getByRole('list', { name: 'Watch it learn' }).getByRole('listitem').first()).toBeVisible();
  expect(await validationPath(w).getAttribute('d')).not.toBe('');
  await close();
});

test('pause, resume and end a run', async () => {
  const { workshop: w, close } = await openWorkshop();
  await toTraining(w);
  await start(w, 100000);
  await expect(w.getByText('Training…', { exact: true })).toBeVisible({ timeout: 60_000 });
  await w.getByRole('button', { name: 'Pause' }).click();
  await expect(w.getByText('Paused', { exact: true })).toBeVisible({ timeout: 60_000 });
  await w.getByRole('button', { name: 'Resume' }).click();
  await expect(w.getByText('Training…', { exact: true })).toBeVisible({ timeout: 60_000 });
  await w.getByRole('button', { name: 'End training' }).click();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 60_000 });
  await close();
});

test('closing and reopening the Workshop reattaches to the running run', async () => {
  const started = await openWorkshop();
  const w = started.workshop;
  await toTraining(w);
  await start(w, 100000);
  await expect.poll(() => stepNow(w), { timeout: 60_000 }).toBeGreaterThan(0);
  await expect.poll(async () => (await validationPath(w).getAttribute('d'))?.length ?? 0, { timeout: 60_000 }).toBeGreaterThan(0);

  await w.close();
  const reopened = started.app.waitForEvent('window');
  await started.launcher.getByRole('button', { name: '▶ Start Workshop' }).click();
  const w2 = await reopened;
  await w2.getByRole('navigation', { name: 'Steps' }).getByRole('button', { name: /^4 Training/ }).click({ timeout: 30_000 });
  expect((await validationPath(w2).getAttribute('d', { timeout: 30_000 })) ?? '').not.toBe('');
  const first = await stepNow(w2);
  await expect.poll(() => stepNow(w2), { timeout: 60_000 }).toBeGreaterThan(first);
  await w2.getByRole('button', { name: 'End training' }).click();
  await expect(w2.getByText('Finished', { exact: true })).toBeVisible({ timeout: 60_000 });
  await started.close();
});

test('a second run cannot start while one trains', async () => {
  const { workshop: w, close } = await openWorkshop();
  await toTraining(w);
  await start(w, 100000);
  await expect(w.getByText('Training…', { exact: true })).toBeVisible({ timeout: 60_000 });
  await w.getByRole('navigation', { name: 'Steps' }).getByRole('button', { name: /^3 Model/ }).click();
  await w.getByRole('button', { name: 'Use Tiny' }).click({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Training' }).click();
  await start(w, 60);
  await expect(w.getByRole('alert')).toContainText('Another run is already training', { timeout: 30_000 });
  await close();
});
