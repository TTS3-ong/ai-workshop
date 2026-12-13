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
  await expect(w.getByText(/^Close other programs before you start/)).toBeVisible();
  await expect(w.getByText('This is a big model: close everything else before you start.')).toHaveCount(0);
  await start(w, 60);
  await expect(progress(w)).toContainText('Step 60 of 60', { timeout: 120_000 });
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 120_000 });
  await expect(w.getByRole('list', { name: 'Watch it learn' }).getByRole('listitem').first()).toBeVisible();
  expect(await validationPath(w).getAttribute('d')).not.toBe('');
  // The lines draw themselves in, and always end fully drawn.
  const offsets = () => w.locator('.loss-chart path.series').evaluateAll((els) => els.map((e) => getComputedStyle(e).strokeDashoffset));
  await expect.poll(offsets).not.toHaveLength(0);
  await expect.poll(async () => (await offsets()).every((o) => o === '0px')).toBe(true);
  await w.getByRole('button', { name: 'New run' }).click();
  await expect(w.getByRole('button', { name: 'Start training' })).toBeVisible();
  await close();
});

test('pause, resume and end a run', async () => {
  const { workshop: w, close } = await openWorkshop();
  await toTraining(w);
  await start(w, 100000);
  await expect(w.getByText('Training…', { exact: true })).toBeVisible({ timeout: 60_000 });
  await expect(w.locator('svg.neuron-anim.running')).toBeVisible();
  await w.getByRole('button', { name: 'Pause' }).click();
  await expect(w.getByText('Paused', { exact: true })).toBeVisible({ timeout: 60_000 });
  await expect(w.locator('svg.neuron-anim.paused')).toBeVisible();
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

type Aiw = { engineRequest: (m: string, p: string, b?: unknown) => Promise<{ status: number; data: any }> };

test('a start retried after an error uses the edited settings', async () => {
  const { workshop: w, close } = await openWorkshop();
  await toTraining(w);
  // Another run is training, started outside this form.
  const other = await w.evaluate(async () => {
    const aiw = (window as unknown as { aiw: Aiw }).aiw;
    const r = await aiw.engineRequest('POST', '/runs', {
      name: 'Background', source: 'shakespeare', tokenizer: { kind: 'char' }, preset: 'tiny', train: { max_steps: 100000 },
    });
    await aiw.engineRequest('POST', `/runs/${r.data.id}/start`);
    return r.data.id as string;
  });
  await start(w, 60);
  await expect(w.getByRole('alert')).toContainText('Another run is already training', { timeout: 30_000 });
  await w.evaluate(async (id) => {
    const aiw = (window as unknown as { aiw: Aiw }).aiw;
    await aiw.engineRequest('POST', `/runs/${id}/stop`);
    for (;;) {
      const d = await aiw.engineRequest('GET', `/runs/${id}`);
      if (d.data.status === 'paused') break;
      await new Promise((r) => setTimeout(r, 200));
    }
    for (let i = 0; i < 50; i++) {
      if ((await aiw.engineRequest('POST', `/runs/${id}/finish`)).status === 200) return;
      await new Promise((r) => setTimeout(r, 200));
    }
  }, other);
  await start(w, 70);
  await expect(progress(w)).toContainText('of 70', { timeout: 60_000 });
  await close();
});

test('after an engine crash and restart the run shows as paused and can resume', async () => {
  const { app, launcher, workshop: w, close } = await openWorkshop();
  await toTraining(w);
  await start(w, 100000);
  await expect(w.getByText('Training…', { exact: true })).toBeVisible({ timeout: 60_000 });
  await w.getByRole('button', { name: 'Pause' }).click();
  const pid = await app.evaluate(() => (globalThis as any).__aiwTest.enginePid());
  process.kill(pid);
  await expect(w.getByText('The engine is not running.')).toBeVisible({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Show launcher' }).click();
  await launcher.getByRole('button', { name: 'Restart engine' }).click();
  await expect(w.getByText('The engine is not running.')).toBeHidden({ timeout: 60_000 });
  await expect(w.getByText('Paused', { exact: true })).toBeVisible({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Resume' }).click();
  await expect(w.getByText('Training…', { exact: true })).toBeVisible({ timeout: 60_000 });
  await expect.poll(() => stepNow(w), { timeout: 60_000 }).toBeGreaterThan(0);
  await w.getByRole('button', { name: 'End training' }).click();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 60_000 });
  await close();
});
