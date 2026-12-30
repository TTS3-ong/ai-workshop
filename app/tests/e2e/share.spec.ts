import { expect, test, type ElectronApplication, type Page } from '@playwright/test';
import { existsSync, mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { openWorkshop } from './launch';

test.setTimeout(240_000);

async function trainedRun(w: Page, name: string): Promise<void> {
  await w.evaluate(async (name) => {
    const aiw = (window as unknown as { aiw: { engineRequest: (m: string, p: string, b?: unknown) => Promise<{ status: number; data: any }> } }).aiw;
    const r = await aiw.engineRequest('POST', '/runs', {
      name,
      source: 'shakespeare',
      tokenizer: { kind: 'char' },
      preset: 'tiny',
      train: { max_steps: 20, eval_every: 10, sample_every: 10, checkpoint_every: 50 },
    });
    await aiw.engineRequest('POST', `/runs/${r.data.id}/start`);
    for (let i = 0; i < 600; i++) {
      if ((await aiw.engineRequest('GET', `/runs/${r.data.id}`)).data.status === 'finished') return;
      await new Promise((res) => setTimeout(res, 200));
    }
    throw new Error('run did not finish');
  }, name);
}

const choose = (app: ElectronApplication, path: string) =>
  app.evaluate((_e, p) => ((globalThis as any).__aiwTest.nextChosenPath = p), path);

test('a run is exported, imported again as a copy, and saved for Hugging Face and LM Studio', async () => {
  const { app, workshop: w, close } = await openWorkshop();
  const dir = mkdtempSync(join(tmpdir(), 'aiw-share-'));
  await trainedRun(w, 'Shared bard');
  await w.getByRole('button', { name: /^Projects/ }).click();
  const rows = w.getByRole('table', { name: 'Models' }).getByRole('row').filter({ hasText: 'Shared bard' });
  await expect(rows).toHaveCount(1, { timeout: 10_000 });

  await choose(app, join(dir, 'bard.aiw'));
  await w.getByRole('button', { name: 'Export Shared bard', exact: true }).click();
  await expect(w.getByRole('status')).toContainText('Saved Shared bard to', { timeout: 60_000 });
  expect(existsSync(join(dir, 'bard.aiw'))).toBe(true);

  await choose(app, join(dir, 'bard.aiw'));
  await w.getByRole('button', { name: 'Import a model' }).click();
  await expect(w.getByRole('status')).toContainText('Imported Shared bard.', { timeout: 60_000 });
  await expect(rows).toHaveCount(2);

  await choose(app, join(dir, 'hf'));
  await w.getByRole('button', { name: 'Export Shared bard for Hugging Face' }).first().click();
  await expect(w.getByRole('status')).toContainText('Saved Shared bard for Hugging Face', { timeout: 120_000 });
  expect(existsSync(join(dir, 'hf', 'config.json'))).toBe(true);
  expect(existsSync(join(dir, 'hf', 'tokenizer.json'))).toBe(true);

  await choose(app, join(dir, 'bard.gguf'));
  await w.getByRole('button', { name: 'Export Shared bard for LM Studio' }).first().click();
  await expect(w.getByRole('status')).toContainText('Saved Shared bard for LM Studio', { timeout: 60_000 });
  expect(readFileSync(join(dir, 'bard.gguf')).subarray(0, 4).toString()).toBe('GGUF');
  await close();
});
