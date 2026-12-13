import { expect, test } from '@playwright/test';
import { spawnSync } from 'node:child_process';
import { createReadStream, existsSync, mkdtempSync, readdirSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { ENGINE_PYTHON, openWorkshop, REPO_ROOT } from './launch';

test.setTimeout(300_000);

// The test machine pretends to have 64 GB, so SmolLM2 135M's card is usable.
const ENV = { AIW_TEST_RAM_BYTES: String(64 * 1024 ** 3) };
// A 10 GB machine: SmolLM2 135M doesn't fit at batch 4, but does at batch 1.
const LAPTOP = { AIW_TEST_RAM_BYTES: String(10 * 1024 ** 3) };

/** A tiny random model laid out like the real download URLs: <dir>/HuggingFaceTB/SmolLM2-135M/resolve/main/<file>. */
function tinyModelFolder(): string {
  const dir = mkdtempSync(join(tmpdir(), 'aiw-open-'));
  const r = spawnSync(ENGINE_PYTHON, [join(REPO_ROOT, 'engine', 'tests', 'tiny_open_model.py'), join(dir, 'HuggingFaceTB/SmolLM2-135M/resolve/main')]);
  if (r.status !== 0) throw new Error(`tiny model failed: ${r.stderr}`);
  return dir;
}

/** Serves `dir`. With stall, model.safetensors stops after half of its bytes and never finishes. */
function serve(dir: string, stall: boolean): Promise<{ base: string; close: () => void }> {
  const srv = createServer((q, res) => {
    const file = join(dir, decodeURIComponent((q.url ?? '/').split('?')[0]));
    if (!file.startsWith(dir) || !existsSync(file)) return void res.writeHead(404).end();
    const size = statSync(file).size;
    res.writeHead(200, { 'Content-Length': String(size) });
    if (stall && file.endsWith('model.safetensors')) createReadStream(file, { end: Math.floor(size / 2) }).pipe(res, { end: false });
    else createReadStream(file).pipe(res);
  });
  return new Promise((r) => srv.listen(0, '127.0.0.1', () => r({
    base: `http://127.0.0.1:${(srv.address() as AddressInfo).port}`,
    close: () => (srv.closeAllConnections(), srv.close()),
  })));
}

async function openTrack(w: import('@playwright/test').Page) {
  await w.getByRole('navigation', { name: 'Steps' }).getByRole('button', { name: /^6 Chat fine-tuning/ }).click();
  await w.getByRole('radio', { name: 'An open model' }).click();
}

test('download an open model and fine-tune it at the batch size that fits', async () => {
  const s = await serve(tinyModelFolder(), false);
  const { app, workshop: w, close } = await openWorkshop(LAPTOP);
  await app.evaluate((_e, url) => ((globalThis as any).__aiwTest.openModelBaseUrl = url), s.base);
  await openTrack(w);
  const card = w.getByRole('article', { name: 'SmolLM2 135M' });
  await card.getByRole('button', { name: 'Download (~270 MB)' }).click({ timeout: 30_000 });
  await card.getByRole('button', { name: 'Use SmolLM2 135M' }).click({ timeout: 60_000 });
  await expect(w.getByLabel('Name')).toHaveValue('SmolLM2 135M (chat)');
  await expect(w.getByLabel('Batch size')).toHaveValue('1');
  await expect(w.getByRole('region', { name: 'Conversation preview' }).locator('mark').first()).toBeVisible({ timeout: 30_000 });
  await w.getByLabel('Fine-tuning steps').fill('20');
  await expect(w.getByText('This is a big model: close everything else before you start.')).toBeVisible();
  await w.getByRole('button', { name: 'Start fine-tuning' }).click();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 120_000 });
  s.close();
  await close();
});

test('a cut-off model download can be cancelled and leaves no partial file', async () => {
  const s = await serve(tinyModelFolder(), true);
  const { app, workshop: w, userData, close } = await openWorkshop(ENV);
  await app.evaluate((_e, url) => ((globalThis as any).__aiwTest.openModelBaseUrl = url), s.base);
  await openTrack(w);
  const card = w.getByRole('article', { name: 'SmolLM2 135M' });
  await card.getByRole('button', { name: 'Download (~270 MB)' }).click({ timeout: 30_000 });
  await expect(card.getByRole('progressbar')).toBeVisible();
  const folder = join(userData, 'data', 'workshop', 'models', 'smollm2-135m');
  await expect.poll(() => existsSync(join(folder, 'model.safetensors.part')), { timeout: 30_000 }).toBe(true);
  await card.getByRole('button', { name: 'Cancel' }).click();
  await expect(card.getByRole('button', { name: 'Download (~270 MB)' })).toBeVisible({ timeout: 30_000 });
  expect(readdirSync(folder).filter((f) => f.endsWith('.part'))).toEqual([]);
  expect(existsSync(join(folder, 'model.safetensors'))).toBe(false);
  s.close();
  await close();
});
