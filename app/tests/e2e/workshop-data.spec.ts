import { expect, test } from '@playwright/test';
import { existsSync, mkdtempSync, readdirSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { openWorkshop } from './launch';

function serve(stall: boolean): Promise<{ url: string; close: () => void }> {
  const body = Buffer.from('Once upon a time there was a tiny robot.\n'.repeat(50_000));
  const srv = createServer((_q, res) => {
    res.writeHead(200, { 'Content-Length': String(body.length) });
    if (stall) res.write(body.subarray(0, 100_000));
    else res.end(body);
  });
  return new Promise((r) =>
    srv.listen(0, '127.0.0.1', () =>
      r({ url: `http://127.0.0.1:${(srv.address() as AddressInfo).port}/s.txt`, close: () => (srv.closeAllConnections(), srv.close()) }),
    ),
  );
}

test('a built-in dataset can be previewed, cleaned and taken to the next step', async () => {
  const { workshop: w, close } = await openWorkshop();
  await w.getByRole('radio', { name: /Tiny Shakespeare/ }).click();
  const preview = w.getByLabel('Preview');
  await expect(preview).toContainText('First Citizen', { timeout: 30_000 });
  await w.getByLabel('Lowercase everything').check();
  await expect(preview).toContainText('first citizen');
  await w.getByRole('button', { name: 'Next: Tokenizer' }).click();
  await expect(w.getByRole('heading', { level: 2, name: 'Tokenizer' })).toBeVisible();
  await close();
});

test('own text: a good file previews; non-UTF-8 and empty files are refused', async () => {
  const { app, workshop: w, close } = await openWorkshop();
  const dir = mkdtempSync(join(tmpdir(), 'aiw-own-'));
  const good = join(dir, 'mine.txt');
  writeFileSync(good, 'My own little corpus of words.\n'.repeat(500));
  const latin = join(dir, 'latin.txt');
  writeFileSync(latin, Buffer.from('caf\xe9 '.repeat(100), 'latin1'));
  const empty = join(dir, 'empty.txt');
  writeFileSync(empty, '');
  const choose = async (p: string) => {
    await app.evaluate((_e, path) => ((globalThis as any).__aiwTest.nextChosenPath = path), p);
    await w.getByRole('button', { name: 'Choose a text file…' }).click();
  };

  await choose(good);
  await expect(w.getByLabel('Preview')).toContainText('My own little corpus', { timeout: 30_000 });
  await expect(w.getByRole('button', { name: 'Next: Tokenizer' })).toBeEnabled();
  await choose(latin);
  await expect(w.getByText(/not valid UTF-8/)).toBeVisible();
  await expect(w.getByRole('button', { name: 'Next: Tokenizer' })).toBeDisabled();
  await choose(empty);
  await expect(w.getByText(/is empty/)).toBeVisible();
  await expect(w.getByRole('button', { name: 'Next: Tokenizer' })).toBeDisabled();
  await close();
});

test('a larger dataset can be downloaded and used', async () => {
  const s = await serve(false);
  const { app, workshop: w, close } = await openWorkshop();
  await app.evaluate((_e, url) => ((globalThis as any).__aiwTest.datasetUrls = { tinystories: url }), s.url);
  await w.getByRole('button', { name: 'Download (~22 MB)' }).click();
  await w.getByRole('radio', { name: /TinyStories \(sample\)/ }).click({ timeout: 30_000 });
  await expect(w.getByLabel('Preview')).toContainText('Once upon a time', { timeout: 30_000 });
  s.close();
  await close();
});

test('a cancelled download leaves nothing behind', async () => {
  const s = await serve(true);
  const { app, workshop: w, userData, close } = await openWorkshop();
  await app.evaluate((_e, url) => ((globalThis as any).__aiwTest.datasetUrls = { tinystories: url }), s.url);
  await w.getByRole('button', { name: 'Download (~22 MB)' }).click();
  await expect(w.getByRole('progressbar')).toBeVisible();
  await w.getByRole('button', { name: 'Cancel' }).click();
  await expect(w.getByRole('button', { name: 'Download (~22 MB)' })).toBeVisible();
  await expect(w.getByRole('radio', { name: /TinyStories/ })).toHaveCount(0);
  const folder = join(userData, 'data', 'workshop', 'datasets');
  expect(existsSync(folder) ? readdirSync(folder) : []).toEqual([]);
  s.close();
  await close();
});
