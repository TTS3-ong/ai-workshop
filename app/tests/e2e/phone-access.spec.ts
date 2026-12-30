import { expect, test } from '@playwright/test';
import { request } from 'node:https';
import { fromMenu, openWorkshop } from './launch';

/** Settings, Phone access: the switch, the code, and what a paired phone changes on the computer. */

function call(port: number, method: string, path: string, token?: string, body?: unknown) {
  return new Promise<{ status: number; data: any }>((resolve, reject) => {
    const req = request({
      host: '127.0.0.1', port, method, path, rejectUnauthorized: false, agent: false,
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    }, (res) => {
      let text = '';
      res.on('data', (d) => (text += d));
      res.on('end', () => resolve({ status: res.statusCode!, data: JSON.parse(text) }));
    });
    req.on('error', reject);
    req.end(body ? JSON.stringify(body) : undefined);
  });
}

test('a phone is paired in Settings, controls a run, and is unpaired', async () => {
  const { app, workshop: w, close } = await openWorkshop();
  await w.evaluate(async () => {
    const aiw = (window as any).aiw;
    const r = await aiw.engineRequest('POST', '/runs', {
      name: 'Alice GPT', source: 'alice', tokenizer: { kind: 'char' }, model: { n_layer: 1, n_head: 1, n_embd: 16, block_size: 16 },
      train: { max_steps: 1_000_000, batch_size: 4, eval_every: 50, eval_batches: 1, sample_every: 1000, sample_tokens: 20, checkpoint_every: 1000 },
    });
    await aiw.engineRequest('POST', `/runs/${r.data.id}/start`);
  });
  await fromMenu(w, 'Settings');
  const access = w.getByRole('checkbox', { name: 'Watch and control runs with the phone app, in the same Wi-Fi' });
  await expect(access).not.toBeChecked();
  await access.click(); // the box changes once access really is on
  await expect(access).toBeChecked();
  await expect(w.getByRole('img', { name: 'QR code to pair a phone' })).toBeVisible();
  if (process.env.AIW_SCREENS) await w.screenshot({ path: `${process.env.AIW_SCREENS}/settings.png` });

  const { p, c } = JSON.parse(await app.evaluate(() => (globalThis as any).__aiwTest.phoneCode));
  const { token } = (await call(p, 'POST', '/pair', undefined, { code: c, name: 'Pixel 9' })).data;
  await expect(w.getByRole('list', { name: 'Paired phones' })).toContainText('Pixel 9');
  await expect(w.getByRole('img', { name: 'QR code to pair a phone' })).toHaveCount(0);
  await w.getByRole('button', { name: 'Cancel' }).click();

  // The computer follows what the phone does, in the run view and in the list.
  await w.getByRole('button', { name: /Projects/ }).click();
  const runs = w.getByRole('table', { name: 'Runs' });
  await expect(runs).toContainText('Training');
  const [run] = (await call(p, 'GET', '/runs', token)).data;
  await runs.getByRole('button', { name: 'Open' }).click();
  expect((await call(p, 'POST', `/runs/${run.id}/stop`, token)).status).toBe(200);
  await expect(w.locator('.run-head .run-status')).toHaveText('Paused', { timeout: 30_000 });
  expect((await call(p, 'POST', `/runs/${run.id}/finish`, token)).status).toBe(200);
  await expect(w.locator('.run-head .run-status')).toHaveText('Finished');
  expect((await call(p, 'POST', `/runs/${run.id}/delete`, token)).status).toBe(200);
  await expect(w.locator('.run-head')).toHaveCount(0);

  await fromMenu(w, 'Settings');
  await w.getByRole('button', { name: 'Unpair Pixel 9' }).click();
  await expect(w.getByRole('list', { name: 'Paired phones' })).toHaveCount(0);
  expect((await call(p, 'GET', '/runs', token)).status).toBe(401);
  await access.click();
  await expect(access).not.toBeChecked();
  await expect(call(p, 'GET', '/runs', token)).rejects.toThrow();
  await close();
});
