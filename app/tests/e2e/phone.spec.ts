import { expect, test, type Page } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import { request } from 'node:https';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { extname, join } from 'node:path';
import { EngineProcess } from '../../src/main/engine';
import { createPhoneAccess, type PhoneAccess } from '../../src/main/phone-access';
import { APP_DIR, ENGINE_PYTHON } from './launch';

/** The phone app's page in a phone-sized browser, with the real bridge and engine. This file plays the Kotlin part. */

let built: string;
const TYPES: Record<string, string> = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2' };

// Not Electron: a phone's browser. Installed Chrome, or the one CHROMIUM_PATH names (as in scripts/make-icon.mjs).
const chromium = process.env.CHROMIUM_PATH;
test.use({
  viewport: { width: 390, height: 844 }, hasTouch: true,
  channel: chromium ? undefined : 'chrome', launchOptions: chromium ? { executablePath: chromium } : {},
});

let site: Server;
let engine: EngineProcess;
let phones: PhoneAccess;
let token: string | null;
let reachable: boolean;
const subs = new Map<number, () => void>();

test.beforeAll(async () => {
  // Bypassing the lock is safe: every worker builds into its own folder.
  built = mkdtempSync(join(tmpdir(), 'aiw-phone-page-'));
  execFileSync(process.execPath, ['node_modules/vite/bin/vite.js', 'build', '--config', 'vite.phone.config.ts', '--outDir', built, '--bypass-lock'], { cwd: APP_DIR });
  site = createServer((req, res) => {
    const file = join(built, req.url === '/' ? 'index.html' : req.url!);
    if (!existsSync(file)) return void res.writeHead(404).end(); // the browser asks for a favicon
    res.setHeader('Content-Type', TYPES[extname(file)] ?? 'application/octet-stream');
    res.end(readFileSync(file));
  }).listen(0, '127.0.0.1');
});
test.afterAll(() => void site.close());

test.beforeEach(async () => {
  const dir = mkdtempSync(join(tmpdir(), 'aiw-phone-e2e-'));
  token = null;
  reachable = true;
  let next = 1;
  engine = new EngineProcess({ python: ENGINE_PYTHON, dataDir: join(dir, 'data'), gpuMemoryPercent: 90, cpuThreads: null });
  phones = createPhoneAccess({
    file: join(dir, 'phone.json'), port: 0, computerName: 'Desk',
    request: (method, path) => engine.request(method, path),
    subscribe: (runId, send) => (subs.set(next, engine.subscribe(runId, send)), next++),
    unsubscribe: (id) => (subs.get(id)?.(), void subs.delete(id)),
    changed: () => {}, broadcast: () => {},
  });
  engine.onStateChange((s) => s.status !== 'ready' && phones.engineDown());
  await engine.start();
  await phones.setEnabled(true);
});
test.afterEach(async () => {
  await phones.close();
  await engine.stop();
});

function call(method: string, path: string, body?: unknown) {
  return new Promise<import('node:http').IncomingMessage>((resolve, reject) => {
    if (!reachable) return reject(new Error('unreachable'));
    const req = request({
      host: '127.0.0.1', port: phones.port(), method, path, rejectUnauthorized: false, agent: false,
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    }, resolve);
    req.on('error', reject);
    req.end(body ? JSON.stringify(body) : undefined);
  });
}

async function textOf(res: AsyncIterable<unknown>) {
  let text = '';
  for await (const chunk of res) text += chunk;
  return text;
}

async function openPhone(page: Page) {
  const tell = (m: unknown) => page.evaluate((x) => (window as any).aiwNative(x), m).catch(() => {});
  const open = new Map<number, { destroy(): void }>();
  await page.exposeFunction('kotlin', async (what: string, id: number, a: string, b: string) => {
    if (what === 'scan') {
      const { c } = JSON.parse((await phones.newCode())!);
      token = JSON.parse(await textOf(await call('POST', '/pair', { code: c, name: 'Test phone' }))).token;
      await tell({ type: 'paired', computer: 'Desk' });
    } else if (what === 'request') {
      try {
        const res = await call(a, b);
        await tell({ type: 'answer', id, status: res.statusCode, body: await textOf(res) });
      } catch {
        await tell({ type: 'answer', id, status: 0, body: '' });
      }
    } else if (what === 'unsubscribe') {
      open.get(id)?.destroy();
    } else {
      try {
        const res = await call('GET', `/runs/${a}/events`);
        if (res.statusCode !== 200) throw new Error('refused');
        open.set(id, res);
        let rest = '';
        res.on('data', (d) => {
          const lines = (rest + d).split('\n');
          rest = lines.pop()!;
          for (const line of lines) void tell({ type: 'events', id, events: JSON.parse(line) });
        });
        res.on('error', () => {});
        res.on('close', () => void tell({ type: 'closed', id }));
      } catch {
        await tell({ type: 'closed', id });
      }
    }
  });
  await page.addInitScript(() => {
    const k = (window as any).kotlin;
    (window as any).AiwNative = {
      info: () => '{"computer":null}',
      scan: () => void k('scan', 0),
      request: (id: number, method: string, path: string) => void k('request', id, method, path),
      subscribe: (id: number, run: string) => void k('subscribe', id, run),
      unsubscribe: (id: number) => void k('unsubscribe', id),
    };
  });
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(`http://127.0.0.1:${(site.address() as AddressInfo).port}/`);
  return errors;
}

async function newRun(name: string, maxSteps: number) {
  const r = await engine.request<{ id: string }>('POST', '/runs', {
    name, source: 'alice', tokenizer: { kind: 'char' }, model: { n_layer: 1, n_head: 1, n_embd: 16, block_size: 16 },
    train: { max_steps: maxSteps, batch_size: 4, eval_every: 50, eval_batches: 1, sample_every: 200, sample_tokens: 20, checkpoint_every: 200 },
  });
  expect(r.status).toBe(200);
  return r.data.id;
}
const statusOf = async (id: string) => (await engine.request<{ status: string }>('GET', `/runs/${id}`)).data.status;
const pair = (page: Page) => page.getByRole('button', { name: 'Scan the code' }).click();
const shot = (page: Page, name: string) =>
  process.env.AIW_SCREENS ? page.screenshot({ path: join(process.env.AIW_SCREENS, `${name}.png`), fullPage: true }) : null;

test('pair, start, watch, pause, resume, end and delete a run', async ({ page }) => {
  const id = await newRun('Alice GPT', 1_000_000);
  await newRun('Other GPT', 100);
  const errors = await openPhone(page);
  await expect(page.getByRole('heading', { name: 'Watch your training from your phone' })).toBeVisible();
  await shot(page, 'pair');
  await pair(page);

  const row = page.getByRole('button', { name: /^Alice GPT/ });
  await expect(row).toContainText('Not started');
  await expect(page.getByRole('region', { name: 'Other GPT' })).toBeVisible();
  await row.click();
  await page.getByRole('button', { name: 'Start training' }).click();
  await expect(page.getByText('Training…')).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText(/^Step [1-9]/).first()).toBeVisible();
  await expect(page.getByRole('list', { name: 'Watch it learn' }).getByRole('listitem').first()).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole('button', { name: 'Delete run' })).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await shot(page, 'run');

  await page.getByRole('button', { name: 'All runs' }).click();
  await expect(row).toContainText('Training');
  await shot(page, 'runs');
  await row.click();

  await page.getByRole('button', { name: 'Pause' }).click();
  await expect(page.getByRole('button', { name: 'Resume' })).toBeVisible({ timeout: 30_000 });
  expect(await statusOf(id)).toBe('paused');
  await page.getByRole('button', { name: 'Resume' }).click();
  await expect(page.getByRole('button', { name: 'Pause' })).toBeEnabled({ timeout: 30_000 });
  await page.getByRole('button', { name: 'End training' }).click();
  await expect(page.locator('.run-head .run-status')).toHaveText('Finished', { timeout: 30_000 });
  expect(await statusOf(id)).toBe('finished');

  await page.getByRole('button', { name: 'Delete run' }).click();
  await page.getByRole('button', { name: 'Cancel' }).click();
  expect(await statusOf(id)).toBe('finished');
  await page.getByRole('button', { name: 'Delete run' }).click();
  await shot(page, 'delete');
  await page.getByRole('button', { name: 'Delete for good' }).click();
  await expect(page.getByRole('region', { name: 'Other GPT' })).toBeVisible();
  await expect(row).toHaveCount(0);
  expect((await engine.request('GET', `/runs/${id}`)).status).toBe(404);
  expect(errors).toEqual([]);
});

test('an open run says when the computer is gone, and goes on once it is back', async ({ page }) => {
  const id = await newRun('Alice GPT', 1_000_000);
  await engine.request('POST', `/runs/${id}/start`);
  await openPhone(page);
  await pair(page);
  await page.getByRole('button', { name: /^Alice GPT/ }).click();
  const step = async () => Number((await page.locator('.train-progress p').innerText()).replace(/\D*([\d,]+) of.*/s, '$1').replaceAll(',', ''));
  await expect.poll(step).toBeGreaterThan(0);

  reachable = false;
  phones.engineDown(); // the connection breaks
  await expect(page.getByText("Can't reach Desk.")).toBeVisible();
  const seen = await step();
  reachable = true;
  await expect(page.getByText("Can't reach Desk.")).toHaveCount(0);
  await expect.poll(step, { timeout: 20_000 }).toBeGreaterThan(seen);

  await engine.stop();
  await expect(page.getByText('The engine on Desk is not running at the moment.')).toBeVisible();
  await engine.start();
  await expect(page.getByRole('button', { name: 'Resume' })).toBeEnabled({ timeout: 20_000 });
});

test('a run opened while the computer is away loads once it is back', async ({ page }) => {
  await newRun('Alice GPT', 100);
  await openPhone(page);
  await pair(page);
  const row = page.getByRole('button', { name: /^Alice GPT/ });
  await expect(row).toBeVisible();
  reachable = false;
  await row.click();
  await expect(page.getByText("Can't reach Desk.").first()).toBeVisible();
  reachable = true;
  await expect(page.getByRole('button', { name: 'Start training' })).toBeVisible();
});

test('what happens on the computer shows on the phone', async ({ page }) => {
  const id = await newRun('Alice GPT', 1_000_000);
  await engine.request('POST', `/runs/${id}/start`);
  await openPhone(page);
  await pair(page);
  await page.getByRole('button', { name: /^Alice GPT/ }).click();
  await expect(page.getByText('Training…')).toBeVisible();
  await expect(page.getByText(/^Step [1-9]/).first()).toBeVisible();
  await engine.request('POST', `/runs/${id}/stop`);
  await expect(page.locator('.run-head .run-status')).toHaveText('Paused');
  await page.waitForTimeout(6000); // the list has seen it paused
  await engine.request('POST', `/runs/${id}/finish`);
  await expect(page.locator('.run-head .run-status')).toHaveText('Finished', { timeout: 10_000 });
  await engine.request('POST', `/runs/${id}/delete`);
  await expect(page.getByText('No runs yet.')).toBeVisible({ timeout: 10_000 });
});

test('unpaired on the computer: the phone asks to scan again', async ({ page }) => {
  await openPhone(page);
  await pair(page);
  await expect(page.getByText('No runs yet.')).toBeVisible();
  phones.unpair(phones.state().phones[0].id);
  await expect(page.getByText('This phone was unpaired on the computer.')).toBeVisible({ timeout: 10_000 });
  await pair(page);
  await expect(page.getByText('No runs yet.')).toBeVisible();
});
