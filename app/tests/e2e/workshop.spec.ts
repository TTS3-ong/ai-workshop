import { expect, test } from '@playwright/test';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { createConnection } from 'node:net';
import { join } from 'node:path';
import { ENGINE_PYTHON, launchApp } from './launch';

function portRefuses(port: number): Promise<boolean> {
  return new Promise((done) => {
    const s = createConnection({ host: '127.0.0.1', port });
    s.once('connect', () => (s.destroy(), done(false)));
    s.once('error', () => done(true));
  });
}

test('Start Workshop opens the workshop window; closing it brings the launcher back', async () => {
  const { app, launcher } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await expect(launcher.getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });

  const opened = app.waitForEvent('window');
  await launcher.getByRole('button', { name: '▶ Start Workshop' }).click();
  const workshop = await opened;
  await expect(workshop.getByRole('heading', { name: 'Workshop' })).toBeVisible();
  await expect(workshop.getByText('Connected to the engine (cpu)')).toBeVisible({ timeout: 30_000 });
  await expect(workshop.getByText('The guided steps arrive in the next version.')).toBeVisible();

  const visible = () =>
    app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().map((w) => ({ url: w.webContents.getURL(), shown: w.isVisible() })));
  expect((await visible()).find((w) => w.url.includes('#/launcher'))?.shown).toBe(false);

  await workshop.close();
  await expect.poll(async () => (await visible()).find((w) => w.url.includes('#/launcher'))?.shown).toBe(true);

  await app.evaluate(async () => (globalThis as any).__aiwTest.shutdown());
  await app.close();
});

test('quitting stops the engine and keeps training progress', async () => {
  const { app, launcher, userData } = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON });
  await expect(launcher.getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });

  const run = await launcher.evaluate(async () => {
    const aiw = (window as any).aiw;
    const created = await aiw.engineRequest('POST', '/runs', {
      name: 'quit-test',
      source: 'shakespeare',
      tokenizer: { kind: 'char' },
      preset: 'tiny',
      train: { max_steps: 1_000_000, batch_size: 4 },
    });
    const started = await aiw.engineRequest('POST', `/runs/${created.data.id}/start`);
    return { id: created.data.id as string, status: started.status as number };
  });
  expect(run.status).toBe(200);
  await new Promise((r) => setTimeout(r, 1000));

  const port: number = await launcher.evaluate(async () => (await (window as any).aiw.getLauncherState()).engine.port);
  await app.close();

  expect(await portRefuses(port)).toBe(true);
  const runDir = join(userData, 'data', 'workshop', 'runs', run.id);
  expect(existsSync(join(runDir, 'checkpoint.pt'))).toBe(true);

  // A fresh engine on the same data folder sees the run as paused.
  const script =
    'import json,sys; from fastapi.testclient import TestClient; from aiw_engine.api import create_app;' +
    'c=TestClient(create_app(sys.argv[1]), base_url="http://127.0.0.1"); print(json.dumps(c.get("/runs/"+sys.argv[2]).json()["status"]))';
  const status = await new Promise<string>((done, fail) => {
    const p = spawn(ENGINE_PYTHON, ['-c', script, join(userData, 'data', 'workshop'), run.id]);
    let out = '';
    p.stdout.on('data', (d) => (out += d));
    p.on('error', fail);
    p.on('close', () => done(out.trim()));
  });
  expect(status).toBe('"paused"');
});
