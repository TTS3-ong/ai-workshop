import { existsSync, mkdtempSync } from 'node:fs';
import { connect } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { afterEach, describe, expect, test } from 'vitest';
import { EngineProcess } from '../../src/main/engine';

const PYTHON = resolve(__dirname, '../../../engine/.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const TINY = {
  name: 't',
  source: 'shakespeare',
  tokenizer: { kind: 'char' },
  model: { n_layer: 2, n_head: 2, n_embd: 32, block_size: 32 },
  train: { max_steps: 100000, batch_size: 4, eval_every: 100000, sample_every: 100000, checkpoint_every: 100000 },
};

const engines: EngineProcess[] = [];
function make(dataDir = mkdtempSync(join(tmpdir(), 'aiw-eng-'))) {
  const e = new EngineProcess({ python: PYTHON, dataDir, gpuMemoryPercent: 90, cpuThreads: 2 });
  engines.push(e);
  return e;
}
afterEach(async () => {
  await Promise.all(engines.splice(0).map((e) => e.stop()));
});

const portOpen = (port: number) =>
  new Promise<boolean>((res) => {
    const s = connect(port, '127.0.0.1');
    s.on('connect', () => (s.destroy(), res(true)));
    s.on('error', () => res(false));
  });
const until = async (cond: () => boolean, ms: number) => {
  const end = Date.now() + ms;
  while (!cond()) {
    if (Date.now() > end) throw new Error('timed out');
    await new Promise((r) => setTimeout(r, 50));
  }
};

test('a program that cannot even be tried to start is reported as crashed', async () => {
  // A null byte makes spawn throw at once, as Windows does for a damaged python.exe.
  const e = new EngineProcess({ python: 'python\0', dataDir: tmpdir(), gpuMemoryPercent: 90, cpuThreads: null });
  const s = await e.start();
  expect(s).toMatchObject({ status: 'crashed', message: expect.stringContaining('could not be started') });
});

describe.skipIf(!existsSync(PYTHON))('EngineProcess (real engine)', () => {
  test('starts, answers with the token, rejects without it', async () => {
    const e = make();
    const s = await e.start();
    expect(s.status).toBe('ready');
    if (s.status !== 'ready') return;
    const hw = await e.request<{ device: string }>('GET', '/hardware');
    expect(hw.status).toBe(200);
    expect(['cpu', 'cuda', 'mps']).toContain(hw.data.device);
    const raw = await fetch(`http://127.0.0.1:${s.port}/health`, { headers: { 'X-AIW-Token': 'wrong' } });
    expect(raw.status).toBe(401);
  });

  test('two engines get different ports', async () => {
    const [a, b] = await Promise.all([make().start(), make().start()]);
    expect(a.status === 'ready' && b.status === 'ready' && a.port !== b.port).toBe(true);
  });

  test('stop closes the port', async () => {
    const e = make();
    const s = await e.start();
    if (s.status !== 'ready') throw new Error('not ready');
    await e.stop();
    expect(e.state.status).toBe('stopped');
    expect(await portOpen(s.port)).toBe(false);
  });

  test('stopping while the engine is still starting is quick and it stays stopped', async () => {
    const e = make();
    const starting = e.start();
    await new Promise((r) => setTimeout(r, 300)); // Python is still importing
    const t0 = Date.now();
    await e.stop();
    expect(Date.now() - t0).toBeLessThan(10_000);
    expect((await starting).status).toBe('stopped');
    await new Promise((r) => setTimeout(r, 500));
    expect(e.state.status).toBe('stopped');
  });

  test('request while stopped is 503', async () => {
    const r = await make().request('GET', '/health');
    expect(r.status).toBe(503);
  });

  test('an engine killed from outside is reported as crashed', async () => {
    const e = make();
    await e.start();
    const states: string[] = [];
    e.onStateChange((s) => states.push(s.status));
    process.kill(e.pid!);
    await until(() => e.state.status === 'crashed', 5000);
    expect(states).toContain('crashed');
    expect(e.state.status === 'crashed' && e.state.logTail.length).toBeGreaterThan(0);
  });

  test('graceful stop keeps training progress', async () => {
    const dataDir = mkdtempSync(join(tmpdir(), 'aiw-eng-'));
    const e = make(dataDir);
    await e.start();
    const run = await e.request<{ id: string }>('POST', '/runs', TINY);
    expect(run.status).toBe(200);
    expect((await e.request('POST', `/runs/${run.data.id}/start`)).status).toBe(200);
    await new Promise((r) => setTimeout(r, 1000));
    await e.stop();
    const again = make(dataDir);
    await again.start();
    const detail = await again.request<{ status: string }>('GET', `/runs/${run.data.id}`);
    expect(detail.data.status).toBe('paused');
  });

  test('subscribe receives training events, and stop works with a live subscription', async () => {
    const e = make();
    await e.start();
    const run = await e.request<{ id: string }>('POST', '/runs', TINY);
    const events: { type?: string }[] = [];
    e.subscribe(run.data.id, (ev) => events.push(ev as { type?: string }));
    await new Promise((r) => setTimeout(r, 300)); // let the socket connect
    await e.request('POST', `/runs/${run.data.id}/start`);
    await until(() => events.some((x) => x.type === 'step'), 30_000);
    await e.stop();
    expect(e.state.status).toBe('stopped');
  });
});
