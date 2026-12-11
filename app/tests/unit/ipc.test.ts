import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { describe, expect, test } from 'vitest';
import { createHandlers, type EngineLike, type HandlerDeps } from '../../src/main/ipc';
import type { EngineOptions } from '../../src/main/engine';
import type { CommandRunner } from '../../src/main/runner';
import type { DownloadableDataset } from '../../src/shared/catalog';
import type { DatasetEvent, EngineState, InstallEvent, PresetSummary } from '../../src/shared/types';

const preset = (key: string, name: string, params: number, status: 'fits' | 'tight' | 'too_big'): PresetSummary => ({
  key, name, params, blurb: '', batch_size: 4, block_size: 32,
  fit: { status, needed_bytes: 1, available_bytes: 2, reason: 'r' },
});
const PRESETS = [preset('tiny', 'Tiny', 1e6, 'fits'), preset('small', 'Small', 11e6, 'fits'), preset('medium', 'Medium', 55e6, 'too_big')];

class FakeEngine implements EngineLike {
  state: EngineState = { status: 'stopped' };
  pid = 1;
  stops = 0;
  constructor(public opts: EngineOptions) {}
  async start() { this.state = { status: 'ready', port: 1, version: '0.1.0' }; return this.state; }
  async stop() { this.stops++; this.state = { status: 'stopped' }; }
  async request<T>(_m: 'GET' | 'POST', path: string) {
    if (this.state.status !== 'ready') return { status: 503, data: { error: 'Engine is not running.' } as T };
    if (path === '/presets') return { status: 200, data: PRESETS as T };
    if (path === '/hardware') return { status: 200, data: { device: 'cpu' } as T };
    return { status: 200, data: { path } as T };
  }
  subscribe() { return () => {}; }
  onStateChange() { return () => {}; }
}

const noGpu: CommandRunner = async () => ({ code: -1, output: 'no nvidia-smi' });

function setup(opts: { marker?: boolean | string; install?: (onEvent: (e: InstallEvent) => void) => Promise<boolean>; catalog?: DownloadableDataset[] } = {}) {
  const userDataDir = mkdtempSync(join(tmpdir(), 'aiw-ipc-'));
  const engines: FakeEngine[] = [];
  const broadcasts: [string, unknown][] = [];
  const deps: HandlerDeps = {
    settingsFile: join(userDataDir, 'settings.json'),
    userDataDir,
    pathOptions: { resourcesPath: '/res', isPackaged: false, repoRoot: '/repo', platform: 'linux' },
    run: noGpu,
    platform: 'linux',
    arch: 'x64',
    env: {},
    engineFactory: (o) => { const e = new FakeEngine(o); engines.push(e); return e; },
    installerFactory: () => ({ install: opts.install ?? (async () => true) }),
    chooseFolder: async () => '/chosen',
    openWorkshopWindow: async () => {},
    broadcast: (channel, payload) => broadcasts.push([channel, payload]),
    fetch,
    catalog: () => opts.catalog ?? [],
    chooseTextSource: async (kind) => `/chosen-${kind}`,
  };
  if (opts.marker) {
    const marker = join(userDataDir, 'data', 'engine', 'engine.json');
    mkdirSync(dirname(marker), { recursive: true });
    writeFileSync(marker, JSON.stringify({ variant: typeof opts.marker === 'string' ? opts.marker : 'cpu', torchVersion: '2.9.0', engineVersion: '0.1.0', cuda: false, mps: false, installedAt: 'x' }));
  }
  return { h: createHandlers(deps), engines, broadcasts, userDataDir };
}

describe('IPC handlers', () => {
  test('fresh machine needs setup', async () => {
    const { h } = setup();
    const s = await h.getLauncherState();
    expect(s).toMatchObject({ needsInstall: true, engine: { status: 'stopped' }, canTrainUpTo: null, presets: null });
    expect(s.gpu.kind).toBe('none');
    expect(s.torch.variant).toBe('cpu');
    expect(s.system.cpuCores).toBeGreaterThan(0);
    expect(s.system.ramBytes).toBeGreaterThan(0);
  });

  test('installed machine starts the engine and knows what it can train', async () => {
    const { h, engines } = setup({ marker: true });
    await h.startEngineIfInstalled();
    const s = await h.getLauncherState();
    expect(s.needsInstall).toBe(false);
    expect(s.engine.status).toBe('ready');
    expect(s.canTrainUpTo).toEqual({ name: 'Small', params: 11e6 });
    expect(s.hardware).toEqual({ device: 'cpu' });
    expect(engines[0].opts).toMatchObject({ gpuMemoryPercent: 90, cpuThreads: null });
    expect(engines[0].opts.python).toContain(join('engine', '.venv'));
  });

  test('invalid settings are refused without restarting the engine', async () => {
    const { h, engines } = setup({ marker: true });
    await h.startEngineIfInstalled();
    const s = await h.getSettings();
    expect(await h.saveSettings({ ...s, gpuMemoryPercent: 5 })).toMatchObject({ ok: false, field: 'gpuMemoryPercent' });
    expect(engines.length).toBe(1);
    expect(engines[0].stops).toBe(0);
  });

  test('a valid change is saved and restarts the engine once', async () => {
    const { h, engines } = setup({ marker: true });
    await h.startEngineIfInstalled();
    const s = await h.getSettings();
    expect(await h.saveSettings({ ...s, cpuThreads: 1 })).toEqual({ ok: true });
    expect(engines[0].stops).toBe(1);
    expect(engines.length).toBe(2);
    expect(engines[1].opts.cpuThreads).toBe(1);
    expect((await h.getSettings()).cpuThreads).toBe(1);
  });

  test('saving unchanged settings does not restart', async () => {
    const { h, engines } = setup({ marker: true });
    await h.startEngineIfInstalled();
    expect(await h.saveSettings(await h.getSettings())).toEqual({ ok: true });
    expect(engines.length).toBe(1);
  });

  test('engine requests: path guard and not-running', async () => {
    const { h } = setup();
    expect((await h.engineRequest('GET', '/../etc/passwd')).status).toBe(400);
    expect((await h.engineRequest('GET', 'health')).status).toBe(400);
    expect((await h.engineRequest('GET', '/health')).status).toBe(503);
  });

  test('install broadcasts its events, then starts the engine', async () => {
    const ev: InstallEvent = { type: 'step', step: 'python', index: 1, total: 5, label: 'Downloading Python' };
    const { h, broadcasts, engines } = setup({ install: async (onEvent) => { onEvent(ev); return true; } });
    expect(await h.installEngine()).toBe(true);
    expect(broadcasts).toContainEqual(['install-event', ev]);
    expect(engines[0]?.state.status).toBe('ready');
    expect(broadcasts.some(([c]) => c === 'launcher-state')).toBe(true);
  });

  test('after a successful install the launcher leaves the setup screen before the engine is ready', async () => {
    let dir = '';
    const { h, broadcasts, userDataDir } = setup({
      install: async () => {
        const marker = join(dir, 'data', 'engine', 'engine.json');
        mkdirSync(dirname(marker), { recursive: true });
        writeFileSync(marker, JSON.stringify({ variant: 'cpu', torchVersion: '2.9.0', engineVersion: '0.1.0', cuda: false, mps: false, installedAt: 'x' }));
        return true;
      },
    });
    dir = userDataDir;
    await h.installEngine();
    const states = broadcasts.filter(([c]) => c === 'launcher-state').map(([, s]) => s as { needsInstall: boolean; engine: EngineState });
    const firstAfterSetup = states.find((s) => !s.needsInstall);
    expect(firstAfterSetup?.engine.status).not.toBe('ready');
    expect(states.at(-1)?.engine.status).toBe('ready');
  });

  test('saving settings shows the engine as restarting, not ready', async () => {
    const { h, broadcasts } = setup({ marker: true });
    await h.startEngineIfInstalled();
    broadcasts.length = 0;
    await h.saveSettings({ ...(await h.getSettings()), cpuThreads: 1 });
    const states = broadcasts.filter(([c]) => c === 'launcher-state').map(([, s]) => s as { engine: EngineState });
    expect(states[0]?.engine.status).not.toBe('ready');
    expect(states.at(-1)?.engine.status).toBe('ready');
  });

  test('an installed engine of another build still starts (no forced reinstall)', async () => {
    const { h, engines } = setup({ marker: 'cu130' }); // e.g. nvidia-smi failed today
    const s = await h.startEngineIfInstalled();
    expect(s.needsInstall).toBe(false);
    expect(engines[0]?.state.status).toBe('ready');
  });

  test('dev engine python skips setup', async () => {
    const userDataDir = mkdtempSync(join(tmpdir(), 'aiw-ipc-'));
    const engines: FakeEngine[] = [];
    const h = createHandlers({
      settingsFile: join(userDataDir, 's.json'), userDataDir,
      pathOptions: { resourcesPath: '/res', isPackaged: false, repoRoot: '/repo', platform: 'linux' },
      run: noGpu, platform: 'linux', arch: 'x64', env: { enginePython: '/dev/python' },
      engineFactory: (o) => { const e = new FakeEngine(o); engines.push(e); return e; },
      installerFactory: () => ({ install: async () => true }),
      chooseFolder: async () => null, openWorkshopWindow: async () => {}, broadcast: () => {},
      fetch, catalog: () => [], chooseTextSource: async () => null,
    });
    expect((await h.getLauncherState()).needsInstall).toBe(false);
    await h.startEngineIfInstalled();
    expect(engines[0].opts.python).toBe('/dev/python');
  });
});

describe('datasets', () => {
  const entry = (url: string): DownloadableDataset => ({ key: 'tiny', name: 'Tiny set', url, approxBytes: 10, blurb: '', license: '' });
  function server(stall = false): Promise<{ url: string; close: () => void }> {
    const srv = createServer((_q, res) => {
      res.writeHead(200, { 'Content-Length': '200000' });
      if (stall) res.write(Buffer.alloc(1000, 'b'));
      else res.end(Buffer.alloc(200000, 'b'));
    });
    return new Promise((r) => srv.listen(0, '127.0.0.1', () => r({
      url: `http://127.0.0.1:${(srv.address() as AddressInfo).port}/x.txt`,
      close: () => (srv.closeAllConnections(), srv.close()),
    })));
  }
  const datasetEvents = (b: [string, unknown][]) => b.filter(([c]) => c === 'dataset-event').map(([, e]) => e as DatasetEvent);

  test('downloadDataset: unknown key is refused', async () => {
    const { h } = setup();
    expect(await h.downloadDataset('nope')).toBe(false);
  });

  test("downloadDataset: events end with done and the file is in the engine's datasets folder", async () => {
    const s = await server();
    const { h, broadcasts, userDataDir } = setup({ catalog: [entry(s.url)] });
    expect(await h.downloadDataset('tiny')).toBe(true);
    s.close();
    const ev = datasetEvents(broadcasts);
    expect(ev.at(-1)).toEqual({ key: 'tiny', type: 'done' });
    expect(ev.some((e) => e.type === 'progress')).toBe(true);
    const file = join(userDataDir, 'data', 'workshop', 'datasets', 'tiny.txt');
    expect(readFileSync(file).length).toBe(200000);
  });

  test('cancelDownload ends with a cancelled event', async () => {
    const s = await server(true);
    const { h, broadcasts, userDataDir } = setup({ catalog: [entry(s.url)] });
    const running = h.downloadDataset('tiny');
    while (!datasetEvents(broadcasts).some((e) => e.type === 'progress')) await new Promise((r) => setTimeout(r, 20));
    await h.cancelDownload('tiny');
    expect(await running).toBe(false);
    s.close();
    expect(datasetEvents(broadcasts).at(-1)).toEqual({ key: 'tiny', type: 'cancelled' });
    expect(existsSync(join(userDataDir, 'data', 'workshop', 'datasets', 'tiny.txt'))).toBe(false);
  });

  test('chooseTextSource passes the kind through', async () => {
    const { h } = setup();
    expect(await h.chooseTextSource('folder')).toBe('/chosen-folder');
  });
});
