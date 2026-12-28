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
import { REQUIRED_ENGINE_VERSION, type DatasetEvent, type EngineState, type InstallEvent, type PresetSummary } from '../../src/shared/types';

const preset = (key: string, name: string, params: number, status: 'fits' | 'tight' | 'too_big'): PresetSummary => ({
  key, name, params, blurb: '', batch_size: 4, block_size: 32,
  fit: { status, needed_bytes: 1, available_bytes: 2, reason: 'r' },
});
const PRESETS = [preset('tiny', 'Tiny', 1e6, 'fits'), preset('small', 'Small', 11e6, 'fits'), preset('medium', 'Medium', 55e6, 'too_big')];

let openModels: unknown[] = [];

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
    if (path.startsWith('/open-models')) return { status: 200, data: openModels as T };
    return { status: 200, data: { path } as T };
  }
  subscribe() { return () => {}; }
  onStateChange() { return () => {}; }
}

const noGpu: CommandRunner = async () => ({ code: -1, output: 'no nvidia-smi' });

function setup(opts: {
  marker?: boolean | string; install?: (onEvent: (e: InstallEvent) => void) => Promise<boolean>; catalog?: DownloadableDataset[];
  run?: CommandRunner; platform?: NodeJS.Platform; env?: HandlerDeps['env'];
} = {}) {
  const userDataDir = mkdtempSync(join(tmpdir(), 'aiw-ipc-'));
  const engines: FakeEngine[] = [];
  const broadcasts: [string, unknown][] = [];
  const installs: string[] = [];
  const deps: HandlerDeps = {
    settingsFile: join(userDataDir, 'settings.json'),
    userDataDir,
    pathOptions: { resourcesPath: '/res', isPackaged: false, repoRoot: '/repo', platform: 'linux' },
    run: opts.run ?? noGpu,
    platform: opts.platform ?? 'linux',
    arch: 'x64',
    env: opts.env ?? {},
    sysfs: { list: () => [], read: () => null },
    engineFactory: (o) => { const e = new FakeEngine(o); engines.push(e); return e; },
    installerFactory: (d) => {
      installs.push(d.choice.variant);
      return { install: opts.install ?? (async () => true) };
    },
    chooseFolder: async () => '/chosen',
    broadcast: (channel, payload) => broadcasts.push([channel, payload]),
    fetch,
    catalog: () => opts.catalog ?? [],
    chooseTextSource: async (kind) => `/chosen-${kind}`,
    chooseSharePath: async (kind, name) => `/share-${kind}-${name ?? ''}`,
  };
  if (opts.marker) {
    const marker = join(userDataDir, 'data', 'engine', 'engine.json');
    mkdirSync(dirname(marker), { recursive: true });
    writeFileSync(marker, JSON.stringify({ variant: typeof opts.marker === 'string' ? opts.marker : 'cpu', torchVersion: '2.9.0', engineVersion: REQUIRED_ENGINE_VERSION, cuda: false, mps: false, installedAt: 'x' }));
  }
  return { h: createHandlers(deps), engines, broadcasts, userDataDir, installs };
}

/** An installed engine of another version, with or without its private Python environment. */
function writeOldEngine(userDataDir: string, withVenv: boolean) {
  const engineDir = join(userDataDir, 'data', 'engine');
  mkdirSync(engineDir, { recursive: true });
  writeFileSync(
    join(engineDir, 'engine.json'),
    JSON.stringify({ variant: 'cpu', torchVersion: '2.9.0', engineVersion: '0.1.0', cuda: false, mps: false, installedAt: 'x' }),
  );
  if (withVenv) {
    const python = process.platform === 'win32' ? join(engineDir, '.venv', 'Scripts', 'python.exe') : join(engineDir, '.venv', 'bin', 'python');
    mkdirSync(dirname(python), { recursive: true });
    writeFileSync(python, '');
  }
}

const XTX = '[{"name":"AMD Radeon RX 7900 XTX","pnpDeviceId":"PCI\\\\VEN_1002&DEV_744C&REV_C8\\\\6&1","memoryBytes":25753026560}]';

/** Windows: no nvidia-smi; PowerShell lists the given adapters. Records every program it was asked to run. */
function windowsRun(adapters: string) {
  const calls: string[] = [];
  const run: CommandRunner = async (cmd) => {
    calls.push(cmd);
    return cmd === 'powershell.exe' ? { code: 0, output: adapters } : { code: -1, output: 'not found' };
  };
  return { run, calls };
}

describe('switching to the AMD card', () => {
  test('an engine installed for the CPU can switch to a supported AMD card', async () => {
    const { h } = setup({ platform: 'win32', run: windowsRun(XTX).run, marker: 'cpu' });
    const s = await h.getLauncherState();
    expect(s.gpu).toMatchObject({ kind: 'amd', gfxTarget: 'gfx1100' });
    expect(s.canUseGpu).toBe(true);
  });

  test('no switch when no AMD card is found (detection can fail for a while)', async () => {
    const { h } = setup({ platform: 'win32', run: windowsRun('[]').run, marker: 'cpu' });
    expect((await h.getLauncherState()).canUseGpu).toBe(false);
  });

  test('no switch when the engine already uses the card, or is not installed', async () => {
    const onGpu = setup({ platform: 'win32', run: windowsRun(XTX).run, marker: 'rocm-gfx1100' });
    expect((await onGpu.h.getLauncherState()).canUseGpu).toBe(false);
    const fresh = setup({ platform: 'win32', run: windowsRun(XTX).run });
    expect((await fresh.h.getLauncherState()).canUseGpu).toBe(false);
  });

  test('a failed AMD setup can be redone for the processor', async () => {
    const { h, installs } = setup({ platform: 'win32', run: windowsRun(XTX).run, marker: 'cpu' });
    await h.installEngine('venv');
    await h.installEngine('venv', true);
    expect(installs).toEqual(['rocm-gfx1100', 'cpu']);
  });

  test('the test GPU replaces detection', async () => {
    const w = windowsRun('[]');
    const gpu = { kind: 'amd', name: 'AMD Radeon RX 7900 XTX', vramBytes: 25753026560, driverVersion: null, gfxTarget: 'gfx1100' };
    const { h } = setup({ platform: 'win32', run: w.run, env: { gpu: JSON.stringify(gpu) } });
    expect((await h.getLauncherState()).gpu).toEqual(gpu);
    expect(w.calls).toEqual([]);
  });
});

describe('engine updates', () => {
  test('an engine of another version is updated from the engine step when its Python is there', async () => {
    const { h, userDataDir } = setup();
    writeOldEngine(userDataDir, true);
    const s = await h.getLauncherState();
    expect(s.needsInstall).toBe(true);
    expect(s.engineUpdate).toEqual({ fromStep: 'engine' });
  });

  test('without its Python environment the update is a full setup', async () => {
    const { h, userDataDir } = setup();
    writeOldEngine(userDataDir, false);
    expect((await h.getLauncherState()).engineUpdate).toEqual({ fromStep: 'python' });
  });

  test('a fresh machine and a current engine are not engine updates', async () => {
    const fresh = setup();
    const s = await fresh.h.getLauncherState();
    expect(s.needsInstall).toBe(true);
    expect(s.engineUpdate).toBeNull();
    const current = setup({ marker: true });
    expect((await current.h.getLauncherState()).engineUpdate).toBeNull();
  });
});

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

  test('the engine starts right away, not after the graphics card is found', async () => {
    let found = (_r: { code: number; output: string }) => {};
    let asked = 0;
    const run: CommandRunner = () => (asked++, new Promise((r) => (found = r)));
    const { h, engines, broadcasts } = setup({ marker: true, run });
    const done = h.startEngineIfInstalled();
    expect(engines.length).toBe(1);
    await Promise.resolve();
    const early = await h.getLauncherState(); // doesn't wait either
    expect(early.engine.status).toBe('ready');
    expect(early.gpu.kind).toBe('none');
    expect(asked).toBe(1);
    found({ code: 0, output: 'NVIDIA GeForce RTX 3060, 12288, 580.10, 8.6' });
    expect((await done).gpu).toMatchObject({ kind: 'nvidia', name: 'NVIDIA GeForce RTX 3060' });
    expect(broadcasts.at(-1)?.[1]).toMatchObject({ gpu: { kind: 'nvidia' } });
    expect(asked).toBe(1);
  });

  test('a request made while the engine starts is answered once it is ready', async () => {
    let ready = () => {};
    const start = FakeEngine.prototype.start;
    FakeEngine.prototype.start = async function (this: FakeEngine) {
      this.state = { status: 'starting' };
      await new Promise<void>((r) => (ready = r));
      return start.call(this);
    };
    try {
      const { h } = setup({ marker: true });
      const started = h.startEngineIfInstalled();
      const answer = h.engineRequest('GET', '/datasets');
      ready();
      expect(await answer).toEqual({ status: 200, data: { path: '/datasets' } });
      await started;
    } finally {
      FakeEngine.prototype.start = start;
    }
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

  test('the tutorial is marked as seen without restarting the engine, and saving settings keeps the mark', async () => {
    const { h, engines } = setup({ marker: true });
    await h.startEngineIfInstalled();
    expect((await h.getSettings()).tutorialSeen).toBe(false);
    const before = await h.getSettings();
    await h.markTutorialSeen();
    expect((await h.getSettings()).tutorialSeen).toBe(true);
    expect(engines.length).toBe(1);
    // A settings sheet opened before the mark still holds tutorialSeen: false.
    await h.saveSettings({ ...before, cpuThreads: 1 });
    expect((await h.getSettings()).tutorialSeen).toBe(true);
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
        writeFileSync(marker, JSON.stringify({ variant: 'cpu', torchVersion: '2.9.0', engineVersion: REQUIRED_ENGINE_VERSION, cuda: false, mps: false, installedAt: 'x' }));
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
      chooseFolder: async () => null, broadcast: () => {},
      fetch, catalog: () => [], chooseTextSource: async () => null, chooseSharePath: async () => null,
    });
    expect((await h.getLauncherState()).needsInstall).toBe(false);
    await h.startEngineIfInstalled();
    expect(engines[0].opts.python).toBe('/dev/python');
  });
});

describe('datasets', () => {
  const entry = (url: string): DownloadableDataset => ({
    key: 'tiny', name: 'Tiny set', url, approxBytes: 10, blurb: '', license: '', folder: 'datasets', ext: '.txt',
  });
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

  test("downloadDataset: a conversation set goes to the engine's chat folder", async () => {
    const s = await server();
    const dolly: DownloadableDataset = { ...entry(s.url), key: 'dolly', folder: 'chat', ext: '.jsonl' };
    const { h, userDataDir } = setup({ catalog: [dolly] });
    expect(await h.downloadDataset('dolly')).toBe(true);
    s.close();
    expect(readFileSync(join(userDataDir, 'data', 'workshop', 'chat', 'dolly.jsonl')).length).toBe(200000);
  });

  test('chooseTextSource passes the kind through', async () => {
    const { h } = setup();
    expect(await h.chooseTextSource('folder')).toBe('/chosen-folder');
  });

  test('chooseSharePath passes the kind and the suggested name through', async () => {
    const { h } = setup();
    expect(await h.chooseSharePath('save-aiw', 'Tiny.aiw')).toBe('/share-save-aiw-Tiny.aiw');
    expect(await h.chooseSharePath('hf-folder')).toBe('/share-hf-folder-');
  });
});


describe('open-model downloads', () => {
  const SIZES: Record<string, number> = { 'config.json': 100, 'model.safetensors': 300000, 'tokenizer.json': 5000 };
  /** Serves the three files; `fail` names a file whose transfer is cut off half-way. */
  function server(fail?: string, stall?: string): Promise<{ base: string; close: () => void }> {
    const srv = createServer((q, res) => {
      const name = (q.url ?? '').split('/').pop() ?? '';
      const size = SIZES[name];
      if (size === undefined) return void res.writeHead(404).end();
      res.writeHead(200, { 'Content-Length': String(size) });
      if (name === fail) {
        res.write(Buffer.alloc(size / 2, 'm'));
        setTimeout(() => res.destroy(), 50);
      } else if (name === stall) res.write(Buffer.alloc(1000, 'm'));
      else res.end(Buffer.alloc(size, 'm'));
    });
    return new Promise((r) => srv.listen(0, '127.0.0.1', () => r({
      base: `http://127.0.0.1:${(srv.address() as AddressInfo).port}`,
      close: () => (srv.closeAllConnections(), srv.close()),
    })));
  }
  const catalogEntry = (base: string) => ({
    key: 'smollm2-135m', name: 'SmolLM2 135M', approx_bytes: 305100,
    files: Object.keys(SIZES).map((name) => ({ name, url: `${base}/HuggingFaceTB/SmolLM2-135M/resolve/main/${name}` })),
  });
  const modelEvents = (b: [string, unknown][]) => b.filter(([c]) => c === 'model-event').map(([, e]) => e as DatasetEvent);
  const folder = (userDataDir: string) => join(userDataDir, 'data', 'workshop', 'models', 'smollm2-135m');

  async function ready(base: string) {
    openModels = [catalogEntry(base)];
    const s = setup({ marker: true });
    await s.h.startEngineIfInstalled();
    return s;
  }

  test('downloads every file, with growing progress, then done', async () => {
    const srv = await server();
    const { h, broadcasts, userDataDir } = await ready(srv.base);
    expect(await h.downloadOpenModel('smollm2-135m')).toBe(true);
    srv.close();
    for (const [name, size] of Object.entries(SIZES)) expect(readFileSync(join(folder(userDataDir), name)).length).toBe(size);
    const ev = modelEvents(broadcasts);
    expect(ev.at(-1)).toEqual({ key: 'smollm2-135m', type: 'done' });
    const received = ev.flatMap((e) => (e.type === 'progress' ? [e.receivedBytes] : []));
    expect(received.length).toBeGreaterThan(0);
    expect(received).toEqual([...received].sort((a, b) => a - b));
  });

  test('a cut-off file leaves the finished ones, no .part, and an error event', async () => {
    const srv = await server('model.safetensors');
    const { h, broadcasts, userDataDir } = await ready(srv.base);
    expect(await h.downloadOpenModel('smollm2-135m')).toBe(false);
    srv.close();
    expect(existsSync(join(folder(userDataDir), 'config.json'))).toBe(true);
    expect(existsSync(join(folder(userDataDir), 'model.safetensors'))).toBe(false);
    expect(existsSync(join(folder(userDataDir), 'model.safetensors.part'))).toBe(false);
    expect(modelEvents(broadcasts).at(-1)?.type).toBe('error');
  });

  test('a second call for the same model while one runs resolves false; cancel stops it', async () => {
    const srv = await server(undefined, 'model.safetensors');
    const { h, broadcasts, userDataDir } = await ready(srv.base);
    const first = h.downloadOpenModel('smollm2-135m');
    while (!existsSync(join(folder(userDataDir), 'model.safetensors.part'))) await new Promise((r) => setTimeout(r, 20));
    expect(await h.downloadOpenModel('smollm2-135m')).toBe(false);
    await h.cancelModelDownload('smollm2-135m');
    expect(await first).toBe(false);
    srv.close();
    expect(modelEvents(broadcasts).at(-1)).toEqual({ key: 'smollm2-135m', type: 'cancelled' });
    expect(existsSync(join(folder(userDataDir), 'model.safetensors.part'))).toBe(false);
  });
});
