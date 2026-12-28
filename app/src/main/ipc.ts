import { existsSync, mkdirSync, statSync, statfsSync } from 'node:fs';
import { cpus, totalmem } from 'node:os';
import { basename, dirname, isAbsolute, join } from 'node:path';
import type { DownloadableDataset } from '../shared/catalog';
import {
  REQUIRED_ENGINE_VERSION,
  type DatasetEvent, type EngineMarker, type EngineResponse, type EngineState, type InstallEvent, type InstallStep,
  type LauncherState, type PresetSummary, type Settings, type SharePathKind, type ValidationResult,
} from '../shared/types';
import type { EngineOptions } from './engine';
import { downloadFile } from './download';
import { chooseTorch, detectGpu, type GpuInfo, type SysFs } from './hardware';
import { needsInstall, readMarker, type InstallerDeps } from './installer';
import { appPaths, type PathOptions } from './paths';
import type { CommandRunner } from './runner';
import { loadSettings, saveSettings, validateSettings } from './settings';

/** What the handlers need from an engine (EngineProcess, or a fake in tests). */
export interface EngineLike {
  state: EngineState;
  pid: number | undefined;
  start(): Promise<EngineState>;
  stop(): Promise<void>;
  request<T = unknown>(method: 'GET' | 'POST', path: string, body?: unknown): Promise<EngineResponse<T>>;
  subscribe(runId: string, onEvent: (e: unknown) => void): () => void;
  onStateChange(cb: (s: EngineState) => void): () => void;
}

export interface HandlerDeps {
  settingsFile: string;
  userDataDir: string;
  pathOptions: PathOptions;
  run: CommandRunner;
  platform: NodeJS.Platform;
  arch: string;
  /** Dev/test hooks from the environment. gpu: a GpuInfo as JSON that replaces detection (e2e tests only). */
  env: { torchIndexUrl?: string; enginePython?: string; gpu?: string };
  /** Read access to /sys for AMD detection on Linux; defaults to the real one. */
  sysfs?: SysFs;
  /** Test hook: replaces https://huggingface.co at the start of open-model file URLs. */
  openModelBaseUrl?: () => string | null;
  engineFactory: (o: EngineOptions) => EngineLike;
  installerFactory: (d: InstallerDeps) => { install(onEvent: (e: InstallEvent) => void, fromStep?: InstallStep): Promise<boolean> };
  chooseFolder: () => Promise<string | null>;
  broadcast: (channel: 'launcher-state' | 'install-event' | 'dataset-event' | 'model-event', payload: unknown) => void;
  fetch: typeof fetch;
  catalog: () => DownloadableDataset[];
  chooseTextSource: (kind: 'file' | 'folder') => Promise<string | null>;
  chooseSharePath: (kind: SharePathKind, defaultName?: string) => Promise<string | null>;
}

const NO_GPU: GpuInfo = { kind: 'none', name: null, vramBytes: null, driverVersion: null };

function diskFree(dir: string): number {
  let d = dir;
  while (!existsSync(d) && dirname(d) !== d) d = dirname(d);
  try {
    const s = statfsSync(d);
    return Number(s.bavail) * Number(s.bsize);
  } catch {
    return 0;
  }
}

export function canTrainUpTo(presets: PresetSummary[] | null): { name: string; params: number } | null {
  const fitting = (presets ?? []).filter((p) => p.fit.status !== 'too_big');
  const last = fitting.at(-1);
  return last ? { name: last.name, params: last.params } : null;
}

export function createHandlers(deps: HandlerDeps) {
  let settings: Settings = loadSettings(deps.settingsFile, deps.userDataDir);
  let gpu: GpuInfo | null = null;
  let detecting: Promise<GpuInfo> | null = null;
  let engine: EngineLike | null = null;
  /** Settles once the current engine is ready or has failed to start. */
  let starting: Promise<unknown> = Promise.resolve();
  let installing = false;
  let nextSub = 1;
  const subs = new Map<number, () => void>();
  const downloads = new Map<string, AbortController>();
  const modelDownloads = new Map<string, AbortController>();

  const paths = () => appPaths(settings, deps.pathOptions);
  const devPython = deps.pathOptions.isPackaged ? undefined : deps.env.enginePython;

  async function getGpu(refresh = false): Promise<GpuInfo> {
    if (deps.env.gpu) return JSON.parse(deps.env.gpu) as GpuInfo;
    if (gpu && !refresh) return gpu;
    // Asked again while it runs: share the one detection (it starts other programs and can take seconds).
    detecting ??= detectGpu(deps.run, deps.platform, deps.arch, deps.sysfs)
      .then((g) => (gpu = g))
      .finally(() => (detecting = null));
    return detecting;
  }

  /** Whether this computer has an engine to start. Doesn't depend on the graphics card. */
  function installed(): boolean {
    const torch = chooseTorch(NO_GPU, deps.platform, deps.arch, deps.env.torchIndexUrl);
    return torch.supported && !needsInstall(marker(torch.variant));
  }

  function marker(choiceVariant: string): EngineMarker | null {
    if (devPython) {
      // A development engine (AIW_ENGINE_PYTHON) is whatever the checkout is: treat it as the version this app needs.
      return {
        variant: choiceVariant, torchVersion: 'dev', engineVersion: REQUIRED_ENGINE_VERSION, cuda: false, mps: false,
        installedAt: 'dev',
      };
    }
    return readMarker(paths().markerFile);
  }

  async function launcherState(refreshGpu = false): Promise<LauncherState> {
    // With an engine there is nothing left to choose, so its state doesn't wait for the card;
    // startEngineIfInstalled sends the card once it is known.
    const g = engine && !refreshGpu && !deps.env.gpu ? (gpu ?? NO_GPU) : await getGpu(refreshGpu);
    const torch = chooseTorch(g, deps.platform, deps.arch, deps.env.torchIndexUrl);
    const m = marker(torch.variant);
    const outdated = torch.supported && m !== null && m.engineVersion !== REQUIRED_ENGINE_VERSION;
    const install = torch.supported ? needsInstall(m) : true;
    const ready = engine?.state.status === 'ready';
    const [hardware, presets] = ready
      ? await Promise.all([
          engine!.request<Record<string, unknown>>('GET', '/hardware').then((r) => r.data),
          engine!.request<PresetSummary[]>('GET', '/presets').then((r) => r.data),
        ])
      : [null, null];
    return {
      gpu: g,
      torch,
      marker: m,
      system: { ramBytes: totalmem(), cpuCores: cpus().length, diskFreeBytes: diskFree(settings.dataDir) },
      needsInstall: install,
      // Offered, never automatic: the engine was set up for the CPU and a supported AMD card is found now.
      canUseGpu: !install && !devPython && m?.variant === 'cpu' && torch.variant.startsWith('rocm-'),
      engineUpdate: outdated ? { fromStep: existsSync(paths().venvPython) ? 'engine' : 'python' } : null,
      engine: engine?.state ?? { status: 'stopped' },
      hardware,
      presets: Array.isArray(presets) ? presets : null,
      canTrainUpTo: canTrainUpTo(Array.isArray(presets) ? presets : null),
    };
  }

  async function pushState(): Promise<LauncherState> {
    const s = await launcherState();
    deps.broadcast('launcher-state', s);
    return s;
  }

  async function startEngine(): Promise<void> {
    const p = paths();
    mkdirSync(p.workshopDataDir, { recursive: true });
    const e = deps.engineFactory({
      python: devPython ?? p.venvPython,
      dataDir: p.workshopDataDir,
      gpuMemoryPercent: settings.gpuMemoryPercent,
      cpuThreads: settings.cpuThreads,
    });
    engine = e;
    e.onStateChange((s) => {
      // Keep the launcher in step with the engine: starting, ready, crashed.
      if (engine === e) void pushState();
    });
    const start = e.start();
    starting = start.catch(() => {});
    await start;
  }

  async function stopEngine(): Promise<void> {
    for (const unsub of subs.values()) unsub();
    subs.clear();
    const e = engine;
    engine = null;
    await e?.stop();
  }

  return {
    getLauncherState: () => launcherState(),
    /** Detect the GPU again (the engine re-probes on GET /hardware as part of the state). */
    async recheckHardware(): Promise<LauncherState> {
      const s = await launcherState(true);
      deps.broadcast('launcher-state', s);
      return s;
    },

    async startEngineIfInstalled(): Promise<LauncherState> {
      // Side by side: the engine needs a few seconds, and so can finding the graphics card.
      const start = !engine && installed() ? startEngine() : null;
      await Promise.all([start, getGpu()]);
      return pushState();
    },

    async installEngine(fromStep?: InstallStep, useCpu?: boolean): Promise<boolean> {
      if (installing) return false;
      installing = true;
      try {
        await stopEngine();
        const gpu: GpuInfo = useCpu ? NO_GPU : await getGpu();
        const torch = chooseTorch(gpu, deps.platform, deps.arch, deps.env.torchIndexUrl);
        const p = paths();
        const uv = p.uvCandidates.find((c) => !isAbsolute(c) || existsSync(c)) ?? 'uv';
        const installer = deps.installerFactory({ run: deps.run, uv, paths: p, choice: torch });
        const ok = await installer.install((e) => deps.broadcast('install-event', e), fromStep);
        if (ok) {
          await pushState(); // leave the setup screen now; the engine takes a while to start
          await startEngine();
        }
        await pushState();
        return ok;
      } finally {
        installing = false;
      }
    },

    async restartEngine(): Promise<LauncherState> {
      await stopEngine();
      await startEngine();
      return pushState();
    },

    getSettings: async (): Promise<Settings> => ({ ...settings }),

    async saveSettings(sheet: Settings): Promise<ValidationResult> {
      // The tutorial mark is not on the settings sheet: keep the one stored.
      const next = { ...sheet, tutorialSeen: settings.tutorialSeen };
      const v = validateSettings(next);
      if (!v.ok) return v;
      const changed =
        next.dataDir !== settings.dataDir ||
        next.gpuMemoryPercent !== settings.gpuMemoryPercent ||
        next.cpuThreads !== settings.cpuThreads;
      mkdirSync(dirname(deps.settingsFile), { recursive: true });
      saveSettings(deps.settingsFile, next);
      settings = { ...next };
      if (changed && engine) {
        await stopEngine();
        const s = await pushState(); // no longer ready while it restarts
        if (!s.needsInstall) await startEngine();
        await pushState();
      } else if (changed) {
        await pushState();
      }
      return { ok: true };
    },

    async markTutorialSeen(): Promise<void> {
      settings = { ...settings, tutorialSeen: true };
      mkdirSync(dirname(deps.settingsFile), { recursive: true });
      saveSettings(deps.settingsFile, settings);
    },

    chooseDataDir: () => deps.chooseFolder(),

    async engineRequest<T = unknown>(method: 'GET' | 'POST', path: string, body?: unknown): Promise<EngineResponse<T>> {
      if (typeof path !== 'string' || !path.startsWith('/') || path.includes('..') || path.includes('\\')) {
        return { status: 400, data: { error: 'Invalid engine path.' } as T };
      }
      if (method !== 'GET' && method !== 'POST') return { status: 400, data: { error: 'Invalid method.' } as T };
      if (engine?.state.status === 'starting') await starting; // the window is already open: answer as soon as it can
      if (!engine || engine.state.status !== 'ready') return { status: 503, data: { error: 'Engine is not running.' } as T };
      return engine.request<T>(method, path, body);
    },

    subscribe(runId: string, send: (e: unknown) => void): number {
      const id = nextSub++;
      if (engine?.state.status === 'ready') subs.set(id, engine.subscribe(runId, send));
      return id;
    },

    unsubscribe(id: number): void {
      subs.get(id)?.();
      subs.delete(id);
    },

    async downloadDataset(key: string): Promise<boolean> {
      const entry = deps.catalog().find((d) => d.key === key);
      if (!entry || downloads.has(key)) return false;
      const ac = new AbortController();
      downloads.set(key, ac);
      const send = (e: DatasetEvent) => deps.broadcast('dataset-event', e);
      const dir = join(paths().workshopDataDir, entry.folder);
      let last = 0;
      try {
        mkdirSync(dir, { recursive: true });
        await downloadFile(deps.fetch, entry.url, join(dir, `${key}${entry.ext}`), (receivedBytes, totalBytes) => {
          const now = Date.now();
          if (now - last < 250 && receivedBytes !== totalBytes) return;
          last = now;
          send({ key, type: 'progress', receivedBytes, totalBytes });
        }, ac.signal);
        send({ key, type: 'done' });
        return true;
      } catch (err) {
        if (ac.signal.aborted) send({ key, type: 'cancelled' });
        else send({ key, type: 'error', message: err instanceof Error ? err.message : String(err) });
        return false;
      } finally {
        downloads.delete(key);
      }
    },

    async cancelDownload(key: string): Promise<void> {
      downloads.get(key)?.abort();
    },

    /**
     * Download an open model's files one after another. A file is only complete once
     * downloadFile renames it from <file>.part, so a cut-off download never looks finished;
     * files that are already complete are kept and skipped.
     */
    async downloadOpenModel(key: string): Promise<boolean> {
      if (modelDownloads.has(key)) return false;
      const ac = new AbortController();
      modelDownloads.set(key, ac);
      const send = (e: DatasetEvent) => deps.broadcast('model-event', e);
      try {
        const res = engine?.state.status === 'ready'
          ? await engine.request<{ key: string; approx_bytes: number; files: { name: string; url: string }[] }[]>('GET', '/open-models')
          : null;
        const entry = Array.isArray(res?.data) ? res.data.find((m) => m.key === key) : undefined;
        if (!entry) {
          send({ key, type: 'error', message: res ? `Unknown open model '${key}'.` : 'Engine is not running.' });
          return false;
        }
        const dir = join(paths().workshopDataDir, 'models', key);
        mkdirSync(dir, { recursive: true });
        const base = deps.openModelBaseUrl?.() ?? null;
        let done = 0;
        let last = 0;
        for (const f of entry.files) {
          const dest = join(dir, basename(f.name));
          if (existsSync(dest)) {
            done += statSync(dest).size;
            continue;
          }
          const url = base && f.url.startsWith('https://huggingface.co') ? base + f.url.slice('https://huggingface.co'.length) : f.url;
          await downloadFile(deps.fetch, url, dest, (receivedBytes) => {
            const now = Date.now();
            if (now - last < 250) return;
            last = now;
            const received = done + receivedBytes;
            send({ key, type: 'progress', receivedBytes: received, totalBytes: Math.max(entry.approx_bytes, received) });
          }, ac.signal);
          done += statSync(dest).size;
        }
        send({ key, type: 'progress', receivedBytes: done, totalBytes: Math.max(entry.approx_bytes, done) });
        send({ key, type: 'done' });
        return true;
      } catch (err) {
        if (ac.signal.aborted) send({ key, type: 'cancelled' });
        else send({ key, type: 'error', message: err instanceof Error ? err.message : String(err) });
        return false;
      } finally {
        modelDownloads.delete(key);
      }
    },

    async cancelModelDownload(key: string): Promise<void> {
      modelDownloads.get(key)?.abort();
    },

    chooseTextSource: (kind: 'file' | 'folder') => deps.chooseTextSource(kind),

    chooseSharePath: (kind: SharePathKind, defaultName?: string) => deps.chooseSharePath(kind, defaultName),

    /** Stops downloads and the engine gracefully (used when the app quits). */
    shutdown: () => {
      for (const ac of [...downloads.values(), ...modelDownloads.values()]) ac.abort();
      return stopEngine();
    },

    /** For end-to-end tests only. */
    enginePid: () => engine?.pid,
  };
}

export type Handlers = ReturnType<typeof createHandlers>;
