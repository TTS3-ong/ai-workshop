import { existsSync, mkdirSync, statfsSync } from 'node:fs';
import { cpus, totalmem } from 'node:os';
import { dirname, isAbsolute, join } from 'node:path';
import type { DownloadableDataset } from '../shared/catalog';
import type {
  DatasetEvent, EngineMarker, EngineResponse, EngineState, InstallEvent, InstallStep, LauncherState, PresetSummary, Settings,
  ValidationResult,
} from '../shared/types';
import type { EngineOptions } from './engine';
import { downloadFile } from './download';
import { chooseTorch, detectGpu, type GpuInfo } from './hardware';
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
  /** Dev/test hooks from the environment. */
  env: { torchIndexUrl?: string; enginePython?: string };
  engineFactory: (o: EngineOptions) => EngineLike;
  installerFactory: (d: InstallerDeps) => { install(onEvent: (e: InstallEvent) => void, fromStep?: InstallStep): Promise<boolean> };
  chooseFolder: () => Promise<string | null>;
  openWorkshopWindow: () => Promise<void>;
  broadcast: (channel: 'launcher-state' | 'install-event' | 'dataset-event', payload: unknown) => void;
  fetch: typeof fetch;
  catalog: () => DownloadableDataset[];
  chooseTextSource: (kind: 'file' | 'folder') => Promise<string | null>;
}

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
  let engine: EngineLike | null = null;
  let installing = false;
  let nextSub = 1;
  const subs = new Map<number, () => void>();
  const downloads = new Map<string, AbortController>();

  const paths = () => appPaths(settings, deps.pathOptions);
  const devPython = deps.pathOptions.isPackaged ? undefined : deps.env.enginePython;

  async function getGpu(refresh = false): Promise<GpuInfo> {
    if (!gpu || refresh) gpu = await detectGpu(deps.run, deps.platform, deps.arch);
    return gpu;
  }

  function marker(choiceVariant: string): EngineMarker | null {
    if (devPython) {
      return { variant: choiceVariant, torchVersion: 'dev', engineVersion: 'dev', cuda: false, mps: false, installedAt: 'dev' };
    }
    return readMarker(paths().markerFile);
  }

  async function launcherState(refreshGpu = false): Promise<LauncherState> {
    const g = await getGpu(refreshGpu);
    const torch = chooseTorch(g, deps.platform, deps.arch, deps.env.torchIndexUrl);
    const m = marker(torch.variant);
    const ready = engine?.state.status === 'ready';
    const hardware = ready ? (await engine!.request<Record<string, unknown>>('GET', '/hardware')).data : null;
    const presets = ready ? (await engine!.request<PresetSummary[]>('GET', '/presets')).data : null;
    return {
      gpu: g,
      torch,
      marker: m,
      system: { ramBytes: totalmem(), cpuCores: cpus().length, diskFreeBytes: diskFree(settings.dataDir) },
      needsInstall: torch.supported ? needsInstall(m) : true,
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
    await e.start();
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
      const s = await launcherState();
      if (!s.needsInstall && !engine) {
        await startEngine();
      }
      return pushState();
    },

    async installEngine(fromStep?: InstallStep): Promise<boolean> {
      if (installing) return false;
      installing = true;
      try {
        await stopEngine();
        const torch = chooseTorch(await getGpu(), deps.platform, deps.arch, deps.env.torchIndexUrl);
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

    async saveSettings(next: Settings): Promise<ValidationResult> {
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

    chooseDataDir: () => deps.chooseFolder(),

    async engineRequest<T = unknown>(method: 'GET' | 'POST', path: string, body?: unknown): Promise<EngineResponse<T>> {
      if (typeof path !== 'string' || !path.startsWith('/') || path.includes('..') || path.includes('\\')) {
        return { status: 400, data: { error: 'Invalid engine path.' } as T };
      }
      if (method !== 'GET' && method !== 'POST') return { status: 400, data: { error: 'Invalid method.' } as T };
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

    openWorkshop: () => deps.openWorkshopWindow(),

    async downloadDataset(key: string): Promise<boolean> {
      const entry = deps.catalog().find((d) => d.key === key);
      if (!entry || downloads.has(key)) return false;
      const ac = new AbortController();
      downloads.set(key, ac);
      const send = (e: DatasetEvent) => deps.broadcast('dataset-event', e);
      const dir = join(paths().workshopDataDir, 'datasets');
      let last = 0;
      try {
        mkdirSync(dir, { recursive: true });
        await downloadFile(deps.fetch, entry.url, join(dir, `${key}.txt`), (receivedBytes, totalBytes) => {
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

    chooseTextSource: (kind: 'file' | 'folder') => deps.chooseTextSource(kind),

    /** Stops downloads and the engine gracefully (used when the app quits). */
    shutdown: () => {
      for (const ac of downloads.values()) ac.abort();
      return stopEngine();
    },

    /** For end-to-end tests only. */
    enginePid: () => engine?.pid,
  };
}

export type Handlers = ReturnType<typeof createHandlers>;
