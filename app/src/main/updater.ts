import type { UpdateState } from '../shared/types';

/** The public repository that holds the installers and the update information. */
export const RELEASES = { owner: 'TTS3-ong', repo: 'ai-workshop-releases' } as const;
export const DOWNLOAD_PAGE = `https://github.com/${RELEASES.owner}/${RELEASES.repo}/releases/latest`;

/** True when both are plain x.y.z versions and candidate is higher. */
export function isNewer(candidate: string, current: string): boolean {
  const parse = (v: string) => (/^\d+\.\d+\.\d+$/.test(v) ? v.split('.').map(Number) : null);
  const a = parse(candidate);
  const b = parse(current);
  if (!a || !b) return false;
  for (let i = 0; i < 3; i++) if (a[i] !== b[i]) return a[i] > b[i];
  return false;
}

/** The part of electron-updater's autoUpdater this app uses (a fake in tests). */
export interface UpdaterLike {
  autoDownload: boolean;
  autoInstallOnAppQuit: boolean;
  checkForUpdates(): Promise<{ updateInfo: { version: string } } | null>;
  downloadUpdate(): Promise<unknown>;
  quitAndInstall(): void;
  on(event: 'download-progress', cb: (p: { percent: number }) => void): unknown;
}

export interface UpdateDeps {
  /** null: updates are not available (a development build). */
  updater: () => UpdaterLike | null;
  current: string;
  platform: NodeJS.Platform;
  broadcast: (s: UpdateState) => void;
  /** Stops the engine before the installer starts. */
  beforeInstall: () => Promise<void>;
  openExternal: (url: string) => Promise<void>;
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function createUpdates(deps: UpdateDeps) {
  const { current } = deps;
  let state: UpdateState = { status: 'idle', current };
  let listening: UpdaterLike | null = null;
  /** The version being downloaded, so "Try again" after a failed download knows what to fetch. */
  let lastVersion: string | null = null;

  function set(s: UpdateState): UpdateState {
    state = s;
    deps.broadcast(s);
    return s;
  }

  /** The updater, with this controller's settings and progress listener applied. */
  function updater(): UpdaterLike | null {
    const u = deps.updater();
    if (!u) return null;
    u.autoDownload = false;
    u.autoInstallOnAppQuit = false;
    if (listening !== u) {
      listening = u;
      u.on('download-progress', (p) => {
        if (state.status === 'downloading') set({ ...state, percent: p.percent });
      });
    }
    return u;
  }

  return {
    state: (): UpdateState => (deps.updater() ? state : { status: 'unsupported' }),

    async check(manual: boolean): Promise<UpdateState> {
      const u = updater();
      if (!u) return { status: 'unsupported' };
      if (state.status === 'checking' || state.status === 'downloading' || state.status === 'ready') return state;
      set({ status: 'checking', current });
      try {
        const r = await u.checkForUpdates();
        const version = r?.updateInfo.version;
        if (version && isNewer(version, current)) {
          return set({ status: 'available', current, version, canInstall: deps.platform !== 'darwin' });
        }
        return set({ status: 'latest', current });
      } catch (e) {
        return set(manual ? { status: 'error', current, message: message(e), during: 'check' } : { status: 'idle', current });
      }
    },

    async download(): Promise<void> {
      const u = updater();
      if (!u) return;
      const version =
        state.status === 'available' ? state.version
        : state.status === 'error' && state.during === 'download' ? lastVersion
        : null;
      if (!version) return;
      lastVersion = version;
      set({ status: 'downloading', current, version, percent: 0 });
      try {
        await u.downloadUpdate();
        set({ status: 'ready', current, version });
      } catch (e) {
        set({ status: 'error', current, message: message(e), during: 'download' });
      }
    },

    async install(): Promise<void> {
      const u = updater();
      if (!u || state.status !== 'ready') return;
      await deps.beforeInstall();
      u.quitAndInstall();
    },

    openDownloadPage: () => deps.openExternal(DOWNLOAD_PAGE),
  };
}
