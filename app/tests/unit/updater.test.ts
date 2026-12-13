import { describe, expect, it } from 'vitest';
import { createUpdates, isNewer, type UpdaterLike } from '../../src/main/updater';
import type { UpdateState } from '../../src/shared/types';

function fakeUpdater(opts: {
  version?: string | null;
  checkError?: string;
  downloadError?: string;
  progress?: number[];
}) {
  const progress: ((p: { percent: number }) => void)[] = [];
  const calls: string[] = [];
  const u: UpdaterLike = {
    autoDownload: true,
    autoInstallOnAppQuit: true,
    async checkForUpdates() {
      calls.push('check');
      if (opts.checkError) throw new Error(opts.checkError);
      return opts.version ? { updateInfo: { version: opts.version } } : null;
    },
    async downloadUpdate() {
      calls.push('download');
      for (const percent of opts.progress ?? []) for (const cb of progress) cb({ percent });
      if (opts.downloadError) throw new Error(opts.downloadError);
      return [];
    },
    quitAndInstall() {
      calls.push('quitAndInstall');
    },
    on(_event, cb) {
      progress.push(cb);
      return u;
    },
  };
  return { u, calls };
}

function setup(updater: UpdaterLike | null, platform: NodeJS.Platform = 'win32') {
  const states: UpdateState[] = [];
  const calls: string[] = [];
  const opened: string[] = [];
  const updates = createUpdates({
    updater: () => updater,
    current: '0.2.0',
    platform,
    broadcast: (s) => states.push(s),
    beforeInstall: async () => {
      calls.push('beforeInstall');
    },
    openExternal: async (url) => {
      opened.push(url);
    },
  });
  return { updates, states, calls, opened };
}

describe('isNewer', () => {
  it('compares numeric x.y.z versions', () => {
    expect(isNewer('0.3.0', '0.2.0')).toBe(true);
    expect(isNewer('0.2.0', '0.2.0')).toBe(false);
    expect(isNewer('0.1.9', '0.2.0')).toBe(false);
    expect(isNewer('x', '0.2.0')).toBe(false);
    expect(isNewer('0.10.0', '0.9.0')).toBe(true);
  });
});

describe('createUpdates', () => {
  it('is unsupported without an updater', async () => {
    const { updates } = setup(null);
    expect(updates.state()).toEqual({ status: 'unsupported' });
    expect(await updates.check(true)).toEqual({ status: 'unsupported' });
  });

  it('offers a newer version, installable except on macOS', async () => {
    const win = setup(fakeUpdater({ version: '0.3.0' }).u, 'win32');
    expect(await win.updates.check(false)).toEqual({ status: 'available', current: '0.2.0', version: '0.3.0', canInstall: true });
    const mac = setup(fakeUpdater({ version: '0.3.0' }).u, 'darwin');
    expect(await mac.updates.check(false)).toMatchObject({ status: 'available', canInstall: false });
  });

  it('reports the latest version for the same version or no result', async () => {
    expect(await setup(fakeUpdater({ version: '0.2.0' }).u).updates.check(true)).toEqual({ status: 'latest', current: '0.2.0' });
    expect(await setup(fakeUpdater({ version: null }).u).updates.check(true)).toEqual({ status: 'latest', current: '0.2.0' });
  });

  it('keeps a failed automatic check silent and reports a failed manual check', async () => {
    const auto = setup(fakeUpdater({ checkError: 'offline' }).u);
    expect(await auto.updates.check(false)).toEqual({ status: 'idle', current: '0.2.0' });
    const manual = setup(fakeUpdater({ checkError: 'offline' }).u);
    expect(await manual.updates.check(true)).toEqual({ status: 'error', current: '0.2.0', message: 'offline', during: 'check' });
  });

  it('downloads with progress and ends ready', async () => {
    const { updates, states } = setup(fakeUpdater({ version: '0.3.0', progress: [40] }).u);
    await updates.check(false);
    await updates.download();
    expect(states).toContainEqual({ status: 'downloading', current: '0.2.0', version: '0.3.0', percent: 40 });
    expect(updates.state()).toEqual({ status: 'ready', current: '0.2.0', version: '0.3.0' });
  });

  it('reports a failed download', async () => {
    const { updates } = setup(fakeUpdater({ version: '0.3.0', downloadError: 'disk full' }).u);
    await updates.check(false);
    await updates.download();
    expect(updates.state()).toEqual({ status: 'error', current: '0.2.0', message: 'disk full', during: 'download' });
  });

  it('installs only when ready, after beforeInstall', async () => {
    const fake = fakeUpdater({ version: '0.3.0' });
    const { updates, calls } = setup(fake.u);
    await updates.check(false);
    await updates.install();
    expect(calls).toEqual([]);
    expect(fake.calls).not.toContain('quitAndInstall');
    await updates.download();
    await updates.install();
    expect(calls).toEqual(['beforeInstall']);
    expect(fake.calls.at(-1)).toBe('quitAndInstall');
  });

  it('runs beforeInstall before quitAndInstall', async () => {
    const order: string[] = [];
    const fake = fakeUpdater({ version: '0.3.0' });
    fake.u.quitAndInstall = () => order.push('quitAndInstall');
    const updates = createUpdates({
      updater: () => fake.u,
      current: '0.2.0',
      platform: 'linux',
      broadcast: () => {},
      beforeInstall: async () => {
        await new Promise((r) => setTimeout(r, 5));
        order.push('beforeInstall');
      },
      openExternal: async () => {},
    });
    await updates.check(false);
    await updates.download();
    await updates.install();
    expect(order).toEqual(['beforeInstall', 'quitAndInstall']);
  });

  it('opens the download page', async () => {
    const { updates, opened } = setup(fakeUpdater({}).u, 'darwin');
    await updates.openDownloadPage();
    expect(opened).toEqual(['https://github.com/TTS3-ong/ai-workshop-releases/releases/latest']);
  });

  it('turns off automatic download and install before checking', async () => {
    const fake = fakeUpdater({ version: '0.2.0' });
    const { updates } = setup(fake.u);
    await updates.check(false);
    expect(fake.u.autoDownload).toBe(false);
    expect(fake.u.autoInstallOnAppQuit).toBe(false);
  });

  it('broadcasts each state change', async () => {
    const { updates, states } = setup(fakeUpdater({ version: '0.3.0' }).u);
    await updates.check(true);
    expect(states.map((s) => s.status)).toEqual(['checking', 'available']);
  });
});
