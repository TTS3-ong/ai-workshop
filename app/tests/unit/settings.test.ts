import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { describe, expect, test } from 'vitest';
import { appPaths, repoRootFromMain } from '../../src/main/paths';
import { defaultSettings, loadSettings, saveSettings, validateSettings } from '../../src/main/settings';

const tmp = () => mkdtempSync(join(tmpdir(), 'aiw-settings-'));

describe('settings', () => {
  test('defaults', () => {
    expect(defaultSettings('/u')).toEqual({ dataDir: join('/u', 'data'), gpuMemoryPercent: 90, cpuThreads: null, tutorialSeen: false });
  });

  test('missing file gives defaults', () => {
    const d = tmp();
    expect(loadSettings(join(d, 'settings.json'), d)).toEqual(defaultSettings(d));
  });

  test('save then load round-trips', () => {
    const d = tmp();
    const s = { dataDir: join(d, 'elsewhere'), gpuMemoryPercent: 50, cpuThreads: 2, tutorialSeen: true };
    saveSettings(join(d, 'settings.json'), s);
    expect(loadSettings(join(d, 'settings.json'), d)).toEqual(s);
  });

  test('corrupt file gives defaults', () => {
    const d = tmp();
    writeFileSync(join(d, 'settings.json'), '{not json');
    expect(loadSettings(join(d, 'settings.json'), d)).toEqual(defaultSettings(d));
  });

  test('out-of-range fields fall back one by one', () => {
    const d = tmp();
    writeFileSync(join(d, 'settings.json'), JSON.stringify({ dataDir: join(d, 'x'), gpuMemoryPercent: 500, cpuThreads: 'many', tutorialSeen: 'yes' }));
    expect(loadSettings(join(d, 'settings.json'), d)).toEqual({ dataDir: join(d, 'x'), gpuMemoryPercent: 90, cpuThreads: null, tutorialSeen: false });
  });

  test('save is atomic: no temp file left behind', () => {
    const d = tmp();
    saveSettings(join(d, 'settings.json'), defaultSettings(d));
    expect(JSON.parse(readFileSync(join(d, 'settings.json'), 'utf8')).gpuMemoryPercent).toBe(90);
    expect(() => readFileSync(join(d, 'settings.json.tmp'))).toThrow();
  });

  test('validation: percent range', () => {
    const r = validateSettings({ ...defaultSettings(tmp()), gpuMemoryPercent: 5 });
    expect(r).toMatchObject({ ok: false, field: 'gpuMemoryPercent' });
    expect(!r.ok && r.message).toContain('10');
  });

  test('validation: threads range', () => {
    expect(validateSettings({ ...defaultSettings(tmp()), cpuThreads: 0 })).toMatchObject({ ok: false, field: 'cpuThreads' });
    expect(validateSettings({ ...defaultSettings(tmp()), cpuThreads: 1 })).toEqual({ ok: true });
  });

  test('validation: relative data folder', () => {
    expect(validateSettings({ ...defaultSettings(tmp()), dataDir: 'relative/dir' })).toMatchObject({ ok: false, field: 'dataDir' });
  });

  test('validation: folder that cannot be created or written', () => {
    const d = tmp();
    writeFileSync(join(d, 'a-file'), 'x');
    const r = validateSettings({ ...defaultSettings(d), dataDir: join(d, 'a-file', 'sub') });
    expect(r).toMatchObject({ ok: false, field: 'dataDir' });
    expect(!r.ok && r.message).toContain("can't write");
  });

  test('validation: good settings create the folder', () => {
    const d = tmp();
    expect(validateSettings({ ...defaultSettings(d), dataDir: join(d, 'new', 'deep') })).toEqual({ ok: true });
  });
});

describe('appPaths', () => {
  const s = { dataDir: '/data', gpuMemoryPercent: 90, cpuThreads: null, tutorialSeen: false };

  test('linux, dev', () => {
    const p = appPaths(s, { resourcesPath: '/res', isPackaged: false, repoRoot: '/repo', platform: 'linux' });
    expect(p).toEqual({
      pythonDir: join('/data', 'python'),
      cacheDir: join('/data', 'cache'),
      engineDir: join('/data', 'engine'),
      venvDir: join('/data', 'engine', '.venv'),
      venvPython: join('/data', 'engine', '.venv', 'bin', 'python'),
      markerFile: join('/data', 'engine', 'engine.json'),
      workshopDataDir: join('/data', 'workshop'),
      engineSource: join('/repo', 'engine'),
      uvCandidates: ['uv'],
    });
  });

  test('windows, packaged', () => {
    const p = appPaths(s, { resourcesPath: '/res', isPackaged: true, repoRoot: '/repo', platform: 'win32' });
    expect(p.venvPython).toBe(join('/data', 'engine', '.venv', 'Scripts', 'python.exe'));
    expect(p.engineSource).toBe(join('/res', 'engine'));
    expect(p.uvCandidates).toEqual([join('/res', 'bin', 'uv.exe'), 'uv']);
  });
});

describe('repoRootFromMain', () => {
  test('finds the repository from the built main-process folder, however the app was started', () => {
    expect(repoRootFromMain(join('/x', 'app', 'out', 'main'))).toBe(resolve('/x'));
  });
});
