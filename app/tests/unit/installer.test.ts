import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { describe, expect, test } from 'vitest';
import { Installer, needsInstall, readMarker, VERIFY_SCRIPT, type InstallEvent } from '../../src/main/installer';
import { appPaths } from '../../src/main/paths';
import type { RunOptions } from '../../src/main/runner';
import { ROCM_INDEX } from '../../src/main/amd-gpus';
import { REQUIRED_ENGINE_VERSION, type TorchChoice } from '../../src/shared/types';

const CPU: TorchChoice = { variant: 'cpu', indexUrl: 'https://download.pytorch.org/whl/cpu', supported: true, note: null };
const VERIFY_OK = '{"torch": "2.9.0", "engine": "0.1.0", "cuda": false, "mps": false}';

type Call = { cmd: string; args: string[]; opts: RunOptions };

function setup(choice: TorchChoice = CPU, outcomes: Partial<Record<string, { code: number; output: string }>> = {}) {
  const dataDir = mkdtempSync(join(tmpdir(), 'aiw-inst-'));
  const paths = appPaths({ dataDir, gpuMemoryPercent: 90, cpuThreads: null, tutorialSeen: false }, { resourcesPath: '/res', isPackaged: false, repoRoot: '/repo', platform: 'linux' });
  const calls: Call[] = [];
  const stepOf = (cmd: string, args: string[]) =>
    cmd === paths.venvPython ? 'verify'
      : args[0] === 'python' ? 'python'
      : args[0] === 'venv' ? 'venv'
      : args.some((a) => a === 'torch' || a.startsWith('torch[')) ? 'torch'
      : 'engine';
  const run = async (cmd: string, args: string[], opts: RunOptions) => {
    calls.push({ cmd, args, opts });
    const step = stepOf(cmd, args);
    const o = outcomes[step] ?? { code: 0, output: step === 'verify' ? `some warning\n${VERIFY_OK}` : `${step} ok` };
    o.output.split('\n').forEach((l) => opts.onLine?.(l));
    return o;
  };
  const installer = new Installer({ run, uv: '/bin/uv', paths, choice });
  const events: InstallEvent[] = [];
  return { paths, calls, installer, events, onEvent: (e: InstallEvent) => events.push(e) };
}

const ROCM: TorchChoice = { variant: 'rocm-gfx1100', indexUrl: ROCM_INDEX, supported: true, note: null };

describe('Installer: AMD', () => {
  test("installs the card's build from AMD's index, with PyPI for everything else", async () => {
    const s = setup(ROCM, { verify: { code: 0, output: '{"torch": "2.11.0+rocm10.0.0", "engine": "0.1.0", "cuda": true, "mps": false}' } });
    expect(await s.installer.install(s.onEvent)).toBe(true);
    expect([s.calls[2].cmd, ...s.calls[2].args]).toEqual([
      '/bin/uv', 'pip', 'install', '--python', s.paths.venvPython, 'torch[device-gfx1100]',
      '--index-url', 'https://pypi.org/simple', '--extra-index-url', ROCM_INDEX,
    ]);
    expect(s.events).toContainEqual(expect.objectContaining({ type: 'step', step: 'torch', label: expect.stringContaining('Downloading PyTorch (rocm-gfx1100)') }));
    expect(readMarker(s.paths.markerFile)).toMatchObject({ variant: 'rocm-gfx1100', cuda: true });
  });

  test('a build that cannot use the card fails the check with AMD driver advice', async () => {
    const s = setup(ROCM);
    expect(await s.installer.install(s.onEvent)).toBe(false);
    expect(s.events.at(-1)).toMatchObject({
      type: 'error',
      step: 'verify',
      message:
        "PyTorch was installed but can't use your AMD GPU. Updating the AMD graphics driver usually fixes this. " +
        'On Linux, your user also needs to be in the render and video groups.',
    });
  });
});

describe('Installer', () => {
  test('happy path runs the five commands in order and writes the marker', async () => {
    const s = setup();
    expect(await s.installer.install(s.onEvent)).toBe(true);
    const env = { UV_PYTHON_INSTALL_DIR: s.paths.pythonDir, UV_NO_PROGRESS: '1' };
    expect(s.calls.map((c) => [c.cmd, ...c.args])).toEqual([
      ['/bin/uv', 'python', 'install', '3.12'],
      ['/bin/uv', 'venv', s.paths.venvDir, '--python', '3.12', '--python-preference', 'only-managed', '--clear'],
      ['/bin/uv', 'pip', 'install', '--python', s.paths.venvPython, 'torch', '--index-url', CPU.indexUrl],
      ['/bin/uv', 'pip', 'install', '--python', s.paths.venvPython, s.paths.engineSource],
      [s.paths.venvPython, '-c', expect.stringContaining('aiw_engine')],
    ]);
    for (const c of s.calls) expect(c.opts.env).toMatchObject(env);
    const steps = s.events.filter((e) => e.type === 'step');
    expect(steps.map((e) => e.type === 'step' && [e.step, e.index, e.total])).toEqual([
      ['python', 1, 5], ['venv', 2, 5], ['torch', 3, 5], ['engine', 4, 5], ['verify', 5, 5],
    ]);
    expect(s.events.at(-1)).toMatchObject({ type: 'done', marker: { variant: 'cpu', torchVersion: '2.9.0', engineVersion: '0.1.0', cuda: false, mps: false } });
    expect(readMarker(s.paths.markerFile)).toMatchObject({ variant: 'cpu', torchVersion: '2.9.0' });
    expect(s.events.some((e) => e.type === 'log' && e.line === 'torch ok')).toBe(true);
  });

  test('a failing step reports itself with at most 40 log lines and writes no marker', async () => {
    const log = Array.from({ length: 60 }, (_, i) => `line ${i}`).join('\n');
    const s = setup(CPU, { torch: { code: 1, output: log } });
    expect(await s.installer.install(s.onEvent)).toBe(false);
    const err = s.events.at(-1)!;
    expect(err).toMatchObject({ type: 'error', step: 'torch' });
    expect(err.type === 'error' && err.logTail.length).toBe(40);
    expect(err.type === 'error' && err.logTail.at(-1)).toBe('line 59');
    expect(existsSync(s.paths.markerFile)).toBe(false);
    expect(s.calls.length).toBe(3);
  });

  test('retry from a step skips the earlier steps', async () => {
    const s = setup();
    expect(await s.installer.install(s.onEvent, 'torch')).toBe(true);
    expect(s.calls[0].args).toContain('torch');
    expect(s.calls.length).toBe(3);
  });

  test('CUDA build that cannot see the GPU fails verify with driver advice', async () => {
    const cu: TorchChoice = { variant: 'cu128', indexUrl: 'https://download.pytorch.org/whl/cu128', supported: true, note: null };
    const s = setup(cu);
    expect(await s.installer.install(s.onEvent)).toBe(false);
    const err = s.events.at(-1)!;
    expect(err).toMatchObject({ type: 'error', step: 'verify' });
    expect(err.type === 'error' && err.message).toContain('NVIDIA driver');
  });

  test('every uv call keeps its download cache in the data folder and ignores user uv config', async () => {
    const s = setup();
    await s.installer.install(s.onEvent);
    for (const c of s.calls.filter((c) => c.cmd === '/bin/uv')) {
      expect(c.opts.env).toMatchObject({ UV_CACHE_DIR: s.paths.cacheDir, UV_NO_CONFIG: '1' });
    }
    expect(s.paths.cacheDir).toBe(join(dirname(s.paths.engineDir), 'cache'));
  });

  test('the final check reports no CUDA when the GPU is visible but cannot run a kernel', () => {
    const dir = mkdtempSync(join(tmpdir(), 'aiw-fake-torch-'));
    mkdirSync(join(dir, 'torch'));
    writeFileSync(join(dir, 'torch', '__init__.py'), [
      '__version__ = "9.9"',
      'class cuda:',
      '    @staticmethod',
      '    def is_available(): return True',
      'class backends:',
      '    class mps:',
      '        @staticmethod',
      '        def is_available(): return False',
      'def ones(*a, device="cpu"):',
      '    if device == "cuda": raise RuntimeError("CUDA error: no kernel image is available for execution on the device")',
      '    raise AssertionError("unused")',
    ].join('\n'));
    writeFileSync(join(dir, 'aiw_engine.py'), '__version__ = "0.1.0"\n');
    const r = spawnSync('python3', ['-c', VERIFY_SCRIPT], { env: { ...process.env, PYTHONPATH: dir }, encoding: 'utf8' });
    const line = r.stdout.trim().split('\n').at(-1) ?? '';
    expect(JSON.parse(line)).toMatchObject({ cuda: false });
  });

  test('Apple build that cannot use the GPU fails verify', async () => {
    const s = setup({ variant: 'mps', indexUrl: null, supported: true, note: null });
    expect(await s.installer.install(s.onEvent)).toBe(false);
    expect(s.events.at(-1)).toMatchObject({ type: 'error', step: 'verify' });
  });

  test('verify output without JSON is an error, not a crash', async () => {
    const s = setup(CPU, { verify: { code: 0, output: 'nothing useful' } });
    expect(await s.installer.install(s.onEvent)).toBe(false);
    expect(s.events.at(-1)).toMatchObject({ type: 'error', step: 'verify' });
  });

  test('reinstall deletes the old marker before rebuilding the venv', async () => {
    const s = setup(CPU, { venv: { code: 1, output: 'boom' } });
    mkdirSync(dirname(s.paths.markerFile), { recursive: true });
    writeFileSync(s.paths.markerFile, JSON.stringify({ variant: 'cu128', torchVersion: '1', engineVersion: '1', cuda: true, mps: false, installedAt: 'x' }));
    expect(await s.installer.install(s.onEvent)).toBe(false);
    expect(existsSync(s.paths.markerFile)).toBe(false);
  });

  test('no --index-url when the default index is used', async () => {
    const s = setup({ variant: 'mps', indexUrl: null, supported: true, note: null }, { verify: { code: 0, output: '{"torch": "2", "engine": "0.1.0", "cuda": false, "mps": true}' } });
    expect(await s.installer.install(s.onEvent)).toBe(true);
    expect(s.calls[2].args).not.toContain('--index-url');
  });

  test('marker JSON is written atomically and is valid', async () => {
    const s = setup();
    await s.installer.install(s.onEvent);
    expect(() => JSON.parse(readFileSync(s.paths.markerFile, 'utf8'))).not.toThrow();
    expect(existsSync(`${s.paths.markerFile}.tmp`)).toBe(false);
  });
});

describe('marker helpers', () => {
  test('readMarker: missing or invalid gives null', () => {
    const d = mkdtempSync(join(tmpdir(), 'aiw-m-'));
    expect(readMarker(join(d, 'none.json'))).toBeNull();
    writeFileSync(join(d, 'bad.json'), '{"variant": 3}');
    expect(readMarker(join(d, 'bad.json'))).toBeNull();
  });

  test('needsInstall: missing marker or an engine of another version', () => {
    const m = { variant: 'cpu', torchVersion: '2', engineVersion: REQUIRED_ENGINE_VERSION, cuda: false, mps: false, installedAt: 'x' };
    expect(needsInstall(null)).toBe(true);
    expect(needsInstall({ ...m, engineVersion: '0.1.0' })).toBe(true);
    expect(needsInstall(m)).toBe(false);
    // An app update reinstalls the engine only when this changes: it must match the engine it ships.
    const engineInit = readFileSync(join(__dirname, '../../../engine/src/aiw_engine/__init__.py'), 'utf8');
    expect(REQUIRED_ENGINE_VERSION).toBe(/__version__ = "([^"]+)"/.exec(engineInit)?.[1]);
  });
});
