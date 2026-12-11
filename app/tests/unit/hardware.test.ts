import { describe, expect, test } from 'vitest';
import { chooseTorch, detectGpu, type GpuInfo } from '../../src/main/hardware';
import type { CommandRunner } from '../../src/main/runner';

const fake = (code: number, output: string): CommandRunner & { calls: string[][] } => {
  const calls: string[][] = [];
  const run = (async (cmd: string, args: string[]) => {
    calls.push([cmd, ...args]);
    return { code, output };
  }) as unknown as CommandRunner & { calls: string[][] };
  run.calls = calls;
  return run;
};

describe('detectGpu', () => {
  test('parses nvidia-smi', async () => {
    const run = fake(0, 'NVIDIA GeForce RTX 3060, 12288, 572.16, 8.6\n');
    expect(await detectGpu(run, 'win32', 'x64')).toEqual({
      kind: 'nvidia', name: 'NVIDIA GeForce RTX 3060', vramBytes: 12288 * 1024 ** 2, driverVersion: '572.16', computeCapability: 8.6,
    });
    expect(run.calls[0]).toEqual(['nvidia-smi', '--query-gpu=name,memory.total,driver_version,compute_cap', '--format=csv,noheader,nounits']);
  });

  test('a driver too old to report compute_cap is still detected (for the update-driver advice)', async () => {
    const calls: string[][] = [];
    const run = (async (cmd: string, args: string[]) => {
      calls.push([cmd, ...args]);
      return args[0].includes('compute_cap')
        ? { code: 2, output: 'Field "compute_cap" is not a valid field to query.' }
        : { code: 0, output: 'Quadro K2200, 4096, 470.1\n' };
    }) as unknown as CommandRunner;
    expect(await detectGpu(run, 'linux', 'x64')).toEqual({
      kind: 'nvidia', name: 'Quadro K2200', vramBytes: 4096 * 1024 ** 2, driverVersion: '470.1', computeCapability: null,
    });
  });

  test('no nvidia-smi means no GPU', async () => {
    expect(await detectGpu(fake(-1, 'not found'), 'linux', 'x64')).toEqual({ kind: 'none', name: null, vramBytes: null, driverVersion: null });
  });

  test('garbage output means no GPU', async () => {
    expect((await detectGpu(fake(0, 'weird'), 'linux', 'x64')).kind).toBe('none');
  });

  test('Apple Silicon without running anything', async () => {
    const run = fake(0, '');
    expect(await detectGpu(run, 'darwin', 'arm64')).toEqual({ kind: 'apple', name: 'Apple Silicon GPU', vramBytes: null, driverVersion: null });
    expect(run.calls).toEqual([]);
  });
});

describe('chooseTorch', () => {
  const none: GpuInfo = { kind: 'none', name: null, vramBytes: null, driverVersion: null };
  const nv = (driver: string): GpuInfo => ({ kind: 'nvidia', name: 'X', vramBytes: 1, driverVersion: driver });
  const PT = 'https://download.pytorch.org/whl/';

  test('Intel Mac is unsupported', () => {
    const c = chooseTorch(none, 'darwin', 'x64');
    expect(c).toMatchObject({ variant: 'cpu', indexUrl: null, supported: false });
    expect(c.note).toContain('Intel Macs are not supported');
  });
  test('Apple Silicon uses the default build', () => {
    expect(chooseTorch({ ...none, kind: 'apple' }, 'darwin', 'arm64')).toEqual({ variant: 'mps', indexUrl: null, supported: true, note: null });
  });
  test.each([
    ['580.10', 'cu130'], ['590.1', 'cu130'], ['575.0', 'cu128'], ['570.0', 'cu128'], ['565.3', 'cu126'], ['560.0', 'cu126'],
  ])('driver %s -> %s', (driver, variant) => {
    expect(chooseTorch(nv(driver), 'linux', 'x64')).toEqual({ variant, indexUrl: PT + variant, supported: true, note: null });
  });
  test('cards older than Turing get the CUDA 12.6 build even with a new driver', () => {
    const pascal: GpuInfo = { ...nv('580.10'), computeCapability: 6.1 };
    expect(chooseTorch(pascal, 'linux', 'x64')).toEqual({ variant: 'cu126', indexUrl: PT + 'cu126', supported: true, note: null });
    const turing: GpuInfo = { ...nv('580.10'), computeCapability: 7.5 };
    expect(chooseTorch(turing, 'linux', 'x64').variant).toBe('cu130');
  });
  test('old driver falls back to CPU with an explanation', () => {
    const c = chooseTorch(nv('559.9'), 'win32', 'x64');
    expect(c).toMatchObject({ variant: 'cpu', indexUrl: PT + 'cpu', supported: true });
    expect(c.note).toContain('560');
    expect(c.note).toContain('559.9');
  });
  test('no GPU on Linux/Windows uses the CPU build', () => {
    expect(chooseTorch(none, 'linux', 'x64')).toEqual({ variant: 'cpu', indexUrl: PT + 'cpu', supported: true, note: null });
  });
  test('override replaces the index', () => {
    expect(chooseTorch(none, 'linux', 'x64', 'https://pypi.org/simple').indexUrl).toBe('https://pypi.org/simple');
  });
});
