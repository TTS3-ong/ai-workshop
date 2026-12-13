import { describe, expect, test } from 'vitest';
import { gfxForDevice, gfxFromTargetVersion, ROCM_INDEX } from '../../src/main/amd-gpus';
import { chooseTorch, detectGpu, WINDOWS_GPU_QUERY, type GpuInfo, type SysFs } from '../../src/main/hardware';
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

/** A fake /sys: list(dir) gives the direct children of dir among the files' paths. */
function fakeSysFs(files: Record<string, string>): SysFs {
  return {
    list(dir) {
      const prefix = dir.endsWith('/') ? dir : dir + '/';
      const names = Object.keys(files)
        .filter((f) => f.startsWith(prefix))
        .map((f) => f.slice(prefix.length).split('/')[0]);
      return [...new Set(names)];
    },
    read: (path) => files[path] ?? null,
  };
}

/** nvidia-smi fails; powershell.exe prints `ps` (or fails with psCode). */
function windowsRun(ps: string, psCode = 0): CommandRunner & { calls: string[][] } {
  const calls: string[][] = [];
  const run = (async (cmd: string, args: string[]) => {
    calls.push([cmd, ...args]);
    if (cmd === 'powershell.exe') return { code: psCode, output: ps };
    return { code: -1, output: 'not found' };
  }) as unknown as CommandRunner & { calls: string[][] };
  run.calls = calls;
  return run;
}

const adapter = (name: string, dev: string, memoryBytes: number | null, ven = '1002') => ({
  name, pnpDeviceId: `PCI\\VEN_${ven}&DEV_${dev}&SUBSYS_0E3B1002&REV_C8\\6&1`, memoryBytes,
});

describe('AMD chips', () => {
  test('PCI device IDs map to gfx targets', () => {
    expect(gfxForDevice('744C')).toBe('gfx1100');
    expect(gfxForDevice('67df')).toBeNull();
  });
  test('KFD gfx_target_version maps to a gfx target', () => {
    expect(gfxFromTargetVersion(110000)).toBe('gfx1100');
    expect(gfxFromTargetVersion(100300)).toBe('gfx1030');
    expect(gfxFromTargetVersion(110501)).toBe('gfx1151');
    expect(gfxFromTargetVersion(120001)).toBe('gfx1201');
    expect(gfxFromTargetVersion(0)).toBeNull();
  });
});

describe('detectGpu: AMD on Windows', () => {
  const xtx = adapter('AMD Radeon RX 7900 XTX', '744C', 25753026560);

  test('finds the card, its memory and its chip', async () => {
    const run = windowsRun(JSON.stringify([xtx]));
    expect(await detectGpu(run, 'win32', 'x64')).toEqual({
      kind: 'amd', name: 'AMD Radeon RX 7900 XTX', vramBytes: 25753026560, driverVersion: null, gfxTarget: 'gfx1100',
    });
    const encoded = Buffer.from(WINDOWS_GPU_QUERY, 'utf16le').toString('base64');
    expect(run.calls.at(-1)).toEqual([
      'powershell.exe', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', encoded,
    ]);
  });

  test('a graphics card beats the processor graphics', async () => {
    const run = windowsRun(JSON.stringify([adapter('AMD Radeon 780M Graphics', '15BF', 536870912), adapter('AMD Radeon RX 7800 XT', '747E', 17163091968)]));
    expect(await detectGpu(run, 'win32', 'x64')).toMatchObject({ name: 'AMD Radeon RX 7800 XT', gfxTarget: 'gfx1101' });
  });

  test('a supported card beats an unsupported one with more memory', async () => {
    const run = windowsRun(JSON.stringify([adapter('Radeon RX 580', '67DF', 8589934592), adapter('AMD Radeon RX 6500 XT', '743F', 4294967296)]));
    expect(await detectGpu(run, 'win32', 'x64')).toMatchObject({ name: 'AMD Radeon RX 6500 XT', gfxTarget: 'gfx1034' });
  });

  test('PowerShell progress or errors written around the JSON do not hide the card', async () => {
    const clixml = '#< CLIXML\n<Objs Version="1.1.0.1"><Obj S="progress" RefId="0"><TN RefId="0"><T>System.Management.Automation.PSCustomObject</T></TN></Obj></Objs>';
    const run = windowsRun(`${clixml}\n${JSON.stringify([xtx])}\n${clixml}`);
    expect(await detectGpu(run, 'win32', 'x64')).toMatchObject({ kind: 'amd', gfxTarget: 'gfx1100' });
    expect(WINDOWS_GPU_QUERY).toContain("$ProgressPreference = 'SilentlyContinue'");
  });

  test('processor graphics with little memory lose to a real card, even an unsupported one', async () => {
    const run = windowsRun(JSON.stringify([adapter('AMD Radeon(TM) Graphics', '164E', 536870912), adapter('Radeon RX 580', '67DF', 8589934592)]));
    expect(await detectGpu(run, 'win32', 'x64')).toMatchObject({ name: 'Radeon RX 580', gfxTarget: null });
  });

  test('a single adapter printed as an object is read too', async () => {
    expect(await detectGpu(windowsRun(JSON.stringify(xtx)), 'win32', 'x64')).toMatchObject({ gfxTarget: 'gfx1100' });
  });

  test('a card whose memory is not reported is still recognised', async () => {
    const run = windowsRun(JSON.stringify([adapter('AMD Radeon RX 7900 XTX', '744C', null)]));
    expect(await detectGpu(run, 'win32', 'x64')).toMatchObject({ kind: 'amd', vramBytes: null, gfxTarget: 'gfx1100' });
  });

  test('an AMD chip that is not in the table has no gfx target', async () => {
    const run = windowsRun(JSON.stringify([adapter('Radeon RX 580', '67DF', 8589934592)]));
    expect(await detectGpu(run, 'win32', 'x64')).toEqual({
      kind: 'amd', name: 'Radeon RX 580', vramBytes: 8589934592, driverVersion: null, gfxTarget: null,
    });
  });

  test.each([
    ['only Intel graphics', JSON.stringify([adapter('Intel(R) UHD Graphics', '9BC4', 1073741824, '8086')]), 0],
    ['PowerShell cannot start', '', -1],
    ['PowerShell prints junk', 'Get-CimInstance : Access denied', 0],
    ['no adapters', '[]', 0],
  ])('%s gives no GPU', async (_label, out, code) => {
    expect((await detectGpu(windowsRun(out as string, code as number), 'win32', 'x64')).kind).toBe('none');
  });

  test('an NVIDIA card wins and PowerShell is never asked', async () => {
    const run = fake(0, 'NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 572.16, 8.9\n');
    expect((await detectGpu(run, 'win32', 'x64')).kind).toBe('nvidia');
    expect(run.calls.some((c) => c[0] === 'powershell.exe')).toBe(false);
  });
});

describe('detectGpu: AMD on Linux', () => {
  const kfd = '/sys/class/kfd/kfd/topology/nodes';
  const files = {
    [`${kfd}/0/properties`]: 'cpu_cores_count 16\ngfx_target_version 0\nvendor_id 0\n',
    [`${kfd}/1/properties`]: 'gfx_target_version 110000\nvendor_id 4098\ndevice_id 29772\ndrm_render_minor 128\n',
    '/sys/class/drm/renderD128/device/mem_info_vram_total': '25753026560\n',
  };

  test('reads the chip and memory from sysfs', async () => {
    expect(await detectGpu(fake(-1, 'no nvidia-smi'), 'linux', 'x64', fakeSysFs(files))).toEqual({
      kind: 'amd', name: 'AMD Radeon graphics (gfx1100)', vramBytes: 25753026560, driverVersion: null, gfxTarget: 'gfx1100',
    });
  });

  test('uses the product name when the driver has one', async () => {
    const withName = { ...files, '/sys/class/drm/renderD128/device/product_name': 'AMD Radeon RX 7900 XTX\n' };
    expect(await detectGpu(fake(-1, ''), 'linux', 'x64', fakeSysFs(withName))).toMatchObject({ name: 'AMD Radeon RX 7900 XTX' });
  });

  test('no KFD folder means no GPU', async () => {
    expect((await detectGpu(fake(-1, ''), 'linux', 'x64', fakeSysFs({}))).kind).toBe('none');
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
  const amd = (gfxTarget: string | null, name = 'AMD Radeon RX 7900 XTX', vramBytes: number | null = 25753026560): GpuInfo => ({
    kind: 'amd', name, vramBytes, driverVersion: null, gfxTarget,
  });
  test('an AMD chip with less than 2 GB of video memory uses the CPU and says why', () => {
    expect(chooseTorch(amd('gfx1036', 'AMD Radeon(TM) Graphics', 536870912), 'win32', 'x64')).toEqual({
      variant: 'cpu', indexUrl: PT + 'cpu', supported: true,
      note: 'Your AMD card (AMD Radeon(TM) Graphics) has less than 2 GB of video memory, so training uses the processor (CPU).',
    });
  });
  test('an AMD card whose memory is unknown still gets AMD\'s build', () => {
    expect(chooseTorch(amd('gfx1100', 'AMD Radeon RX 7900 XTX', null), 'win32', 'x64').variant).toBe('rocm-gfx1100');
  });
  test.each(['win32', 'linux'] as const)('a supported AMD card on %s gets AMD\'s build', (platform) => {
    expect(chooseTorch(amd('gfx1100'), platform, 'x64')).toEqual({ variant: 'rocm-gfx1100', indexUrl: ROCM_INDEX, supported: true, note: null });
  });
  test.each([
    [null, 'Radeon RX 580'],
    ['gfx906', 'Radeon VII'],
  ])('an AMD chip AMD does not build for (%s) uses the CPU and says why', (gfx, name) => {
    const c = chooseTorch(amd(gfx, name), 'win32', 'x64');
    expect(c).toEqual({
      variant: 'cpu', indexUrl: PT + 'cpu', supported: true,
      note: `Your AMD card (${name}) isn't supported by AMD's PyTorch, so training uses the processor (CPU).`,
    });
  });
  test('override replaces the index', () => {
    expect(chooseTorch(none, 'linux', 'x64', 'https://pypi.org/simple').indexUrl).toBe('https://pypi.org/simple');
  });
});
