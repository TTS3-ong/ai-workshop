import { readdirSync, readFileSync } from 'node:fs';
import type { GpuInfo, TorchChoice } from '../shared/types';
import { gfxForDevice, gfxFromTargetVersion, hasEnoughVram, isRocmTarget, ROCM_INDEX, rocmUsable } from './amd-gpus';
import type { CommandRunner } from './runner';

export type { GpuInfo, TorchChoice };

const NONE: GpuInfo = { kind: 'none', name: null, vramBytes: null, driverVersion: null };
const PYTORCH_INDEX = 'https://download.pytorch.org/whl/';

/** Read access to /sys (a fake in tests). Missing paths give [] and null. */
export interface SysFs {
  list(dir: string): string[];
  read(path: string): string | null;
}

export const realSysFs: SysFs = {
  list(dir) {
    try {
      return readdirSync(dir);
    } catch {
      return [];
    }
  },
  read(path) {
    try {
      return readFileSync(path, 'utf8');
    } catch {
      return null;
    }
  },
};

/**
 * Windows: the present display adapters (CIM) with their real memory size from the registry
 * (CIM's AdapterRAM stops at 4 GB). Prints a JSON array of { name, pnpDeviceId, memoryBytes }.
 */
export const WINDOWS_GPU_QUERY = [
  "$ErrorActionPreference = 'SilentlyContinue'",
  "$ProgressPreference = 'SilentlyContinue'",
  '$mem = @{}',
  "Get-ChildItem 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}' | ForEach-Object {",
  '  $p = Get-ItemProperty $_.PSPath',
  "  $k = [regex]::Match([string]$p.MatchingDeviceId, '(?i)ven_[0-9a-f]{4}&dev_[0-9a-f]{4}').Value.ToLower()",
  "  if ($k -and $p.'HardwareInformation.qwMemorySize') { $mem[$k] = $p.'HardwareInformation.qwMemorySize' }",
  '}',
  '$list = @(Get-CimInstance Win32_VideoController | ForEach-Object {',
  "  $k = [regex]::Match([string]$_.PNPDeviceID, '(?i)ven_[0-9a-f]{4}&dev_[0-9a-f]{4}').Value.ToLower()",
  '  [pscustomobject]@{ name = $_.Name; pnpDeviceId = $_.PNPDeviceID; memoryBytes = $mem[$k] }',
  '})',
  'ConvertTo-Json -InputObject $list -Compress',
].join('\n');

type AmdCard = { name: string; vramBytes: number | null; gfxTarget: string | null };

/** A supported chip first, then the most video memory: a graphics card beats the processor's graphics. */
function pickAmd(cards: AmdCard[]): GpuInfo {
  const best = [...cards].sort(
    (a, b) =>
      Number(rocmUsable(b)) - Number(rocmUsable(a)) ||
      Number(hasEnoughVram(b.vramBytes)) - Number(hasEnoughVram(a.vramBytes)) ||
      (b.vramBytes ?? 0) - (a.vramBytes ?? 0),
  )[0];
  return best ? { kind: 'amd', name: best.name, vramBytes: best.vramBytes, driverVersion: null, gfxTarget: best.gfxTarget } : NONE;
}

async function detectAmdWindows(run: CommandRunner): Promise<GpuInfo> {
  const encoded = Buffer.from(WINDOWS_GPU_QUERY, 'utf16le').toString('base64');
  const r = await run(
    'powershell.exe',
    ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', encoded],
    { timeoutMs: 20_000 },
  );
  if (r.code !== 0) return NONE;
  // PowerShell can write progress or error records around the JSON; take the JSON line itself.
  const json = r.output
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.startsWith('[') || l.startsWith('{'))
    .pop();
  if (!json) return NONE;
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch {
    return NONE;
  }
  const cards: AmdCard[] = [];
  for (const a of Array.isArray(parsed) ? parsed : [parsed]) {
    const m = /VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})/i.exec(String(a?.pnpDeviceId ?? ''));
    if (!m || m[1] !== '1002') continue;
    const mem = Number(a.memoryBytes);
    cards.push({
      name: typeof a.name === 'string' && a.name.trim() ? a.name.trim() : 'AMD Radeon graphics',
      vramBytes: a.memoryBytes != null && Number.isFinite(mem) && mem > 0 ? mem : null,
      gfxTarget: gfxForDevice(m[2]),
    });
  }
  return pickAmd(cards);
}

function detectAmdLinux(sysfs: SysFs): GpuInfo {
  const kfd = '/sys/class/kfd/kfd/topology/nodes';
  const cards: AmdCard[] = [];
  for (const node of sysfs.list(kfd)) {
    const props = new Map(
      (sysfs.read(`${kfd}/${node}/properties`) ?? '').split('\n').map((l) => l.trim().split(/\s+/) as [string, string]),
    );
    const gfxTarget = gfxFromTargetVersion(Number(props.get('gfx_target_version')));
    if (!gfxTarget || props.get('vendor_id') !== '4098') continue;
    const device = `/sys/class/drm/renderD${props.get('drm_render_minor')}/device`;
    const vram = Number(sysfs.read(`${device}/mem_info_vram_total`)?.trim());
    const product = sysfs.read(`${device}/product_name`)?.trim();
    cards.push({
      name: product || `AMD Radeon graphics (${gfxTarget})`,
      vramBytes: Number.isFinite(vram) && vram > 0 ? vram : null,
      gfxTarget,
    });
  }
  return pickAmd(cards);
}

/** Find the graphics card without needing PyTorch (it isn't installed yet). NVIDIA first, then AMD. */
export async function detectGpu(
  run: CommandRunner,
  platform: NodeJS.Platform,
  arch: string,
  sysfs: SysFs = realSysFs,
): Promise<GpuInfo> {
  if (platform === 'darwin' && arch === 'arm64') {
    return { kind: 'apple', name: 'Apple Silicon GPU', vramBytes: null, driverVersion: null };
  }
  const nvidia = await detectNvidia(run);
  if (nvidia.kind !== 'none') return nvidia;
  if (platform === 'win32') return detectAmdWindows(run);
  if (platform === 'linux') return detectAmdLinux(sysfs);
  return NONE;
}

async function detectNvidia(run: CommandRunner): Promise<GpuInfo> {
  const query = (fields: string) =>
    run('nvidia-smi', [`--query-gpu=${fields}`, '--format=csv,noheader,nounits'], { timeoutMs: 15_000 });
  let r = await query('name,memory.total,driver_version,compute_cap');
  if (r.code !== 0) r = await query('name,memory.total,driver_version'); // drivers older than ~510
  if (r.code !== 0) return NONE;
  const first = r.output.split(/\r?\n/).find((l) => l.trim().length) ?? '';
  const [name, mib, driver, cap] = first.split(',').map((s) => s.trim());
  const memory = Number(mib);
  if (!name || !driver || !Number.isFinite(memory) || !/^\d+(\.\d+)*$/.test(driver)) return NONE;
  const computeCapability = cap !== undefined && /^\d+\.\d+$/.test(cap) ? Number(cap) : null;
  return { kind: 'nvidia', name, vramBytes: memory * 1024 ** 2, driverVersion: driver, computeCapability };
}

/** "572.16" >= 570? Only the major number matters for these thresholds. */
function driverAtLeast(version: string, major: number): boolean {
  const [maj] = version.split('.').map(Number);
  return maj >= major;
}

/**
 * CUDA builds and the oldest NVIDIA driver each needs (first match wins).
 * Verify against pytorch.org/get-started on a real NVIDIA machine before each release.
 */
const CUDA_BUILDS: { variant: 'cu130' | 'cu128' | 'cu126'; minDriver: number }[] = [
  { variant: 'cu130', minDriver: 580 },
  { variant: 'cu128', minDriver: 570 },
  { variant: 'cu126', minDriver: 560 },
];
const OLDEST_DRIVER = 560;
/** CUDA 12.8+ builds no longer include kernels for cards older than Turing (compute capability 7.5). */
const NEWEST_BUILD_FOR_OLD_CARDS = 'cu126';

export function chooseTorch(gpu: GpuInfo, platform: NodeJS.Platform, arch: string, overrideIndexUrl?: string): TorchChoice {
  const choice = pick(gpu, platform, arch);
  return overrideIndexUrl ? { ...choice, indexUrl: overrideIndexUrl } : choice;
}

function pick(gpu: GpuInfo, platform: NodeJS.Platform, arch: string): TorchChoice {
  if (platform === 'darwin' && arch !== 'arm64') {
    return {
      variant: 'cpu',
      indexUrl: null,
      supported: false,
      note: 'Intel Macs are not supported: PyTorch no longer publishes builds for them.',
    };
  }
  if (platform === 'darwin') return { variant: 'mps', indexUrl: null, supported: true, note: null };
  if (gpu.kind === 'nvidia' && gpu.driverVersion) {
    const oldCard = gpu.computeCapability != null && gpu.computeCapability < 7.5;
    const builds = oldCard ? CUDA_BUILDS.filter((b) => b.variant === NEWEST_BUILD_FOR_OLD_CARDS) : CUDA_BUILDS;
    for (const b of builds) {
      if (driverAtLeast(gpu.driverVersion, b.minDriver)) {
        return { variant: b.variant, indexUrl: PYTORCH_INDEX + b.variant, supported: true, note: null };
      }
    }
    return {
      variant: 'cpu',
      indexUrl: PYTORCH_INDEX + 'cpu',
      supported: true,
      note:
        `Your NVIDIA driver (${gpu.driverVersion}) is too old for GPU training. ` +
        `Update it to version ${OLDEST_DRIVER} or newer to use your GPU; until then the CPU is used.`,
    };
  }
  if (gpu.kind === 'amd') {
    if (rocmUsable(gpu)) {
      return { variant: `rocm-${gpu.gfxTarget}`, indexUrl: ROCM_INDEX, supported: true, note: null };
    }
    if (isRocmTarget(gpu.gfxTarget)) {
      return {
        variant: 'cpu',
        indexUrl: PYTORCH_INDEX + 'cpu',
        supported: true,
        note: `Your AMD card (${gpu.name ?? 'AMD GPU'}) has less than 2 GB of video memory, so training uses the processor (CPU).`,
      };
    }
    return {
      variant: 'cpu',
      indexUrl: PYTORCH_INDEX + 'cpu',
      supported: true,
      note: `Your AMD card (${gpu.name ?? 'AMD GPU'}) isn't supported by AMD's PyTorch, so training uses the processor (CPU).`,
    };
  }
  return { variant: 'cpu', indexUrl: PYTORCH_INDEX + 'cpu', supported: true, note: null };
}
