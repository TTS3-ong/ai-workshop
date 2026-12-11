import type { GpuInfo, TorchChoice } from '../shared/types';
import type { CommandRunner } from './runner';

export type { GpuInfo, TorchChoice };

const NONE: GpuInfo = { kind: 'none', name: null, vramBytes: null, driverVersion: null };
const PYTORCH_INDEX = 'https://download.pytorch.org/whl/';

/** Find the graphics card without needing PyTorch (it isn't installed yet). */
export async function detectGpu(run: CommandRunner, platform: NodeJS.Platform, arch: string): Promise<GpuInfo> {
  if (platform === 'darwin' && arch === 'arm64') {
    return { kind: 'apple', name: 'Apple Silicon GPU', vramBytes: null, driverVersion: null };
  }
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
  return { variant: 'cpu', indexUrl: PYTORCH_INDEX + 'cpu', supported: true, note: null };
}
