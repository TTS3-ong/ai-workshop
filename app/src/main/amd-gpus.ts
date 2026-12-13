/** AMD graphics chips and AMD's PyTorch (ROCm) builds for them. */

/** AMD's stable package index for PyTorch with ROCm (Windows and Linux). */
export const ROCM_INDEX = 'https://stable.repo.amd.com/rocm/whl-next/';

/** Radeon gfx targets AMD builds and tests PyTorch for, on Linux and Windows (ROCm/TheRock SUPPORTED_GPUS.md). */
export const ROCM_TARGETS: readonly string[] = [
  'gfx1010', 'gfx1011', 'gfx1012',
  'gfx1030', 'gfx1031', 'gfx1032', 'gfx1033', 'gfx1034', 'gfx1035', 'gfx1036',
  'gfx1100', 'gfx1101', 'gfx1102', 'gfx1103',
  'gfx1150', 'gfx1151', 'gfx1152', 'gfx1153',
  'gfx1200', 'gfx1201',
];

/**
 * PCI device IDs (vendor 1002) by gfx target, from the codenames in the public PCI ID list
 * (github.com/pciutils/pciids: "Navi 31" → gfx1100 and so on). Used on Windows, where the
 * driver doesn't tell us the gfx target. USB, audio, PCIe-switch and SR-IOV functions are left out.
 */
const AMD_DEVICE_TARGETS: Record<string, string[]> = {
  gfx1010: ['7310', '7312', '7319', '731b', '731f'],
  gfx1011: ['7360', '7362'],
  gfx1012: ['7340', '7341', '7347', '734f'],
  gfx1030: ['73a1', '73a2', '73a3', '73a5', '73ab', '73ae', '73af', '73bf'],
  gfx1031: ['73c3', '73ce', '73df'],
  gfx1032: ['73e0', '73e1', '73e3', '73ef', '73ff'],
  gfx1033: ['163f'],
  gfx1034: ['7421', '7422', '7423', '7424', '743f'],
  gfx1035: ['164d', '1681'],
  gfx1036: ['164e', '13c0'],
  gfx1100: ['7448', '7449', '744a', '744b', '744c', '745e'],
  gfx1101: ['7460', '7461', '7470', '747e'],
  gfx1102: ['73f0', '7480', '7481', '7483', '7487', '7489', '748b', '7499', '749f'],
  gfx1103: ['15bf', '15c8', '164f', '1900', '1901'],
  gfx1150: ['150e'],
  gfx1151: ['1586'],
  gfx1152: ['1114'],
  gfx1153: ['1902'],
  gfx1200: ['7590'],
  gfx1201: ['7550', '7551'],
};

const BY_DEVICE = new Map(Object.entries(AMD_DEVICE_TARGETS).flatMap(([gfx, ids]) => ids.map((id) => [id, gfx] as const)));

/** The gfx target of an AMD PCI device ID (4 hex digits, any case), or null when it isn't known. */
export function gfxForDevice(deviceId: string): string | null {
  return BY_DEVICE.get(deviceId.toLowerCase()) ?? null;
}

/** Linux KFD's gfx_target_version (e.g. 110000) as a gfx target (gfx1100); 0 (a CPU node) gives null. */
export function gfxFromTargetVersion(v: number): string | null {
  if (!Number.isInteger(v) || v <= 0) return null;
  const major = Math.floor(v / 10000);
  const minor = Math.floor(v / 100) % 100;
  const step = v % 100;
  return `gfx${major}${minor}${step.toString(16)}`;
}

export const isRocmTarget = (gfx: string | null | undefined): boolean => gfx != null && ROCM_TARGETS.includes(gfx);

/** AMD's PyTorch needs at least this much video memory to be worth using; unknown memory counts as enough. */
export const MIN_AMD_VRAM_BYTES = 2 * 1024 ** 3;

export const hasEnoughVram = (vramBytes: number | null | undefined): boolean =>
  vramBytes == null || vramBytes >= MIN_AMD_VRAM_BYTES;

export const rocmUsable = (gpu: { gfxTarget?: string | null; vramBytes?: number | null }): boolean =>
  isRocmTarget(gpu.gfxTarget) && hasEnoughVram(gpu.vramBytes);
