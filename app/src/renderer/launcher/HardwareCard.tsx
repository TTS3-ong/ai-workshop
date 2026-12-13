import type { LauncherState } from '../../shared/types';
import { formatGB } from '../format';

function gpuText(s: LauncherState): string {
  const hw = s.hardware as { device?: string; gpu_name?: string; vram_bytes?: number } | null;
  const device = hw?.device ?? (s.gpu.kind === 'nvidia' ? 'cuda' : s.gpu.kind === 'apple' ? 'mps' : 'cpu');
  if (device === 'cuda') {
    const name = hw?.gpu_name ?? s.gpu.name ?? 'NVIDIA GPU';
    return `${name} with ${formatGB(hw?.vram_bytes ?? s.gpu.vramBytes)} of video memory`;
  }
  if (device === 'mps') return 'Apple Silicon GPU';
  if (s.gpu.kind === 'amd') {
    const name = s.gpu.name ?? 'AMD GPU';
    return s.torch.variant.startsWith('rocm-')
      ? `${name} with ${formatGB(s.gpu.vramBytes)} of video memory`
      : `${name} (not usable for training, CPU will be used)`;
  }
  if (s.gpu.kind === 'nvidia') return `${s.gpu.name ?? 'NVIDIA GPU'} (not usable yet, CPU will be used)`;
  return 'No dedicated GPU (CPU will be used)';
}

export function HardwareCard({ state }: { state: LauncherState }) {
  const hw = state.hardware as { ram_bytes?: number; cpu_cores?: number; disk_free_bytes?: number } | null;
  const rows: [string, string][] = [
    ['Graphics', gpuText(state)],
    ['Memory', formatGB(hw?.ram_bytes ?? state.system.ramBytes)],
    ['Processor', `${hw?.cpu_cores ?? state.system.cpuCores} cores`],
    ['Free disk', formatGB(hw?.disk_free_bytes ?? state.system.diskFreeBytes)],
  ];
  return (
    <section className="machine" aria-label="Your computer">
      <h2>Your computer</h2>
      <dl>
        {rows.map(([k, v]) => (
          <div key={k} className="row">
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
