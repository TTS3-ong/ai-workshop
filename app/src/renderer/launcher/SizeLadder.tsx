import type { PresetSummary } from '../../shared/types';
import { formatParams } from '../format';

/** The five model sizes as a staircase, filled up to what this computer can train. */
export function SizeLadder({ presets }: { presets: PresetSummary[] }) {
  return (
    <ol className="ladder" aria-label="Model sizes">
      {presets.map((p, i) => (
        <li
          key={p.key}
          className={`step fit-${p.fit.status}`}
          style={{ ['--h' as string]: `${16 + i * 13}px` }}
          title={`${p.name}: ${formatParams(p.params)} parameters, ${p.fit.reason}`}
        >
          <span className="bar" />
          <span className="name">
            {p.name} <span className="params">{formatParams(p.params)}</span>
          </span>
        </li>
      ))}
    </ol>
  );
}
