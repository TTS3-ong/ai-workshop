import { useEffect, useState } from 'react';
import type { Settings } from '../../shared/types';
import { PhoneAccess } from './PhoneAccess';

export function SettingsPanel({ cpuCores, onClose }: { cpuCores: number; onClose: () => void }) {
  const [s, setS] = useState<Settings | null>(null);
  const [error, setError] = useState<{ field: string; message: string } | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    void window.aiw.getSettings().then(setS);
  }, []);
  if (!s) return null;

  const save = async () => {
    setSaving(true);
    const r = await window.aiw.saveSettings(s);
    setSaving(false);
    if (r.ok) onClose();
    else setError({ field: r.field, message: r.message });
  };
  const fieldError = (f: keyof Settings) =>
    error?.field === f ? (
      <p className="field-error" role="alert">
        {error.message}
      </p>
    ) : null;

  return (
    <div className="overlay" role="dialog" aria-modal="true" aria-label="Settings">
      <div className="sheet">
        <h2>Settings</h2>

        <div className="field">
          <span className="label" id="datadir-label">
            Data folder
          </span>
          <div className="path-row">
            <code aria-labelledby="datadir-label">{s.dataDir}</code>
            <button
              onClick={async () => {
                const dir = await window.aiw.chooseDataDir();
                if (dir) setS({ ...s, dataDir: dir });
              }}
            >
              Change…
            </button>
          </div>
          <p className="hint">Python, the engine, datasets and your models live here. Existing models stay in the old folder.</p>
          {fieldError('dataDir')}
        </div>

        <div className="field">
          <label htmlFor="gpu-mem">GPU memory the app may use: {s.gpuMemoryPercent}%</label>
          <input
            id="gpu-mem"
            type="range"
            min={10}
            max={100}
            step={5}
            value={s.gpuMemoryPercent}
            onChange={(e) => setS({ ...s, gpuMemoryPercent: Number(e.target.value) })}
          />
          <p className="hint">Lower it to keep room for games or other apps while training. On computers without a GPU this applies to RAM.</p>
          {fieldError('gpuMemoryPercent')}
        </div>

        <div className="field">
          <label htmlFor="cpu-threads">CPU threads</label>
          <select
            id="cpu-threads"
            value={s.cpuThreads === null ? 'auto' : String(s.cpuThreads)}
            onChange={(e) => setS({ ...s, cpuThreads: e.target.value === 'auto' ? null : Number(e.target.value) })}
          >
            <option value="auto">Auto</option>
            {Array.from({ length: cpuCores }, (_, i) => i + 1).map((n) => (
              <option key={n} value={String(n)}>
                {n}
              </option>
            ))}
          </select>
          {fieldError('cpuThreads')}
        </div>

        <PhoneAccess />

        <div className="actions">
          <button onClick={onClose}>Cancel</button>
          <button className="primary" onClick={save} disabled={saving}>
            Save
          </button>
        </div>
      </div>
    </div>
  );
}
