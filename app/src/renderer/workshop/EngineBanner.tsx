import { useEffect, useState } from 'react';
import type { EngineState } from '../../shared/types';

/** Shown while the engine is not running (crashed, restarting, stopped). */
export function EngineBanner() {
  const [engine, setEngine] = useState<EngineState['status'] | null>(null);
  useEffect(() => {
    void window.aiw.getLauncherState().then((s) => setEngine((cur) => cur ?? s.engine.status));
    return window.aiw.onLauncherState((s) => setEngine(s.engine.status));
  }, []);
  if (engine === null || engine === 'ready') return null;
  return (
    <div className="engine-banner" role="alert">
      <span>The engine is not running.</span>
      <button onClick={() => void window.aiw.showLauncher()}>Show launcher</button>
    </div>
  );
}
