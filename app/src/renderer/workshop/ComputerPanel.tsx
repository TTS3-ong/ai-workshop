import { ComputerStatus } from '../launcher/ComputerStatus';
import type { LauncherModel } from '../launcher/useLauncher';

/** "Your computer" from the menu: the hardware, what it can train, and the engine. */
export function ComputerPanel({ launcher, onClose }: { launcher: LauncherModel; onClose: () => void }) {
  return (
    <div className="overlay" role="dialog" aria-modal="true" aria-label="Your computer">
      <div className="sheet computer-sheet">
        <ComputerStatus launcher={launcher} />
        <div className="actions">
          <button onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}
