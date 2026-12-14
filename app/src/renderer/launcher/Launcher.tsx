import { useState } from 'react';
import { ComputerStatus } from './ComputerStatus';
import { SettingsPanel } from './SettingsPanel';
import { UpdateBanner, UpdateCheck, UpdateNotes, useUpdates } from './UpdatePanel';
import type { LauncherModel } from './useLauncher';
import { Logo } from '../Logo';
import { TypedName } from './TypedName';

/** What the window shows before the Workshop: the check of the computer, the engine's install or its start. */
export function Launcher({ launcher }: { launcher: LauncherModel }) {
  const { state } = launcher;
  const [settingsOpen, setSettingsOpen] = useState(false);
  const updates = useUpdates();

  return (
    <main className="launcher">
      <header>
        <div>
          <h1>
            <Logo size={28} /> <TypedName text="AI Workshop" />
          </h1>
          <p className="tagline">Learn how language models are made by building your own.</p>
        </div>
        <div className="header-buttons">
          {state && !state.needsInstall && (
            <button className="link" onClick={() => setSettingsOpen(true)}>
              Settings
            </button>
          )}
          <button className="link" onClick={() => void window.aiw.quitApp()}>
            Quit AI Workshop
          </button>
        </div>
      </header>
      <UpdateBanner updates={updates} />
      <ComputerStatus launcher={launcher} />
      <div className="links">
        <UpdateCheck updates={updates} />
      </div>
      <UpdateNotes updates={updates} />
      {settingsOpen && state && (
        <SettingsPanel cpuCores={state.system.cpuCores} onClose={() => setSettingsOpen(false)} />
      )}
    </main>
  );
}
