import { useEffect, useState } from 'react';
import type { UpdateState } from '../../shared/types';

/** The app's update state, kept in step with the main process. */
export function useUpdates() {
  const [state, setState] = useState<UpdateState>({ status: 'unsupported' });
  const [checkedByUser, setCheckedByUser] = useState(false);

  useEffect(() => {
    const off = window.aiw.onUpdateState(setState);
    void window.aiw.getUpdateState().then(setState);
    return off;
  }, []);

  const check = async () => {
    setCheckedByUser(true);
    setState(await window.aiw.checkForUpdates());
  };
  return { state, checkedByUser, check };
}

type Updates = ReturnType<typeof useUpdates>;

/** The banner at the top of the window: a new version, its download, or what went wrong. */
export function UpdateBanner({ updates }: { updates: Updates }) {
  const s = updates.state;
  let content: React.ReactNode = null;
  if (s.status === 'available') {
    content = (
      <>
        <p>
          Version {s.version} is available. You have {s.current}.
        </p>
        {s.canInstall ? (
          <button className="primary" onClick={() => window.aiw.downloadUpdate()}>
            Download and install
          </button>
        ) : (
          <>
            <p className="muted">Download the new version and replace the app with it.</p>
            <button className="primary" onClick={() => window.aiw.openDownloadPage()}>
              Open the download page
            </button>
          </>
        )}
      </>
    );
  } else if (s.status === 'downloading') {
    content = (
      <>
        <p>Downloading version {s.version}…</p>
        <progress aria-label="Update download" max={100} value={s.percent} />
      </>
    );
  } else if (s.status === 'ready') {
    content = (
      <>
        <p>Version {s.version} is ready to install. AI Workshop will close, install it and start again.</p>
        <button className="primary" onClick={() => window.aiw.installUpdate()}>
          Restart and install
        </button>
      </>
    );
  } else if (s.status === 'error' && s.during === 'check') {
    content = <p className="error-text">Couldn't check for updates: {s.message}</p>;
  } else if (s.status === 'error') {
    content = (
      <>
        <p className="error-text">The update could not be downloaded: {s.message}</p>
        <button onClick={() => window.aiw.downloadUpdate()}>Try again</button>
      </>
    );
  }
  if (!content) return null;
  return (
    <section className="notice update" aria-label="Update">
      {content}
    </section>
  );
}

/** "Check for updates", its result, and the note that the app checks GitHub at start. */
export function UpdateCheck({ updates }: { updates: Updates }) {
  const s = updates.state;
  const checking = s.status === 'checking';
  return (
    <button className="link" onClick={updates.check} disabled={checking}>
      {checking ? 'Checking for updates…' : 'Check for updates'}
    </button>
  );
}

/** What a check the user started found, when there is nothing to install. */
export function UpdateResult({ updates }: { updates: Updates }) {
  const s = updates.state;
  if (!updates.checkedByUser) return null;
  if (s.status === 'latest') return <p className="muted">You have the latest version ({s.current}).</p>;
  if (s.status === 'unsupported') return <p className="muted">Updates are only available in the installed app.</p>;
  return null;
}

export function UpdateNotes({ updates }: { updates: Updates }) {
  const s = updates.state;
  return (
    <>
      <UpdateResult updates={updates} />
      {s.status !== 'unsupported' && (
        <p className="muted">AI Workshop checks GitHub for a new version when it starts.</p>
      )}
    </>
  );
}
