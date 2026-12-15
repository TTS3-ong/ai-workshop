import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/500.css';
import '@fontsource/ibm-plex-sans/600.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import '@fontsource/ibm-plex-mono/600.css';
import './styles.css';
import { Launcher } from './launcher/Launcher';
import { engineReady } from './launcher/ready';
import { useLauncher } from './launcher/useLauncher';
import { Workshop } from './workshop/Workshop';

function App() {
  const [quitting, setQuitting] = useState(false);
  useEffect(() => window.aiw.onQuitting(() => setQuitting(true)), []);
  const launcher = useLauncher();
  // Once the Workshop is shown it stays, so a restart of the engine doesn't throw away the choices made in it.
  const [entered, setEntered] = useState(false);
  const ready = engineReady(launcher);
  useEffect(() => {
    if (ready) setEntered(true);
  }, [ready]);
  return (
    <>
      {entered ? <Workshop launcher={launcher} /> : <Launcher launcher={launcher} />}
      {quitting && (
        <div className="quitting" role="status">
          Saving your progress…
        </div>
      )}
    </>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
