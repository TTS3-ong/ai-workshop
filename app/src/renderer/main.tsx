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
import { Workshop } from './workshop/Workshop';

function App() {
  const [quitting, setQuitting] = useState(false);
  useEffect(() => window.aiw.onQuitting(() => setQuitting(true)), []);
  return (
    <>
      {window.location.hash.startsWith('#/workshop') ? <Workshop /> : <Launcher />}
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
