import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/500.css';
import '@fontsource/ibm-plex-sans/600.css';
import './styles.css';
import { Launcher } from './launcher/Launcher';
import { Workshop } from './workshop/Workshop';

function App() {
  return window.location.hash.startsWith('#/workshop') ? <Workshop /> : <Launcher />;
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
