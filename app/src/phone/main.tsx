import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource-variable/spline-sans/wght.css';
import '@fontsource-variable/spline-sans-mono/wght.css';
import '../renderer/styles.css';
import './phone.css';
import './native';
import { App } from './App';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
