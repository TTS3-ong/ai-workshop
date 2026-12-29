import { resolve } from 'node:path';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

/** The phone app's page. It goes into the Android app's assets (android/). */
export default defineConfig({
  root: resolve(__dirname, 'src/phone'),
  base: './',
  plugins: [react()],
  build: { outDir: resolve(__dirname, '../android/app/src/main/assets'), emptyOutDir: true, target: 'chrome90' },
});
