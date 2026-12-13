// Renders src/renderer/assets/logo.svg to build/icon.png (1024 × 1024), the source of every installer's icon.
// Usage: npm run icon  (set CHROMIUM_PATH to a Chrome/Chromium executable if Playwright's own browser isn't installed)
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const app = join(dirname(fileURLToPath(import.meta.url)), '..');
const { chromium } = createRequire(import.meta.url)('playwright');
const svg = readFileSync(join(app, 'src/renderer/assets/logo.svg'), 'utf8');

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined });
const page = await browser.newPage({ viewport: { width: 1024, height: 1024 }, deviceScaleFactor: 1 });
await page.setContent(`<style>html,body{margin:0}svg{display:block;width:1024px;height:1024px}</style>${svg}`);
await page.screenshot({ path: join(app, 'build/icon.png'), omitBackground: false });
await browser.close();
console.log('wrote build/icon.png');
