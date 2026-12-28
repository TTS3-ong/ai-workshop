import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { expect, test } from 'vitest';

const APP = join(__dirname, '..', '..');
const RENDERER = join(APP, 'src', 'renderer');
const css = readFileSync(join(RENDERER, 'styles.css'), 'utf8');

const OLD_COLOURS = ['#151b26', '#1d2533', '#2b3546', '#e7eaf0', '#8d97a8', '#f0b54a', '#5a4a2a', '#cdd3dd', '#f5c46b', '#1a1407', '#0a0a0a', '#141414', '#2e2e2e', '#8f8f8f'];

function rootVars(source: string): Record<string, string> {
  const block = /:root\s*\{([^}]*)\}/.exec(source)?.[1] ?? '';
  const vars: Record<string, string> = {};
  for (const m of block.matchAll(/(--[a-z0-9-]+)\s*:\s*([^;]+);/g)) vars[m[1]] = m[2].trim().toLowerCase();
  return vars;
}

/** The declarations of the first rule whose selector list is exactly `selector`. */
function rule(source: string, selector: string): string {
  for (const m of source.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/([^{}]+)\{([^}]*)\}/g)) {
    if (m[1].trim() === selector) return m[2];
  }
  return '';
}

function luminance(hex: string): number {
  const n = hex.replace('#', '');
  const [r, g, b] = [0, 2, 4].map((i) => {
    const c = parseInt(n.slice(i, i + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

function rendererFiles(dir = RENDERER): string[] {
  return readdirSync(dir).flatMap((name) => {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) return rendererFiles(p);
    return /\.(css|ts|tsx)$/.test(name) ? [p] : [];
  });
}

test('the palette is a green cutting mat, paper and one yellow', () => {
  expect(rootVars(css)).toMatchObject({
    '--mat': '#12332c',
    '--well': '#0c2620',
    '--sheet': '#1a4239',
    '--raise': '#24564a',
    '--text': '#eef4ee',
    '--muted': '#a6c1b6',
    '--dim': '#7b9a90',
    '--error': '#ffa08c',
    '--blade': '#ffd54a',
    '--paper': '#eaf0e2',
    '--ink': '#10241f',
  });
  expect(css).toMatch(/color-scheme:\s*dark/);
});

test('text stays readable on every surface', () => {
  const v = rootVars(css);
  const readable = (fg: string, surfaces: string[]) => {
    for (const bg of surfaces) expect(contrast(v[fg], v[bg]), `${fg} on ${bg}`).toBeGreaterThanOrEqual(4.5);
  };
  readable('--text', ['--mat', '--well', '--sheet', '--raise']);
  readable('--muted', ['--mat', '--well', '--sheet']);
  readable('--error', ['--mat', '--well', '--sheet']);
  readable('--ink', ['--paper', '--scrap-1', '--scrap-2', '--scrap-3', '--scrap-4']);
  readable('--ink-muted', ['--paper']);
  readable('--ink-error', ['--paper']);
});

test('the colours of the earlier looks are gone', () => {
  for (const f of rendererFiles()) {
    const s = readFileSync(f, 'utf8').toLowerCase();
    expect(s, f).not.toContain('amber');
    for (const old of OLD_COLOURS) expect(s, `${f} ${old}`).not.toContain(old);
  }
});

test('the main button is paper with dark ink and still dims when disabled', () => {
  expect(rule(css, 'button.primary')).toMatch(/background:\s*var\(--paper\)/);
  expect(rule(css, 'button.primary')).toMatch(/color:\s*var\(--ink\)/);
  expect(css).toMatch(/button:disabled\s*\{[^}]*opacity:/);
});

test('other buttons lie on the mat with a thin border', () => {
  expect(rule(css, 'button')).toMatch(/background:\s*var\(--sheet\)/);
  expect(rule(css, 'button')).toMatch(/border:\s*1px solid var\(--line\)/);
});

test('trained words stand out like a highlighter on paper', () => {
  expect(rule(css, 'mark')).toMatch(/background:\s*var\(--scrap-1\)/);
  expect(rule(css, 'mark')).toMatch(/color:\s*var\(--ink\)/);
});

test('the path marks the current step, finished steps and locked ones', () => {
  expect(css).toMatch(/\.path li\.current::after[^{]*\{[^}]*background:\s*var\(--blade\)/);
  expect(rule(css, '.path li.done .num')).toMatch(/var\(--paper\)/);
  expect(rule(css, '.path li.locked :is(.title, .num)')).toMatch(/color:\s*var\(--dim\)/);
});

test('neighbouring tokens are scraps of different colours', () => {
  const v = rootVars(css);
  expect(rule(css, '.tokens .tok')).toMatch(/background:\s*var\(--scrap-1\)/);
  expect(rule(css, '.tokens li:nth-child(4n + 2) .tok')).toMatch(/background:\s*var\(--scrap-2\)/);
  expect(rule(css, '.tokens li:nth-child(4n + 3) .tok')).toMatch(/background:\s*var\(--scrap-3\)/);
  expect(rule(css, '.tokens li:nth-child(4n) .tok')).toMatch(/background:\s*var\(--scrap-4\)/);
  expect(new Set([1, 2, 3, 4].map((n) => v[`--scrap-${n}`])).size).toBe(4);
});
