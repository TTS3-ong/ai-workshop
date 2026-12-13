import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { expect, test } from 'vitest';
import { pathMark } from '../../src/renderer/workshop/path-mark';

const APP = join(__dirname, '..', '..');
const RENDERER = join(APP, 'src', 'renderer');
const css = readFileSync(join(RENDERER, 'styles.css'), 'utf8');

const OLD_COLOURS = ['#151b26', '#1d2533', '#2b3546', '#e7eaf0', '#8d97a8', '#f0b54a', '#5a4a2a', '#cdd3dd', '#f5c46b', '#1a1407'];

function rootVars(source: string): Record<string, string> {
  const block = /:root\s*\{([^}]*)\}/.exec(source)?.[1] ?? '';
  const vars: Record<string, string> = {};
  for (const m of block.matchAll(/(--[a-z-]+)\s*:\s*([^;]+);/g)) vars[m[1]] = m[2].trim().toLowerCase();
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

test('the palette is near-black, white and grey', () => {
  expect(rootVars(css)).toMatchObject({
    '--ink': '#0a0a0a',
    '--panel': '#141414',
    '--raise': '#222222',
    '--line': '#2e2e2e',
    '--text': '#f2f2f2',
    '--muted': '#8f8f8f',
    '--dim': '#5e5e5e',
    '--error': '#ec7d6e',
  });
  expect(css).toMatch(/color-scheme:\s*dark/);
});

test('text stays readable on every surface', () => {
  const v = rootVars(css);
  for (const fg of ['--text', '--muted']) {
    for (const bg of ['--ink', '--panel', '--raise']) expect(contrast(v[fg], v[bg]), `${fg} on ${bg}`).toBeGreaterThanOrEqual(4.5);
  }
  for (const bg of ['--ink', '--panel']) expect(contrast(v['--error'], v[bg]), `--error on ${bg}`).toBeGreaterThanOrEqual(4.5);
  expect(contrast('#000000', '#ffffff')).toBeGreaterThanOrEqual(4.5);
});

test('amber and the old blue-grey colours are gone', () => {
  for (const f of rendererFiles()) {
    const s = readFileSync(f, 'utf8').toLowerCase();
    expect(s, f).not.toContain('amber');
    for (const old of OLD_COLOURS) expect(s, `${f} ${old}`).not.toContain(old);
  }
});

test('nothing has rounded corners', () => {
  for (const m of css.matchAll(/border(-[a-z]+)*-radius:\s*([^;]+);/g)) expect(m[0]).toMatch(/:\s*0;$/);
  for (const f of rendererFiles()) {
    for (const m of readFileSync(f, 'utf8').matchAll(/\brx=\{?"?([\d.]+)/g)) expect(Number(m[1]), f).toBe(0);
  }
});

test('the main button is white with black text and still dims when disabled', () => {
  expect(rule(css, 'button.primary')).toMatch(/background:\s*#ffffff/);
  expect(rule(css, 'button.primary')).toMatch(/color:\s*#000000/);
  expect(css).toMatch(/button:disabled\s*\{[^}]*opacity:/);
});

test('the old highlights still stand out', () => {
  expect(rule(css, 'mark')).toMatch(/background:\s*var\(--raise\)/);
});

test('the path marks the current step, finished steps and the rest', () => {
  expect(pathMark(true, false)).toBe('[-]');
  expect(pathMark(true, true)).toBe('[-]');
  expect(pathMark(false, true)).toBe('[x]');
  expect(pathMark(false, false)).toBe('[ ]');
});

test('neighbouring token chips are easy to tell apart', () => {
  expect(rule(css, '.tokens li.even')).toMatch(/background:\s*var\(--line\)/);
  expect(rule(css, '.tokens li.odd')).toMatch(/box-shadow:\s*inset 0 0 0 1px var\(--muted\)/);
});

test('other buttons are near-black with a thin grey border', () => {
  expect(rule(css, 'button')).toMatch(/background:\s*var\(--ink\)/);
  expect(rule(css, 'button')).toMatch(/border:\s*1px solid var\(--line\)/);
});

test('see-through backgrounds are grey, not tinted', () => {
  for (const m of css.matchAll(/rgba\(\s*(\d+),\s*(\d+),\s*(\d+)/g)) expect(new Set([m[1], m[2], m[3]]).size, m[0]).toBe(1);
});
