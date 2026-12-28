import { join } from 'node:path';
import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, test } from 'vitest';
import { Logo } from '../../src/renderer/Logo';
import { windowIcon } from '../../src/main/app-icon';

test('the logo is one square SVG, two scraps of paper on the green mat, with no text element', () => {
  const svg = readFileSync('src/renderer/assets/logo.svg', 'utf8');
  expect(svg).toMatch(/viewBox="0 0 (\d+) \1"/);
  expect(svg).toContain('#12332c');
  expect(svg).toContain('#eaf0e2');
  expect(svg).not.toMatch(/<text/);
});

test('the app icon is a 1024 × 1024 PNG and every installer uses it', () => {
  const png = readFileSync('build/icon.png');
  expect(png.subarray(1, 4).toString()).toBe('PNG');
  expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([1024, 1024]);
  const cfg = JSON.parse(readFileSync('electron-builder.json', 'utf8'));
  expect(cfg.icon).toBe('build/icon.png');
});

test('the Logo component is hidden from screen readers and sized as asked', () => {
  const html = renderToStaticMarkup(createElement(Logo, { size: 28 }));
  expect(html).toContain('aria-hidden="true"');
  expect(html).toContain('class="logo"');
  expect(html).toMatch(/width:28px/);
  expect(html).toContain('<svg');
});

test('the logo sits on a 16-unit pixel grid, so it stays sharp at 16 and 32 px', () => {
  const svg = readFileSync('src/renderer/assets/logo.svg', 'utf8');
  expect(svg).toContain('viewBox="0 0 16 16"');
  for (const m of svg.matchAll(/\b(x|y|width|height)="([^"]+)"/g)) expect(Number.isInteger(Number(m[2])), m[0]).toBe(true);
});

test('on Linux the windows carry the icon themselves', () => {
  expect(windowIcon('linux', true, '/opt/app/resources', '/opt/app')).toBe(join('/opt/app/resources', 'icon.png'));
  expect(windowIcon('linux', false, '/x', '/src/app')).toBe(join('/src/app', 'build', 'icon.png'));
  expect(windowIcon('win32', true, '/x', '/y')).toBeUndefined();
  expect(windowIcon('darwin', true, '/x', '/y')).toBeUndefined();
  const cfg = JSON.parse(readFileSync('electron-builder.json', 'utf8'));
  expect(cfg.extraResources).toContainEqual({ from: 'build/icon.png', to: 'icon.png' });
});
