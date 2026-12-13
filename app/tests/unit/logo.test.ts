import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, test } from 'vitest';
import { Logo } from '../../src/renderer/Logo';

test('the logo is one square SVG, white on near-black, with no text element', () => {
  const svg = readFileSync('src/renderer/assets/logo.svg', 'utf8');
  expect(svg).toMatch(/viewBox="0 0 (\d+) \1"/);
  expect(svg).toContain('#0a0a0a');
  expect(svg).toContain('#f2f2f2');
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
