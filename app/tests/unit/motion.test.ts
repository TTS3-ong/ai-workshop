import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, test } from 'vitest';
import { CutName } from '../../src/renderer/launcher/CutName';
import { Installing } from '../../src/renderer/launcher/SetupPanel';

const css = readFileSync('src/renderer/styles.css', 'utf8');

test('the pieces of the name are hidden from screen readers, the full name is not', () => {
  const html = renderToStaticMarkup(createElement(CutName));
  expect(html).toMatch(/<span class="visually-hidden">AI Workshop<\/span>/);
  expect([...html.matchAll(/<span aria-hidden="true" class="piece">([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['AI', 'Work', 'shop']);
});

test('the step fade, the pressed button and the cut are CSS that reduced motion switches off', () => {
  expect(css).toMatch(/\.step-enter\s*\{[^}]*animation:\s*step-enter 120ms/);
  expect(css.indexOf('button.primary:active:not(:disabled)')).toBeGreaterThan(css.indexOf('button.primary:hover:not(:disabled)'));
  expect(css).toMatch(/\.cut-name \.piece\s*\{[^}]*animation:\s*cut 420ms/);
  expect(css).toMatch(
    /@media \(prefers-reduced-motion: reduce\)\s*\{\s*\*, \*::before, \*::after\s*\{\s*transition: none !important; animation: none !important;/,
  );
});

test('what moves while a model trains moves only with transform and opacity', () => {
  for (const name of ['busy', 'neuron-pulse', 'neuron-node']) {
    const start = css.indexOf(`@keyframes ${name} `);
    expect(start, name).toBeGreaterThan(-1);
    let depth = 0;
    let end = css.indexOf('{', start);
    do {
      if (css[end] === '{') depth += 1;
      if (css[end] === '}') depth -= 1;
      end += 1;
    } while (depth > 0);
    const frames = css.slice(css.indexOf('{', start) + 1, end);
    const moved = [...frames.matchAll(/([a-z-]+)\s*:/g)].map((m) => m[1]);
    expect(moved.length, name).toBeGreaterThan(0);
    for (const prop of moved) expect(['transform', 'opacity'], `${name}: ${prop}`).toContain(prop);
  }
});

test('the setup step line shows a moving bar, hidden from screen readers', () => {
  const html = renderToStaticMarkup(
    createElement(Installing, { progress: { phase: 'running', index: 2, label: "Creating the engine's private folder", log: [] } }),
  );
  expect(html).toMatch(/<span class="busy" aria-hidden="true"><\/span>/);
  expect(css).toMatch(/\.busy::after\s*\{[^}]*animation:\s*busy 1\.2s linear infinite/);
});
