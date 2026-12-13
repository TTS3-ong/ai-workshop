import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, test } from 'vitest';
import { TypedName } from '../../src/renderer/launcher/TypedName';
import { drawFrom, typedText } from '../../src/renderer/motion';
import { Installing } from '../../src/renderer/launcher/SetupPanel';

test('the name types out one character every 70 ms', () => {
  expect(typedText('AI Workshop', 0)).toBe('');
  expect(typedText('AI Workshop', 69)).toBe('');
  expect(typedText('AI Workshop', 70)).toBe('A');
  expect(typedText('AI Workshop', 350)).toBe('AI Wo');
  expect(typedText('AI Workshop', 10_000)).toBe('AI Workshop');
  expect(typedText('AI Workshop', -5)).toBe(''); // a frame stamped just before the start
});

test('the typed name is hidden from screen readers, the full name is not', () => {
  const html = renderToStaticMarkup(createElement(TypedName, { text: 'AI Workshop' }));
  expect(html).toMatch(/<span class="visually-hidden">AI Workshop<\/span>/);
  expect(html).toMatch(/<span aria-hidden="true" class="typed">/);
  expect(html).toMatch(/class="cursor"/);
});

test('the step fade, the button invert and the cursor blink are CSS that reduced motion switches off', () => {
  const css = readFileSync('src/renderer/styles.css', 'utf8');
  expect(css).toMatch(/\.step-enter\s*\{[^}]*animation:\s*step-enter 150ms/);
  expect(css).toMatch(/button\.primary:active:not\(:disabled\)\s*\{[^}]*background:\s*#000000[^}]*color:\s*#ffffff/);
  expect(css.indexOf('button.primary:active:not(:disabled)')).toBeGreaterThan(css.indexOf('button.primary:hover:not(:disabled)'));
  expect(css).toMatch(/\.cursor\s*\{[^}]*animation:\s*blink 1s steps\(1\) 4;/);
  expect(css).toMatch(/@media \(prefers-reduced-motion: reduce\)\s*\{\s*\*\s*\{\s*transition: none !important; animation: none !important;/);
});

test('only the new part of the loss line draws in', () => {
  expect(drawFrom(0, 300)).toBe(300);
  expect(drawFrom(200, 300)).toBe(100);
  expect(drawFrom(300, 300)).toBe(0);
  expect(drawFrom(400, 300)).toBe(0); // rescaled shorter: show it whole at once
  expect(drawFrom(NaN, 300)).toBe(0);
});

test('the setup step line shows a moving bar, hidden from screen readers', () => {
  const html = renderToStaticMarkup(
    createElement(Installing, { progress: { phase: 'running', index: 2, label: "Creating the engine's private folder", log: [] } }),
  );
  expect(html).toMatch(/<span class="busy" aria-hidden="true"><\/span>/);
  const css = readFileSync('src/renderer/styles.css', 'utf8');
  expect(css).toMatch(/\.busy::after\s*\{[^}]*animation:\s*busy 1\.2s linear infinite/);
});

test('the loss line draws over 300 ms with a dash offset transition', () => {
  const css = readFileSync('src/renderer/styles.css', 'utf8');
  expect(css).toMatch(/\.loss-chart path\.series\s*\{[^}]*transition:\s*stroke-dashoffset 300ms/);
});
