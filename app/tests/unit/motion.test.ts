import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, test } from 'vitest';
import { TypedName } from '../../src/renderer/launcher/TypedName';
import { typedText } from '../../src/renderer/motion';

test('the name types out one character every 70 ms', () => {
  expect(typedText('AI Workshop', 0)).toBe('');
  expect(typedText('AI Workshop', 69)).toBe('');
  expect(typedText('AI Workshop', 70)).toBe('A');
  expect(typedText('AI Workshop', 350)).toBe('AI Wo');
  expect(typedText('AI Workshop', 10_000)).toBe('AI Workshop');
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
  expect(css).toMatch(/\.cursor\s*\{[^}]*animation:\s*blink 1s steps\(1\) infinite/);
  expect(css).toMatch(/@media \(prefers-reduced-motion: reduce\)\s*\{\s*\*\s*\{\s*transition: none !important; animation: none !important;/);
});
