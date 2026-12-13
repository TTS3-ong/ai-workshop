import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, test } from 'vitest';
import { isLearning, NeuronAnim } from '../../src/renderer/workshop/NeuronAnim';

test('learning means the newest validation loss is below the one before', () => {
  expect(isLearning([])).toBe(false);
  expect(isLearning([{ val: 3 }])).toBe(false);
  expect(isLearning([{ val: 3 }, { val: 2.5 }])).toBe(true);
  expect(isLearning([{ val: 2.5 }, { val: 2.6 }])).toBe(false);
});

test('the animation is decoration only: hidden from screen readers, no text', () => {
  const html = renderToStaticMarkup(createElement(NeuronAnim, { state: 'running', fast: false }));
  expect(html).toMatch(/^<svg[^>]*aria-hidden="true"/);
  expect(html).not.toMatch(/<text|<title/);
  expect(html).toContain('class="neuron-anim running"');
  expect(html.match(/class="node"/g)!.length).toBeGreaterThanOrEqual(9);
  expect(html.match(/class="pulse"/g)!.length).toBeGreaterThanOrEqual(6);
});

test('pulses run faster while the model is learning', () => {
  const slow = renderToStaticMarkup(createElement(NeuronAnim, { state: 'running', fast: false }));
  const fast = renderToStaticMarkup(createElement(NeuronAnim, { state: 'running', fast: true }));
  expect(slow).toContain('--pulse:2s');
  expect(fast).toContain('--pulse:1.2s');
});

test('paused stops every motion at once and finished fades out', () => {
  expect(renderToStaticMarkup(createElement(NeuronAnim, { state: 'paused', fast: false }))).toContain('class="neuron-anim paused"');
  const css = readFileSync('src/renderer/styles.css', 'utf8');
  expect(css).toMatch(/\.neuron-anim\.finished\s*\{[^}]*opacity:\s*0/);
  // Paused stops at once; faded out, it must not keep animating unseen.
  expect(css).toMatch(/\.neuron-anim\.paused \*,\s*\.neuron-anim\.finished \*\s*\{[^}]*animation-play-state:\s*paused/);
});
