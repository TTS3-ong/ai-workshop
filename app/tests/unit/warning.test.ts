import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, test } from 'vitest';
import { CloseAppsWarning, isBigModel } from '../../src/renderer/workshop/CloseAppsWarning';

const NOTE =
  'Close other programs before you start, especially games, video apps and browsers with many tabs. ' +
  'Training keeps your graphics card and memory fully busy. Other programs slow it down and can make it run out of memory.';
const BIG = 'This is a big model: close everything else before you start.';

test('a model counts as big from 100 million parameters', () => {
  expect(isBigModel(99_999_999)).toBe(false);
  expect(isBigModel(100_000_000)).toBe(true);
  expect(isBigModel(null)).toBe(false);
});

test('small or unknown models get the plain note', () => {
  for (const params of [10_000_000, null]) {
    const html = renderToStaticMarkup(createElement(CloseAppsWarning, { params }));
    expect(html).toContain(NOTE);
    expect(html).not.toContain(BIG);
    expect(html).not.toContain('error-text');
  }
});

test('big models get the stronger warning in the error colour', () => {
  const html = renderToStaticMarkup(createElement(CloseAppsWarning, { params: 124_000_000 }));
  expect(html).toContain(BIG);
  expect(html).toContain(NOTE);
  expect(html).toContain('error-text');
});
