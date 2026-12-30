import { expect, test } from 'vitest';
import { exportFileName, importedMessage } from '../../src/renderer/workshop/share';

test('the suggested file name is the run name with characters files cannot hold replaced', () => {
  expect(exportFileName('Tiny on Shakespeare', '.aiw')).toBe('Tiny on Shakespeare.aiw');
  expect(exportFileName('Tiny on Shakespeare', '.gguf')).toBe('Tiny on Shakespeare.gguf');
  expect(exportFileName('a/b\\c:d*e?f"g<h>i|j', '.aiw')).toBe('a-b-c-d-e-f-g-h-i-j.aiw');
  expect(exportFileName('   ', '.aiw')).toBe('model.aiw');
});

test('the import message names the run, and the open model to download when one is missing', () => {
  expect(importedMessage({ name: 'Tiny', needs_model: null })).toBe('Imported Tiny. It is in the list below.');
  expect(importedMessage({ name: 'Chat', needs_model: { key: 'smollm2-135m', name: 'SmolLM2 135M' } })).toBe(
    'Imported Chat. It is in the list below. To use it, first download SmolLM2 135M in the fine-tuning step.',
  );
});

test('a saved file always ends in .aiw, so the import dialog finds it (Linux does not add it)', async () => {
  const { withExtension } = await import('../../src/main/share-path');
  expect(withExtension('/home/me/bard', '.aiw')).toBe('/home/me/bard.aiw');
  expect(withExtension('/home/me/bard', '.gguf')).toBe('/home/me/bard.gguf');
  expect(withExtension('/home/me/bard.aiw', '.aiw')).toBe('/home/me/bard.aiw');
  expect(withExtension('C:\\me\\Bard.AIW', '.aiw')).toBe('C:\\me\\Bard.AIW');
});
