import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, test } from 'vitest';
import { extractPythonClass } from '../../src/renderer/workshop/code';

const SAMPLE = [
  'import torch',
  '',
  '',
  'class A:',
  '    pass',
  '',
  '',
  'class B(nn.Module):',
  '    """Doc."""',
  '',
  '    def f(self):',
  '        return 1',
  '',
  '',
  'class C:',
  '    pass',
  '',
].join('\n');

describe('extractPythonClass', () => {
  test('returns exactly the named class, without trailing blank lines', () => {
    expect(extractPythonClass(SAMPLE, 'B')).toBe('class B(nn.Module):\n    """Doc."""\n\n    def f(self):\n        return 1');
  });
  test('an unknown name gives null', () => {
    expect(extractPythonClass(SAMPLE, 'Nope')).toBeNull();
  });
  test('works on the real model code', () => {
    const src = readFileSync(join(__dirname, '../../../engine/src/aiw_engine/model.py'), 'utf8');
    expect(extractPythonClass(src, 'Block')?.startsWith('class Block(nn.Module):')).toBe(true);
    expect(extractPythonClass(src, 'Block')).not.toContain('class GPT');
  });
});
