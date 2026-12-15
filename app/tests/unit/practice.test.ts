import { describe, expect, test } from 'vitest';
import { practiceModels } from '../../src/renderer/workshop/practice';

const run = (id: string, kind: string, source: string, has_checkpoint = true) => ({ id, name: id, kind, has_checkpoint, settings: { source } });

describe('practiceModels', () => {
  test('trained or practised models on an arithmetic dataset can practise', () => {
    const runs = [
      run('a', 'pretrain', 'arithmetic'),
      run('b', 'practice', 'arithmetic-steps'),
      run('c', 'pretrain', 'shakespeare'),
      run('d', 'chat', 'arithmetic'),
      run('e', 'pretrain', 'arithmetic', false),
    ];
    expect(practiceModels(runs).map((r) => r.id)).toEqual(['a', 'b']);
  });
});
