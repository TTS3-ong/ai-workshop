import { describe, expect, test } from 'vitest';
import { practiceModels } from '../../src/renderer/workshop/practice';

const run = (id: string, kind: string, source: string | string[], has_checkpoint = true) => ({ id, name: id, kind, has_checkpoint, settings: { source } });

describe('practiceModels', () => {
  test('models that learned from an arithmetic dataset can practise, also when they read other texts too', () => {
    const runs = [
      run('a', 'pretrain', 'arithmetic'),
      run('b', 'practice', 'arithmetic-steps'),
      run('c', 'pretrain', 'shakespeare'),
      run('d', 'chat', 'arithmetic'),
      run('e', 'pretrain', 'arithmetic', false),
      run('f', 'pretrain', ['shakespeare', 'arithmetic']),
      run('g', 'pretrain', ['shakespeare', 'alice']),
    ];
    expect(practiceModels(runs).map((r) => r.id)).toEqual(['a', 'b', 'f']);
  });
});
