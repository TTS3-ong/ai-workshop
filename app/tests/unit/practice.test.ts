import { describe, expect, test } from 'vitest';
import { groupModels } from '../../src/renderer/workshop/models';
import { canPractise, practiceModels, type PracticeRow } from '../../src/renderer/workshop/practice';

const run = (id: string, kind: string, source: string | string[], has_checkpoint = true, keeps_sums?: boolean): PracticeRow => ({
  id, name: id, kind, has_checkpoint, status: 'finished', model_id: id, model_name: id, in_use: true, settings: { source, keeps_sums },
});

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
      run('h', 'chat', ['shakespeare', 'arithmetic'], true, true),
      run('i', 'practice', 'arithmetic', true, false), // a chat model without its sums that practised chat
    ];
    expect(practiceModels(groupModels(runs)).map((r) => r.id)).toEqual(['a', 'b', 'f', 'h']);
  });

  test('a bot fine-tuned on the everyday conversations can practise chat, and sums if it still knows them', () => {
    const bot = (kind: string, settings: object, has_checkpoint = true) => ({ id: 'x', name: 'x', kind, has_checkpoint, settings });
    expect(canPractise(bot('chat', { source: 'alice', dataset: 'everyday-chat' }))).toEqual(['chat']);
    expect(canPractise(bot('chat', { source: ['alice', 'arithmetic'], dataset: 'everyday-chat', keeps_sums: true }))).toEqual(['chat', 'sums']);
    expect(canPractise(bot('chat', { source: 'arithmetic', dataset: 'everyday-chat' }))).toEqual(['chat']);
    expect(canPractise(bot('practice', { source: null, dataset: 'everyday-chat' }))).toEqual(['chat']);
    expect(canPractise(bot('chat', { source: 'alice', dataset: 'everyday-facts' }))).toEqual(['chat']);
    expect(canPractise(bot('chat', { source: 'alice', dataset: 'chat-basics' }))).toEqual([]);
    expect(canPractise(bot('open', { dataset: 'everyday-chat' }))).toEqual([]);
    expect(canPractise(bot('chat', { dataset: 'everyday-chat' }, false))).toEqual([]);
  });
});
