import { describe, expect, test } from 'vitest';
import { initialDraft, sourceOf, stepsDone, stepStatus, textNames, withData, withModel, withTokenizer, type Draft } from '../../src/renderer/workshop/draft';

const data = [{ name: 'Tiny Shakespeare', source: 'shakespeare' }];
const noClean = { lowercase: false, collapse_whitespace: false, ascii_only: false };
const tok = { kind: 'char' as const, vocabSize: null, actualVocab: 65 };
const model = { kind: 'preset' as const, key: 'tiny', name: 'Tiny', params: 1, batchSize: 32, blockSize: 128, suggestedSteps: 500 };

describe('stepStatus', () => {
  test('a fresh draft: data, fine-tuning and runs are open, with exact reasons', () => {
    expect(stepStatus(initialDraft, false)).toEqual({
      data: { enabled: true, reason: null },
      tokenizer: { enabled: false, reason: 'Choose your data first.' },
      model: { enabled: false, reason: 'Choose a tokenizer first.' },
      training: { enabled: false, reason: 'Choose a model size first.' },
      generate: { enabled: false, reason: 'Train a model first.' },
      finetune: { enabled: true, reason: null },
      chat: { enabled: false, reason: 'Train or fine-tune a model first.' },
      practice: { enabled: false, reason: 'Train a model first.' },
      runs: { enabled: true, reason: null },
    });
  });

  test('each choice opens the next step', () => {
    let d: Draft = withData(initialDraft, data, noClean);
    expect(stepStatus(d, false).tokenizer.enabled).toBe(true);
    d = withTokenizer(d, tok);
    expect(stepStatus(d, false).model.enabled).toBe(true);
    expect(stepStatus({ ...d, model }, false).training.enabled).toBe(true);
    expect(stepStatus({ ...initialDraft, activeRunId: 'r1' }, false).training.enabled).toBe(true);
    expect(stepStatus(initialDraft, true).generate.enabled).toBe(true);
    expect(stepStatus(initialDraft, true).chat.enabled).toBe(true);
    expect(stepStatus(initialDraft, true).practice.enabled).toBe(true);
  });
});

describe('stepsDone', () => {
  const marked = (d: Draft, runs: { id: string; status: string }[] = []) =>
    Object.entries(stepsDone(d, runs)).flatMap(([key, done]) => (done ? [key] : []));
  const chosen: Draft = { ...initialDraft, data, tokenizer: tok, model };

  test('every step of the path can be completed', () => {
    const runs = ['a', 'b', 'c'].map((id) => ({ id, status: 'finished' }));
    const all: Draft = { ...chosen, activeRunId: 'a', finetuneRunId: 'b', practiceRunId: 'c', generated: true, chatted: true };
    expect(marked(initialDraft, runs)).toEqual([]);
    expect(marked(chosen, runs)).toEqual(['data', 'tokenizer', 'model']);
    expect(marked(all, runs)).toEqual(['data', 'tokenizer', 'model', 'training', 'generate', 'finetune', 'chat', 'practice']);
  });

  test('a run counts once it has finished', () => {
    const d: Draft = { ...chosen, activeRunId: 'a' };
    for (const status of ['created', 'running', 'paused', 'error']) expect(marked(d, [{ id: 'a', status }])).not.toContain('training');
    expect(marked(d, [{ id: 'a', status: 'finished' }])).toContain('training');
  });

  test('other choices start the path anew from there', () => {
    const runs = [{ id: 'a', status: 'finished' }];
    const d: Draft = { ...chosen, activeRunId: 'a', generated: true };
    expect(marked(withData(d, [{ name: 'x', source: '/x.txt' }], noClean), runs)).toEqual(['data']);
    expect(marked(withTokenizer(d, { ...tok, actualVocab: 512 }), runs)).toEqual(['data', 'tokenizer']);
    expect(marked(withModel(d, model), runs)).toEqual(['data', 'tokenizer', 'model']);
  });
});

describe('several texts', () => {
  const alice = { name: 'Alice in Wonderland', source: 'alice' };
  const moby = { name: 'Moby-Dick', source: 'moby-dick' };

  test('one text is sent by itself, several as a list', () => {
    expect(sourceOf([alice])).toBe('alice');
    expect(sourceOf([alice, moby])).toEqual(['alice', 'moby-dick']);
  });

  test('their names stay short', () => {
    expect(textNames(['A'])).toBe('A');
    expect(textNames(['A', 'B'])).toBe('A and B');
    expect(textNames(['A', 'B', 'C'])).toBe('A and 2 more');
  });

  test('another text beside the first makes the tokenizer and the model stale', () => {
    const d: Draft = { ...initialDraft, data: [alice], tokenizer: tok, model };
    expect(withData(d, [alice, moby], noClean)).toMatchObject({ tokenizer: null, model: null });
    expect(withData(d, [{ ...alice }], noClean)).toMatchObject({ tokenizer: tok, model });
  });
});

describe('draft updates', () => {
  const full: Draft = { ...initialDraft, data, clean: noClean, tokenizer: tok, model };

  test('new data clears tokenizer and model; the same data keeps them', () => {
    expect(withData(full, [{ name: 'x', source: '/x.txt' }], noClean)).toMatchObject({ tokenizer: null, model: null });
    expect(withData(full, data, { ...noClean, lowercase: true })).toMatchObject({ tokenizer: null, model: null });
    expect(withData(full, data, noClean)).toMatchObject({ tokenizer: tok, model });
  });

  test('a tokenizer with another vocabulary clears the model; the same one keeps it', () => {
    expect(withTokenizer(full, { ...tok, actualVocab: 512 }).model).toBeNull();
    expect(withTokenizer(full, { kind: 'bpe', vocabSize: 65, actualVocab: 65 }).model).toBeNull();
    expect(withTokenizer(full, tok).model).toEqual(model);
  });

  test('choosing a model size opens a new run in Training', () => {
    const d = withModel({ ...full, activeRunId: 'r1' }, model);
    expect(d.model).toEqual(model);
    expect(d.activeRunId).toBeNull();
  });
});
