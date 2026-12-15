import { describe, expect, test } from 'vitest';
import { initialDraft, stepStatus, withData, withModel, withTokenizer, type Draft } from '../../src/renderer/workshop/draft';

const data = { name: 'Tiny Shakespeare', source: 'shakespeare' };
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

describe('draft updates', () => {
  const full: Draft = { ...initialDraft, data, clean: noClean, tokenizer: tok, model };

  test('new data clears tokenizer and model; the same data keeps them', () => {
    expect(withData(full, { name: 'x', source: '/x.txt' }, noClean)).toMatchObject({ tokenizer: null, model: null });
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
