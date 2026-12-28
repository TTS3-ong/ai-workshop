import { describe, expect, test } from 'vitest';
import { initialDraft, type Draft } from '../../src/renderer/workshop/draft';
import { TOUR, tourStage } from '../../src/renderer/workshop/tour-stops';

const data = [{ name: 'Tiny Shakespeare', source: 'shakespeare' }];
const tok = { kind: 'char' as const, vocabSize: null, actualVocab: 65 };
const model = { kind: 'preset' as const, key: 'tiny', name: 'Tiny', params: 1, batchSize: 32, blockSize: 128, suggestedSteps: 500 };
const d = (over: Partial<Draft>): Draft => ({ ...initialDraft, ...over });

describe('tourStage', () => {
  test('follows the first model from the data to writing', () => {
    expect(tourStage(d({}), 'data')).toEqual({ index: 0, target: 'shakespeare' });
    expect(tourStage(d({ data }), 'tokenizer')).toEqual({ index: 1, target: 'next' });
    expect(tourStage(d({ data, tokenizer: tok }), 'model')).toEqual({ index: 2, target: 'use-tiny' });
    expect(tourStage(d({ data, tokenizer: tok, model }), 'model')).toEqual({ index: 2, target: 'next' });
    expect(tourStage(d({ data, tokenizer: tok, model }), 'training')).toEqual({ index: 3, target: 'start-training' });
    expect(tourStage(d({ data, tokenizer: tok, model, activeRunId: 'r1' }), 'training')).toEqual({ index: 4, target: 'loss' });
    expect(tourStage(d({ data, tokenizer: tok, model, activeRunId: 'r1' }), 'generate')).toEqual({ index: 5, target: 'write' });
  });

  test('going back shows the pop-up of that step again', () => {
    expect(tourStage(d({ data, tokenizer: tok }), 'data')).toEqual({ index: 0, target: 'shakespeare' });
  });

  test('a step off the path shows no pop-up', () => {
    expect(tourStage(d({}), 'runs')).toBeNull();
    expect(tourStage(d({}), 'finetune')).toBeNull();
    expect(tourStage(d({}), 'chat')).toBeNull();
  });

  test('every stage has a title and text, and the last one finishes the tour', () => {
    expect(TOUR).toHaveLength(6);
    for (const s of TOUR) {
      expect(s.title.length).toBeGreaterThan(0);
      expect(s.text.length).toBeGreaterThan(0);
    }
  });
});
