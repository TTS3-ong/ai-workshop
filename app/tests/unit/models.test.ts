import { describe, expect, test } from 'vitest';
import { initialDraft, withNewModel } from '../../src/renderer/workshop/draft';
import { chosenModel, groupModels, openRun, pathText, pathTo, stepName, type ModelRun } from '../../src/renderer/workshop/models';

const run = (id: string, model: string, kind: string, parent: string | null = null, in_use = false): ModelRun => ({
  id, name: `name of ${id}`, kind, status: 'finished', has_checkpoint: true, model_id: model, model_name: `Model ${model}`, in_use, settings: { parent },
});
/** Newest first, like the engine's list: "a" was chat fine-tuned, practised, and fine-tuned again. */
const runs = [
  run('a4', 'a1', 'chat', 'a3', true),
  run('b1', 'b1', 'pretrain', null, true),
  run('a3', 'a1', 'practice', 'a2'),
  run('a2', 'a1', 'chat', 'a1'),
  run('a1', 'a1', 'pretrain'),
];

describe('one model through all its steps', () => {
  test('the runs of a model are one entry, with the one in use', () => {
    const models = groupModels(runs);
    expect(models.map((m) => [m.name, m.runs.length, m.current.id])).toEqual([['Model a1', 4, 'a4'], ['Model b1', 1, 'b1']]);
    expect(groupModels([])).toEqual([]);
  });

  test('the path leads from the first step to a run', () => {
    const [a] = groupModels(runs);
    expect(pathTo(a, a.current).map(stepName)).toEqual(['Training', 'Chat fine-tuning', 'Reward learning', 'Chat fine-tuning']);
    expect(pathText(pathTo(a, a.current))).toBe('Trained → Chat → Reward learning → Chat');
    expect(pathTo(a, a.runs[2]).map((r) => r.id)).toEqual(['a1', 'a2']);
    // A deleted step leaves a gap: the path starts after it.
    const [without] = groupModels(runs.filter((r) => r.id !== 'a2'));
    expect(pathTo(without, without.current).map((r) => r.id)).toEqual(['a3', 'a4']);
  });

  test('every step works on the chosen model, or on the newest', () => {
    const models = groupModels(runs);
    expect(chosenModel(models, { modelId: 'b1' })?.id).toBe('b1');
    expect(chosenModel(models, { modelId: null })?.id).toBe('a1');
    expect(chosenModel(models, { modelId: 'deleted' })?.id).toBe('a1');
    expect(chosenModel([], { modelId: 'a1' })).toBeUndefined();
  });

  test('opening a run shows what led to it in the other steps', () => {
    const [a, b] = groupModels(runs);
    const shown = (d: typeof initialDraft) => [d.modelId, d.activeRunId, d.finetuneRunId, d.practiceRunId];
    expect(shown(openRun(initialDraft, a, a.current))).toEqual(['a1', 'a1', 'a4', 'a3']);
    expect(shown(openRun(initialDraft, a, a.runs[2]))).toEqual(['a1', 'a1', 'a2', null]);
    expect(shown(openRun(openRun(initialDraft, a, a.current), b, b.current))).toEqual(['b1', 'b1', null, null]);
  });

  test('a new model starts without the later steps of the last one', () => {
    const [a] = groupModels(runs);
    const d = withNewModel({ ...openRun(initialDraft, a, a.current), chatted: true }, 'c1');
    expect([d.modelId, d.activeRunId, d.finetuneRunId, d.practiceRunId, d.chatted]).toEqual(['c1', 'c1', null, null, false]);
  });
});
