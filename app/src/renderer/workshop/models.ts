import type { Draft } from './draft';

/** What the engine says about a run that matters for sorting runs into models. */
export interface ModelRun {
  id: string;
  name: string;
  kind?: string;
  status: string;
  has_checkpoint: boolean;
  model_id: string;
  model_name: string;
  in_use: boolean;
  settings: { parent?: string | null };
}

/**
 * One model and its steps. Training, chat fine-tuning and reward learning each make a run with its own copy of the
 * weights, so that a step can be undone; to the user they are one model.
 */
export interface Model<T extends ModelRun = ModelRun> {
  id: string;
  name: string;
  /** All its runs, newest first. */
  runs: T[];
  /** The one that Chat uses and that the next step continues. */
  current: T;
}

/** The models, the one with the newest run first. `runs` are newest first, as the engine lists them. */
export function groupModels<T extends ModelRun>(runs: T[]): Model<T>[] {
  const byId = new Map<string, T[]>();
  for (const r of runs) byId.set(r.model_id, [...(byId.get(r.model_id) ?? []), r]);
  return [...byId.entries()].map(([id, own]) => ({
    id,
    name: own[0].model_name,
    runs: own,
    current: own.find((r) => r.in_use) ?? own[0],
  }));
}

const STEP: Record<string, string> = { pretrain: 'Training', chat: 'Chat fine-tuning', practice: 'Reward learning', open: 'Open model, chat fine-tuning' };
export const stepName = (r: { kind?: string }) => STEP[r.kind ?? 'pretrain'] ?? 'Training';

const SHORT: Record<string, string> = { pretrain: 'Trained', chat: 'Chat', practice: 'Reward learning', open: 'Open model → Chat' };
/** "Trained → Chat → Reward learning" */
export const pathText = (path: { kind?: string }[]) => path.map((r) => SHORT[r.kind ?? 'pretrain'] ?? 'Trained').join(' → ');

/** What led to a run, first step first. A step that was deleted, and everything before it, is not in it. */
export function pathTo<T extends ModelRun>(model: Model<T>, run: T): T[] {
  const parent = model.runs.find((r) => r.id === run.settings.parent && r.id !== run.id);
  return parent ? [...pathTo(model, parent), run] : [run];
}

/** The model the steps work on: the one trained, opened or picked last, or the newest. */
export function chosenModel<T extends ModelRun>(models: Model<T>[], d: Pick<Draft, 'modelId'>): Model<T> | undefined {
  return models.find((m) => m.id === d.modelId) ?? models[0];
}

const lastOf = <T extends ModelRun>(path: T[], kinds: string[]) => path.filter((r) => kinds.includes(r.kind ?? 'pretrain')).at(-1)?.id ?? null;

/** The steps show this run and what led to it. */
export function openRun<T extends ModelRun>(d: Draft, model: Model<T>, run: T): Draft {
  const path = pathTo(model, run);
  return {
    ...d,
    modelId: model.id,
    activeRunId: lastOf(path, ['pretrain']),
    finetuneRunId: lastOf(path, ['chat', 'open']),
    practiceRunId: lastOf(path, ['practice']),
  };
}

/** The step in the sidebar that shows a run. */
export function stepOf(r: { kind?: string }): 'training' | 'finetune' | 'practice' {
  return r.kind === 'chat' || r.kind === 'open' ? 'finetune' : r.kind === 'practice' ? 'practice' : 'training';
}
