import type { Model, ModelRun } from './models';

/** The datasets with sums: a model that read one of them can practise sums. */
export const ARITHMETIC_SOURCES = ['arithmetic', 'arithmetic-steps'];
/** The conversations that the chat tasks come from. */
export const EVERYDAY_CHAT = 'everyday-chat';

export type PracticeKind = 'chat' | 'sums';
export type PracticeRow = ModelRun & {
  settings: { source?: string | string[] | null; dataset?: string | null; keeps_sums?: boolean };
};

/**
 * What a model can practise, best first. Chat tasks need the conversations they come from. Sums need an arithmetic dataset,
 * alone or together with other texts; chat fine-tuning keeps them in mind since engine 0.4.8, and made models forget them before.
 */
export function canPractise({ kind, has_checkpoint, settings }: Pick<PracticeRow, 'kind' | 'has_checkpoint' | 'settings'>): PracticeKind[] {
  if (!has_checkpoint || kind === 'open') return [];
  const out: PracticeKind[] = [];
  if ((kind === 'chat' || kind === 'practice') && settings.dataset === EVERYDAY_CHAT) out.push('chat');
  const readSums = [settings.source ?? []].flat().some((s) => ARITHMETIC_SOURCES.includes(s));
  if (readSums && (settings.keeps_sums ?? kind !== 'chat')) out.push('sums');
  return out;
}

export function practiceModels<T extends PracticeRow>(models: Model<T>[]): Model<T>[] {
  return models.filter((m) => canPractise(m.current).length > 0);
}
