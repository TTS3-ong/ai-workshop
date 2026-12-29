/** The datasets with sums: a model that read one of them can practise sums. */
export const ARITHMETIC_SOURCES = ['arithmetic', 'arithmetic-steps'];
/** The conversations that the chat tasks come from. */
export const EVERYDAY_CHAT = 'everyday-chat';

export type PracticeKind = 'chat' | 'sums';
export type PracticeRow = {
  id: string;
  name: string;
  kind?: string;
  has_checkpoint: boolean;
  settings: { source?: string | string[] | null; dataset?: string | null; keeps_sums?: boolean };
};

/**
 * What a model can practise, best first. Chat tasks need the conversations they come from. Sums need an arithmetic dataset,
 * alone or together with other texts; chat fine-tuning keeps them in mind since engine 0.4.8, and made models forget them before.
 */
export function canPractise({ kind, has_checkpoint, settings }: PracticeRow): PracticeKind[] {
  if (!has_checkpoint || kind === 'open') return [];
  const out: PracticeKind[] = [];
  if ((kind === 'chat' || kind === 'practice') && settings.dataset === EVERYDAY_CHAT) out.push('chat');
  const readSums = [settings.source ?? []].flat().some((s) => ARITHMETIC_SOURCES.includes(s));
  if (readSums && (kind !== 'chat' || settings.keeps_sums === true)) out.push('sums');
  return out;
}

export function practiceModels<T extends PracticeRow>(runs: T[]): T[] {
  return runs.filter((r) => canPractise(r).length > 0);
}
