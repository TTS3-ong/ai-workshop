/** The datasets reward learning works with: it checks the model's sums. */
export const ARITHMETIC_SOURCES = ['arithmetic', 'arithmetic-steps'];

export type PracticeRow = { id: string; name: string; kind?: string; has_checkpoint: boolean; settings: { source?: string | string[]; keeps_sums?: boolean } };

/**
 * Models that can practise: they read an arithmetic dataset, alone or together with other texts. Chat fine-tuning keeps
 * the sums in mind since engine 0.4.8; a model fine-tuned before that has forgotten them.
 */
export function practiceModels<T extends PracticeRow>(runs: T[]): T[] {
  return runs.filter(
    (r) =>
      r.has_checkpoint &&
      (r.kind === 'pretrain' || r.kind === 'practice' || (r.kind === 'chat' && r.settings.keeps_sums === true)) &&
      [r.settings.source ?? []].flat().some((s) => ARITHMETIC_SOURCES.includes(s)),
  );
}
