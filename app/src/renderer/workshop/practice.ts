/** The datasets reward learning works with: it checks the model's sums. */
export const ARITHMETIC_SOURCES = ['arithmetic', 'arithmetic-steps'];

export type PracticeRow = { id: string; name: string; kind?: string; has_checkpoint: boolean; settings: { source?: string | string[] } };

/** Models that can practise: trained (or practised) on an arithmetic dataset, alone or together with other texts. */
export function practiceModels<T extends PracticeRow>(runs: T[]): T[] {
  return runs.filter(
    (r) =>
      r.has_checkpoint &&
      (r.kind === 'pretrain' || r.kind === 'practice') &&
      [r.settings.source ?? []].flat().some((s) => ARITHMETIC_SOURCES.includes(s)),
  );
}
