/** A bot's score: right answers of each skill tested so far. Without skills the test does not suit this bot. */
export type BotScore = { skills: string[]; questions: number; right: Record<string, number> };

/** The skills by what the engine calls them, in the order they are shown. */
export const SKILL_NAMES: Record<string, string> = {
  sums: 'Easy sums',
  counting: 'Counting',
  spelling: 'Spelling',
  repeating: 'Repeating',
  opposites: 'Opposites',
  comparing: 'Comparing animals',
  memory: 'Using its memory',
  'not told': 'Saying it was not told',
  facts: 'Simple facts',
};

/** The first skill without a score, or null when the test is done. */
export const nextSkill = (score: BotScore): string | null => score.skills.find((s) => score.right[s] === undefined) ?? null;

/** All skills together, once each has a score. */
export function totalOf(score: BotScore): { right: number; of: number } | null {
  if (score.skills.length === 0 || nextSkill(score) !== null) return null;
  return { right: score.skills.reduce((n, s) => n + score.right[s], 0), of: score.skills.length * score.questions };
}
