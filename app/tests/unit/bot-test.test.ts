import { expect, test } from 'vitest';
import { nextSkill, totalOf, type BotScore } from '../../src/renderer/workshop/bot-test';

const score = (skills: string[], right: Record<string, number>): BotScore => ({ skills, questions: 50, right });

test('the skills are tested in order, and one with no right answer counts as tested', () => {
  expect(nextSkill(score(['sums', 'spelling'], {}))).toBe('sums');
  expect(nextSkill(score(['sums', 'spelling'], { sums: 0 }))).toBe('spelling');
  expect(nextSkill(score(['sums', 'spelling'], { sums: 0, spelling: 31 }))).toBeNull();
});

test('the total is only shown for a whole test', () => {
  expect(totalOf(score(['sums', 'spelling'], { sums: 49 }))).toBeNull();
  expect(totalOf(score(['sums', 'spelling'], { sums: 49, spelling: 31 }))).toEqual({ right: 80, of: 100 });
  expect(totalOf(score([], {}))).toBeNull();
});
