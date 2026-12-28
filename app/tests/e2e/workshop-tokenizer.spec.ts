import { expect, test, type Page } from '@playwright/test';
import { openWorkshop } from './launch';

async function toTokenizer(w: Page) {
  await w.getByRole('checkbox', { name: /Tiny Shakespeare/ }).click();
  await w.getByLabel('Preview').waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Tokenizer' }).click();
}

test('characters: one token per character', async () => {
  const { workshop: w, close } = await openWorkshop();
  await toTokenizer(w);
  await w.getByRole('radio', { name: 'Characters' }).check();
  await w.getByLabel('Try it').fill('hello');
  await expect(w.getByText('5 characters → 5 tokens')).toBeVisible({ timeout: 30_000 });
  await expect(w.getByRole('list', { name: 'Tokens' }).getByRole('listitem')).toHaveCount(5);
  await close();
});

test('word pieces: fewer tokens than characters, then on to the model step', async () => {
  const { workshop: w, close } = await openWorkshop();
  await toTokenizer(w);
  await w.getByRole('radio', { name: 'Word pieces (BPE)' }).check();
  await w.getByLabel('Vocabulary size').selectOption('512');
  const counts = w.getByText(/^\d+ characters → \d+ tokens$/);
  await expect(counts).toBeVisible({ timeout: 60_000 });
  await expect(w.getByText('Vocabulary: 512 tokens')).toBeVisible({ timeout: 60_000 });
  const [chars, tokens] = ((await counts.textContent()) ?? '').match(/\d+/g)!.map(Number);
  expect(tokens).toBeLessThan(chars);
  await w.getByRole('button', { name: 'Next: Model' }).click();
  await expect(w.getByRole('heading', { level: 2, name: 'Model' })).toBeVisible();
  await close();
});
