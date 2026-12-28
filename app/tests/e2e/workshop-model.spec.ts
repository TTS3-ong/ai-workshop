import { expect, test, type Page } from '@playwright/test';
import { openWorkshop } from './launch';

async function toModel(w: Page) {
  await w.getByRole('checkbox', { name: /Tiny Shakespeare/ }).click();
  await w.getByLabel('Preview').waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Tokenizer' }).click();
  await w.getByRole('list', { name: 'Tokens' }).waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Model' }).click();
  await w.getByRole('heading', { level: 2, name: 'Model' }).waitFor();
}

test('sizes that do not fit cannot be chosen; Tiny opens training', async () => {
  const { workshop: w, close } = await openWorkshop();
  await toModel(w);
  const cards = w.getByRole('article');
  await expect(cards).toHaveCount(6, { timeout: 30_000 });
  for (const card of await cards.all()) {
    if ((await card.textContent())?.includes('needs ~')) {
      await expect(card.getByRole('button', { name: /^Use / })).toBeDisabled();
    }
  }
  await w.getByRole('button', { name: 'Use Tiny' }).click();
  await expect(w.getByRole('navigation', { name: 'Steps' }).getByRole('button', { name: /^4 Training/ })).toBeEnabled();
  await expect(w.getByText('class CausalSelfAttention', { exact: false })).toBeHidden();
  await w.getByRole('button', { name: "What's happening here?" }).click();
  await w.getByText('The real code').click();
  await expect(w.getByText(/class CausalSelfAttention/)).toBeVisible();
  await close();
});

test('custom sizes go through the same check', async () => {
  const { workshop: w, close } = await openWorkshop();
  await toModel(w);
  await w.getByText('Advanced: custom size').click();
  const set = async (v: [number, number, number, number, number]) => {
    for (const [i, label] of ['Layers', 'Heads', 'Embedding size', 'Context length', 'Batch size'].entries()) {
      await w.getByLabel(label, { exact: true }).fill(String(v[i]));
    }
  };
  await set([2, 4, 30, 32, 4]);
  await expect(w.getByLabel('Custom size result')).toContainText('divisible', { timeout: 10_000 });
  await expect(w.getByRole('button', { name: 'Use this size' })).toBeDisabled();
  await set([96, 64, 8192, 8192, 64]);
  await expect(w.getByLabel('Custom size result')).toContainText('needs ~', { timeout: 10_000 });
  await expect(w.getByRole('button', { name: 'Use this size' })).toBeDisabled();
  await set([2, 2, 32, 32, 4]);
  await expect(w.getByRole('button', { name: 'Use this size' })).toBeEnabled({ timeout: 10_000 });
  await close();
});

test('a different tokenizer clears the chosen size', async () => {
  const { workshop: w, close } = await openWorkshop();
  await toModel(w);
  await w.getByRole('button', { name: 'Use Tiny' }).click();
  const nav = w.getByRole('navigation', { name: 'Steps' });
  await nav.getByRole('button', { name: /^2 Tokenizer/ }).click();
  await w.getByRole('radio', { name: 'Word pieces (BPE)' }).check();
  await w.getByLabel('Vocabulary size').selectOption('512');
  await expect(w.getByText('Vocabulary: 512 tokens')).toBeVisible({ timeout: 60_000 });
  await w.getByRole('button', { name: 'Next: Model' }).click();
  await expect(nav.getByRole('button', { name: /^4 Training/ })).toBeDisabled();
  await expect(nav.getByText('Choose a model size first.')).toBeVisible();
  await close();
});
