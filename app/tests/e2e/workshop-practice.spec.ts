import { expect, test } from '@playwright/test';
import { openWorkshop } from './launch';

test.setTimeout(360_000);

test('a model trained on sums with worked steps and another text practises with rewards', async () => {
  const { workshop: w, close } = await openWorkshop();
  await w.getByRole('checkbox', { name: /Tiny Shakespeare/ }).click();
  await w.getByRole('checkbox', { name: /Arithmetic with worked steps/ }).click();
  await expect(w.getByLabel('Preview')).toContainText('Answer', { timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Tokenizer' }).click();
  await w.getByRole('list', { name: 'Tokens' }).waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Model' }).click();
  await w.getByRole('button', { name: 'Use Tiny' }).click({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Training' }).click();
  await w.getByLabel('Name').fill('Sums');
  await w.getByLabel('Training steps').fill('30');
  await w.getByRole('button', { name: 'Start training' }).click();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 120_000 });

  const nav = w.getByRole('navigation', { name: 'Steps' });
  await nav.getByRole('button', { name: /Reward learning/ }).click();
  await expect(w.getByRole('heading', { level: 2, name: 'Reward learning' })).toBeVisible();
  await expect(w.getByLabel('Model')).toHaveValue(/.+/, { timeout: 10_000 });
  await expect(w.getByLabel('Name')).toHaveValue('Sums (practised)');
  await w.getByLabel('Practice steps').fill('20');
  await w.getByRole('button', { name: 'Start reward learning' }).click();

  await expect(w.getByRole('heading', { level: 3, name: 'Sums (practised)' })).toBeVisible();
  await expect(w.getByRole('img', { name: 'Right answers (%) by step' })).toBeVisible();
  await expect(w.getByRole('list', { name: 'Legend' }).getByText('Right on test sums')).toBeVisible();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 240_000 });
  await expect(w.getByRole('list', { name: 'Watch it learn' }).getByRole('listitem').first()).toContainText(/[✓✗]/);
  await expect(w.locator('.path li.done .title').last()).toHaveText('Reward learning');

  await nav.getByRole('button', { name: /^Projects/ }).click();
  await expect(w.getByRole('table', { name: 'Runs' })).toContainText('Reward learning of Sums', { timeout: 10_000 });
  await close();
});
