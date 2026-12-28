import { expect, test } from '@playwright/test';
import { openWorkshop } from './launch';

test.setTimeout(360_000);

test('a project grows into its next version, which trains next to the old curve', async () => {
  const { workshop: w, close } = await openWorkshop();
  await w.getByRole('checkbox', { name: /Tiny Shakespeare/ }).click();
  await w.getByLabel('Preview').waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Tokenizer' }).click();
  await w.getByRole('list', { name: 'Tokens' }).waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Model' }).click();
  await w.getByRole('button', { name: 'Use Tiny' }).click({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Training' }).click();
  await w.getByLabel('Name').fill('S GPT');
  await w.getByLabel('Training steps').fill('60');
  await w.getByRole('button', { name: 'Start training' }).click();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 120_000 });

  const nav = w.getByRole('navigation', { name: 'Steps' });
  await nav.getByRole('button', { name: /^Projects/ }).click();
  const card = w.getByRole('article', { name: 'S GPT' });
  const versions = card.getByRole('list', { name: 'Versions of S GPT' }).getByRole('listitem');
  await expect(versions).toHaveCount(1, { timeout: 10_000 });
  await expect(versions.first()).toContainText('v1');
  await expect(versions.first()).toContainText('Tiny');

  await card.getByRole('button', { name: 'Upgrade S GPT' }).click();
  const dialog = w.getByRole('dialog', { name: 'Upgrade S GPT' });
  await expect(dialog.getByRole('radio', { name: /^Tiny/ })).toBeDisabled({ timeout: 10_000 });
  await expect(dialog.getByLabel('Name')).toHaveValue('S GPT 2');

  await dialog.getByRole('radio', { name: 'Custom size' }).click();
  await dialog.getByLabel('Layers').fill('2');
  await dialog.getByRole('button', { name: 'Upgrade and train' }).click();
  await expect(dialog.getByRole('alert')).toHaveText("An upgrade can't have fewer layers (the old model has 4).");

  await dialog.getByRole('radio', { name: /^Small/ }).click();
  await dialog.getByLabel('Training steps').fill('10');
  await dialog.getByRole('button', { name: 'Upgrade and train' }).click();
  await expect(w.getByRole('heading', { level: 2, name: 'Training' })).toBeVisible();
  await expect(w.getByRole('heading', { level: 3, name: 'S GPT 2' })).toBeVisible();
  await expect(w.getByRole('list', { name: 'Legend' }).getByText('S GPT (validation)')).toBeVisible({ timeout: 10_000 });
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 240_000 });

  await nav.getByRole('button', { name: /^Projects/ }).click();
  await expect(versions).toHaveCount(2, { timeout: 10_000 });
  await expect(versions.nth(1)).toContainText('v2');
  await expect(versions.nth(1)).toContainText('S GPT 2');
  await expect(versions.nth(1)).toContainText('Small');
  await close();
});
