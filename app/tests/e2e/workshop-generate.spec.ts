import { expect, test } from '@playwright/test';
import { openWorkshop } from './launch';

test.setTimeout(240_000);

test('a trained model writes text from a prompt', async () => {
  const { workshop: w, close } = await openWorkshop();
  await w.getByRole('checkbox', { name: /Tiny Shakespeare/ }).click();
  await w.getByLabel('Preview').waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Tokenizer' }).click();
  await w.getByRole('list', { name: 'Tokens' }).waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Model' }).click();
  await w.getByRole('button', { name: 'Use Tiny' }).click({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Training' }).click();
  await w.getByLabel('Training steps').fill('60');
  await w.getByRole('button', { name: 'Start training' }).click();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 120_000 });

  const nav = w.getByRole('navigation', { name: 'Steps' });
  const marked = nav.locator('li.done .title');
  await expect(marked).toHaveText(['Data', 'Tokenizer', 'Model', 'Training']);
  await nav.getByRole('button', { name: /^5 Generate/ }).click({ timeout: 10_000 });
  await w.getByRole('heading', { level: 2, name: 'Generate' }).waitFor();
  await expect(w.getByLabel('Model')).toHaveValue(/.+/, { timeout: 10_000 });
  await expect(w.getByLabel('Model').locator('option:checked')).toHaveText('Tiny on Tiny Shakespeare');

  await w.getByLabel('Prompt').fill('ROMEO:');
  await w.getByRole('button', { name: 'Write' }).click();
  const out = w.getByLabel('Written text');
  await expect(out).toContainText('ROMEO:', { timeout: 60_000 });
  const text = (await out.textContent()) ?? '';
  expect(text.startsWith('ROMEO:')).toBe(true);
  expect(text.length).toBeGreaterThan('ROMEO:'.length);
  await expect(marked).toHaveText(['Data', 'Tokenizer', 'Model', 'Training', 'Generate']);

  await w.getByLabel('Temperature', { exact: true }).fill('0.1');
  await w.getByLabel('Only pick from the top k tokens').uncheck();
  await w.getByRole('button', { name: 'Write' }).click();
  await expect(w.getByRole('button', { name: 'Write' })).toBeEnabled({ timeout: 60_000 });
  await expect(out).toContainText('ROMEO:');
  await expect(w.getByRole('alert')).toHaveCount(0);
  await close();
});
