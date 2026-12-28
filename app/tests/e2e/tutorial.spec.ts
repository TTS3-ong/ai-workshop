import { expect, test } from '@playwright/test';
import { fromMenu, launchApp, openWorkshop, workshopShown, ENGINE_PYTHON } from './launch';

test.setTimeout(240_000);

test('the first start walks through the first model, from the data to writing', async () => {
  const { workshop: w, userData, close } = await openWorkshop({}, undefined, { tutorial: true });
  const tour = w.getByRole('dialog', { name: 'Tutorial' });
  const at = (title: string) => expect(tour.getByRole('heading', { name: title })).toBeVisible({ timeout: 30_000 });

  await at('Pick the text');
  await expect(tour.getByText('Step 1 of 6')).toBeVisible();
  await w.getByRole('checkbox', { name: /Tiny Shakespeare/ }).click();
  await w.getByLabel('Preview').waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Tokenizer' }).click();

  await at('Cut the text into tokens');
  await w.getByRole('list', { name: 'Tokens' }).waitFor({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Model' }).click();

  await at('Choose a size');
  await w.getByRole('button', { name: 'Use Tiny' }).click({ timeout: 30_000 });
  await w.getByRole('button', { name: 'Next: Training' }).click();

  await at('Start training');
  await w.getByLabel('Training steps').fill('60');
  await w.getByRole('button', { name: 'Start training' }).click();

  await at('Watch the loss');
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 120_000 });
  await w.getByRole('navigation', { name: 'Steps' }).getByRole('button', { name: /^5 Generate/ }).click({ timeout: 10_000 });

  await at('Let it write');
  await tour.getByRole('button', { name: 'Finish' }).click();
  await expect(tour).toBeHidden();
  await close();

  // Seen once: the next start goes straight to the Workshop, and the menu opens the tutorial again.
  const again = await launchApp({ AIW_ENGINE_PYTHON: ENGINE_PYTHON }, userData, { tutorial: true });
  await workshopShown(again.launcher);
  const tour2 = again.launcher.getByRole('dialog', { name: 'Tutorial' });
  await expect(again.launcher.getByRole('heading', { level: 2, name: 'Data' })).toBeVisible();
  await expect(tour2).toHaveCount(0);
  await fromMenu(again.launcher, 'Start the tutorial');
  await expect(tour2.getByRole('heading', { name: 'Pick the text' })).toBeVisible();
  await again.app.evaluate(async () => (globalThis as any).__aiwTest.shutdown());
  await again.app.close();
});

test('the tutorial can be skipped, and stays away after that', async () => {
  const { workshop: w, userData, close } = await openWorkshop({}, undefined, { tutorial: true });
  const tour = w.getByRole('dialog', { name: 'Tutorial' });
  await tour.getByRole('button', { name: 'Skip the tutorial' }).click();
  await expect(tour).toBeHidden();
  expect(await w.evaluate(() => (window as any).aiw.getSettings())).toMatchObject({ tutorialSeen: true });
  await close();
  const again = await openWorkshop({}, userData, { tutorial: true });
  await expect(again.workshop.getByRole('dialog', { name: 'Tutorial' })).toHaveCount(0);
  await again.close();
});
