import { expect, test, type Page } from '@playwright/test';
import { openWorkshop } from './launch';

test.setTimeout(240_000);

/** Create and train a tiny run to the end through the engine API. */
async function trainedRun(w: Page, name: string, learningRate: number): Promise<string> {
  return w.evaluate(
    async ({ name, learningRate }) => {
      const aiw = (window as unknown as { aiw: { engineRequest: (m: string, p: string, b?: unknown) => Promise<{ status: number; data: any }> } }).aiw;
      const r = await aiw.engineRequest('POST', '/runs', {
        name,
        source: 'shakespeare',
        tokenizer: { kind: 'char' },
        preset: 'tiny',
        train: { max_steps: 30, learning_rate: learningRate, eval_every: 10, sample_every: 10, checkpoint_every: 50 },
      });
      const id: string = r.data.id;
      await aiw.engineRequest('POST', `/runs/${id}/start`);
      for (let i = 0; i < 600; i++) {
        const d = await aiw.engineRequest('GET', `/runs/${id}`);
        if (d.data.status === 'finished') return id;
        await new Promise((res) => setTimeout(res, 200));
      }
      throw new Error('run did not finish');
    },
    { name, learningRate },
  );
}

test('runs are listed, compared and opened', async () => {
  const { workshop: w, close } = await openWorkshop();
  await trainedRun(w, 'Slow learner', 0.0003);
  await trainedRun(w, 'Fast learner', 0.001);

  await w.getByRole('button', { name: /^Projects/ }).click();
  const rows = w.getByRole('table', { name: 'Models' }).getByRole('row');
  await expect(rows.filter({ hasText: 'Slow learner' })).toHaveCount(1, { timeout: 10_000 });
  await expect(rows.filter({ hasText: 'Fast learner' })).toHaveCount(1);
  // Newest first.
  await expect(rows.nth(1)).toContainText('Fast learner');

  const compare = w.getByRole('button', { name: 'Compare selected' });
  await expect(compare).toBeDisabled();
  await w.getByRole('checkbox', { name: 'Select Slow learner' }).check();
  await expect(compare).toBeDisabled();
  await w.getByRole('checkbox', { name: 'Select Fast learner' }).check();
  await compare.click();

  const table = w.getByRole('table', { name: 'Compared runs' });
  await expect(table).toContainText('0.0003', { timeout: 10_000 });
  await expect(table).toContainText('0.001');
  await expect(w.locator('.loss-chart svg path title')).toHaveCount(2);

  await rows.filter({ hasText: 'Slow learner' }).getByRole('button', { name: 'Open' }).click();
  await w.getByRole('heading', { level: 2, name: 'Training' }).waitFor();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 10_000 });
  await expect(w.getByRole('heading', { level: 3, name: 'Slow learner' })).toBeVisible();
  await close();
});

test('with no models the list says how to make one', async () => {
  const { workshop: w, close } = await openWorkshop();
  await w.getByRole('button', { name: /^Projects/ }).click();
  await expect(w.getByText('No models yet. Train one in step 4 to see it here.')).toBeVisible({ timeout: 10_000 });
  await close();
});

test('one model goes through its steps, and can go back to an earlier one', async () => {
  const { workshop: w, close } = await openWorkshop();
  const base = await trainedRun(w, 'My model', 0.001);
  await w.evaluate(async (base) => {
    const aiw = (window as unknown as { aiw: { engineRequest: (m: string, p: string, b?: unknown) => Promise<{ status: number; data: any }> } }).aiw;
    // Named the way older versions of the app did it.
    const r = await aiw.engineRequest('POST', `/runs/${base}/finetune`, {
      name: 'My model (chat)', dataset: 'chat-basics', train: { max_steps: 10, batch_size: 8, eval_every: 5, sample_every: 5, checkpoint_every: 10 },
    });
    await aiw.engineRequest('POST', `/runs/${r.data.id}/start`);
    while ((await aiw.engineRequest('GET', `/runs/${r.data.id}`)).data.status !== 'finished') await new Promise((res) => setTimeout(res, 200));
  }, base);

  const nav = w.getByRole('navigation', { name: 'Steps' });
  await nav.getByRole('button', { name: /^Projects/ }).click();
  const models = w.getByRole('table', { name: 'Models' });
  const row = models.getByRole('row').filter({ has: w.getByRole('cell', { name: 'My model', exact: true }) });
  await expect(row).toHaveCount(1, { timeout: 10_000 });
  await expect(row).toContainText('Trained → Chat');
  await expect(row).toContainText('Tiny Shakespeare; Chat basics');
  await expect(models).not.toContainText('(chat)');

  // Chat and the other steps offer one model; Chat can compare it with what it was before.
  await nav.getByRole('button', { name: /^7 Chat\b/ }).click();
  const bot = w.getByLabel('Bot', { exact: true });
  await expect(bot.locator('option')).toHaveText(['My model — chat fine-tuned']);
  await w.getByLabel('Compare with another bot').check();
  await expect(w.getByLabel('Second bot').locator('option:checked')).toContainText('Earlier step: Training — My model');

  await nav.getByRole('button', { name: /^Projects/ }).click();
  await row.getByRole('button', { name: 'Steps of My model' }).click();
  const steps = models.getByRole('list', { name: 'Steps of My model' }).getByRole('listitem');
  await expect(steps).toHaveCount(2);
  await expect(steps.nth(0)).toContainText('In use');

  // Both steps can be compared.
  await steps.nth(0).getByRole('checkbox').check();
  await steps.nth(1).getByRole('checkbox').check();
  await w.getByRole('button', { name: 'Compare selected' }).click();
  const stepRow = w.getByRole('table', { name: 'Compared runs' }).getByRole('row').filter({ has: w.getByRole('rowheader', { name: 'Step', exact: true }) });
  await expect(stepRow).toContainText('Chat fine-tuning', { timeout: 10_000 });
  await expect(stepRow).toContainText('Training');

  await steps.nth(1).getByRole('button', { name: /^Go back to Training/ }).click();
  await expect(w.getByRole('status')).toContainText('My model is back at this step: Training');
  await expect(steps.nth(1)).toContainText('In use');
  await expect(row.getByRole('cell').nth(2)).not.toContainText('→');
  await nav.getByRole('button', { name: /^7 Chat\b/ }).click();
  await expect(bot.locator('option')).toHaveText(['My model — not fine-tuned']);

  // Deleting one step leaves the model.
  await nav.getByRole('button', { name: /^Projects/ }).click();
  await row.getByRole('button', { name: 'Steps of My model' }).click();
  await steps.nth(0).getByRole('button', { name: /^Delete Chat fine-tuning/ }).click();
  await steps.nth(0).getByRole('button', { name: /for good$/ }).click();
  await expect(w.getByRole('status')).toContainText('Deleted this step of My model');
  await expect(row).toHaveCount(1);
  await expect(row.getByRole('button', { name: 'Steps of My model' })).toHaveCount(0);
  await close();
});

test('a model is deleted only after confirming', async () => {
  const { workshop: w, close } = await openWorkshop();
  await trainedRun(w, 'Keep me', 0.0003);
  await trainedRun(w, 'Old run', 0.0003);

  await w.getByRole('button', { name: /^Projects/ }).click();
  const rows = w.getByRole('table', { name: 'Models' }).getByRole('row');
  await expect(rows.filter({ hasText: 'Old run' })).toHaveCount(1, { timeout: 10_000 });

  await w.getByRole('button', { name: 'Delete Old run', exact: true }).click();
  await w.getByRole('button', { name: 'Cancel' }).click();
  await expect(rows.filter({ hasText: 'Old run' })).toHaveCount(1);

  await w.getByRole('button', { name: 'Delete Old run', exact: true }).click();
  await w.getByRole('button', { name: 'Delete Old run for good' }).click();
  await expect(w.getByRole('status')).toHaveText('Deleted Old run.');
  await expect(rows.filter({ hasText: 'Old run' })).toHaveCount(0);
  await expect(rows.filter({ hasText: 'Keep me' })).toHaveCount(1);
  await close();
});
