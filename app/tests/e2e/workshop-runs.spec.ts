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
  const rows = w.getByRole('table', { name: 'Runs' }).getByRole('row');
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

test('with no runs the list says how to make one', async () => {
  const { workshop: w, close } = await openWorkshop();
  await w.getByRole('button', { name: /^Projects/ }).click();
  await expect(w.getByText('No runs yet. Train a model in step 4 to see it here.')).toBeVisible({ timeout: 10_000 });
  await close();
});

test('a chat fine-tune shows its type and its conversation set', async () => {
  const { workshop: w, close } = await openWorkshop();
  const parent = await trainedRun(w, 'Base model', 0.001);
  await w.evaluate(async (parent) => {
    const aiw = (window as unknown as { aiw: { engineRequest: (m: string, p: string, b?: unknown) => Promise<{ status: number; data: any }> } }).aiw;
    const r = await aiw.engineRequest('POST', `/runs/${parent}/finetune`, {
      name: 'Chat model', dataset: 'chat-basics', train: { max_steps: 10, batch_size: 8, eval_every: 5, sample_every: 5, checkpoint_every: 10 },
    });
    if (r.status !== 200) throw new Error(JSON.stringify(r.data));
  }, parent);

  await w.getByRole('button', { name: /^Projects/ }).click();
  const runs = w.getByRole('table', { name: 'Runs' });
  await expect(runs.getByRole('columnheader', { name: 'Type' })).toBeVisible({ timeout: 10_000 });
  const chatRow = runs.getByRole('row').filter({ hasText: 'Chat model' });
  await expect(chatRow).toContainText('Chat fine-tune of Base model');
  await expect(chatRow).toContainText('Chat basics');
  await expect(runs.getByRole('row').filter({ has: w.getByRole('cell', { name: 'Base model', exact: true }) })).toContainText('Pretrained');

  await w.getByRole('checkbox', { name: 'Select Base model' }).check();
  await w.getByRole('checkbox', { name: 'Select Chat model' }).check();
  await w.getByRole('button', { name: 'Compare selected' }).click();
  const typeRow = w.getByRole('table', { name: 'Compared runs' }).getByRole('row').filter({ has: w.getByRole('rowheader', { name: 'Type' }) });
  await expect(typeRow).toContainText('Pretrained', { timeout: 10_000 });
  await expect(typeRow).toContainText('Chat fine-tune of Base model');
  await close();
});

test('a run is deleted only after confirming', async () => {
  const { workshop: w, close } = await openWorkshop();
  await trainedRun(w, 'Keep me', 0.0003);
  await trainedRun(w, 'Old run', 0.0003);

  await w.getByRole('button', { name: /^Projects/ }).click();
  const rows = w.getByRole('table', { name: 'Runs' }).getByRole('row');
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
