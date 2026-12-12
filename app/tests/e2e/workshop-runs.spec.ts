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

  await w.getByRole('button', { name: /^Runs/ }).click();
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
  await w.getByRole('button', { name: /^Runs/ }).click();
  await expect(w.getByText('No runs yet. Train a model in step 4 to see it here.')).toBeVisible({ timeout: 10_000 });
  await close();
});
