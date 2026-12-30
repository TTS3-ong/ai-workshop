import { expect, test, type Page } from '@playwright/test';
import { openWorkshop } from './launch';

test.setTimeout(300_000);

type Aiw = { engineRequest: (m: string, p: string, b?: unknown) => Promise<{ status: number; data: any }> };

/** Pretrain a Tiny character model through the engine and wait until it has finished. */
async function trainedTiny(w: Page, steps: number): Promise<string> {
  return w.evaluate(async (maxSteps) => {
    const aiw = (window as unknown as { aiw: Aiw }).aiw;
    const r = await aiw.engineRequest('POST', '/runs', {
      name: 'Tiny on Tiny Shakespeare', source: 'shakespeare', tokenizer: { kind: 'char' }, preset: 'tiny',
      train: { max_steps: maxSteps, batch_size: 8, eval_every: 20, sample_every: 20, checkpoint_every: 20 },
    });
    await aiw.engineRequest('POST', `/runs/${r.data.id}/start`);
    for (;;) {
      const d = await aiw.engineRequest('GET', `/runs/${r.data.id}`);
      if (d.data.status === 'finished') return r.data.id as string;
      await new Promise((res) => setTimeout(res, 300));
    }
  }, steps);
}

const nav = (w: Page) => w.getByRole('navigation', { name: 'Steps' });
const progress = (w: Page) => w.getByLabel('Training progress');

async function openFinetune(w: Page) {
  await nav(w).getByRole('button', { name: /^6 Chat fine-tuning/ }).click();
  await w.getByRole('heading', { level: 2, name: 'Chat fine-tuning' }).waitFor();
}

test('fine-tune a model trained in step 4 on the built-in conversations', async () => {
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

  await openFinetune(w);
  await expect(w.getByRole('radio', { name: 'Your own model' })).toBeChecked();
  await expect(w.getByRole('radio', { name: /Everyday chat and instructions/ })).toBeChecked({ timeout: 30_000 });
  const preview = w.getByRole('region', { name: 'Conversation preview' });
  await expect(preview.locator('mark').first()).toBeVisible({ timeout: 30_000 });
  await expect(w.getByText('Only the highlighted words are trained.')).toBeVisible();
  await expect(w.getByLabel('Name')).toHaveCount(0); // it stays the same model
  // The settings follow the chosen conversations.
  await expect(w.getByLabel('Fine-tuning steps')).toHaveValue('4500');
  await w.getByText('Advanced', { exact: true }).click();
  await expect(w.getByLabel('Learning rate')).toHaveValue('6e-4');
  await w.getByRole('radio', { name: /Chat basics/ }).click();
  await expect(w.getByLabel('Fine-tuning steps')).toHaveValue('100');
  await expect(w.getByLabel('Learning rate')).toHaveValue('1e-4');
  await w.getByRole('radio', { name: /Everyday chat and simple facts/ }).click();
  await expect(w.getByLabel('Fine-tuning steps')).toHaveValue('4500');
  await expect(w.getByLabel('Learning rate')).toHaveValue('6e-4');
  await w.getByRole('radio', { name: /Everyday chat and instructions/ }).click();
  await w.getByLabel('Fine-tuning steps').fill('30');
  await w.getByRole('button', { name: 'Start fine-tuning' }).click();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 120_000 });
  await expect(progress(w)).toContainText('Step 30 of 30');
  await expect(w.locator('.path li.done .title').last()).toHaveText('Chat fine-tuning');
  // Both lines are still there after another page was open.
  await nav(w).getByRole('button', { name: /^1 Data/ }).click();
  await openFinetune(w);
  await expect(w.locator('.loss-chart path.series')).toHaveCount(2);
  for (const line of await w.locator('.loss-chart path.series').all()) await expect(line).toHaveAttribute('d', /L/);
  const samples = await w.getByRole('list', { name: 'Watch it learn' }).locator('pre').allTextContents();
  const asked = samples.map((s) => s.split('\nAssistant:')[0]);
  expect(asked.length).toBeGreaterThan(1);
  expect(asked[0]).toMatch(/^(Notes|User): ./);
  expect(new Set(asked).size).toBe(asked.length); // another question every time
  await w.getByRole('button', { name: 'New run' }).click();
  await expect(w.getByRole('button', { name: 'Start fine-tuning' })).toBeVisible();
  // It can chat now: more everyday conversations change it less.
  await w.getByRole('radio', { name: /Everyday chat and simple facts/ }).click();
  await w.getByText('Advanced', { exact: true }).click();
  await expect(w.getByLabel('Learning rate')).toHaveValue('2e-4');
  const batch = Number(await w.getByLabel('Batch size').inputValue());
  await expect(w.getByLabel('Fine-tuning steps')).toHaveValue(String((900 * 16) / batch));
  await close();
});

test('a Workshop that starts again reattaches to a running fine-tune', async () => {
  const started = await openWorkshop();
  const w = started.workshop;
  await trainedTiny(w, 20);
  await openFinetune(w);
  await w.getByLabel('Fine-tuning steps').fill('100000');
  await w.getByRole('button', { name: 'Start fine-tuning' }).click();
  await expect(w.getByText('Training…', { exact: true })).toBeVisible({ timeout: 60_000 });

  await w.reload(); // the Workshop starts again from nothing
  const w2 = w;
  await openFinetune(w2);
  await expect(w2.getByText('Training…', { exact: true })).toBeVisible({ timeout: 30_000 });
  await w2.getByRole('button', { name: 'End training' }).click();
  await expect(w2.getByText('Finished', { exact: true })).toBeVisible({ timeout: 60_000 });
  await started.close();
});
