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
  await w.getByRole('radio', { name: /Tiny Shakespeare/ }).click();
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
  await expect(w.getByRole('radio', { name: /Chat basics/ })).toBeChecked({ timeout: 30_000 });
  const preview = w.getByRole('region', { name: 'Conversation preview' });
  await expect(preview.locator('mark').first()).toBeVisible({ timeout: 30_000 });
  await expect(w.getByText('Only the highlighted words are trained.')).toBeVisible();
  await expect(w.getByLabel('Name')).toHaveValue('Tiny on Tiny Shakespeare (chat)');
  await w.getByLabel('Fine-tuning steps').fill('30');
  await w.getByRole('button', { name: 'Start fine-tuning' }).click();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 120_000 });
  await expect(progress(w)).toContainText('Step 30 of 30');
  await expect(w.getByRole('list', { name: 'Watch it learn' }).getByRole('listitem').first()).toContainText(
    'User: Hello! Who are you?',
  );
  await w.getByRole('button', { name: 'New run' }).click();
  await expect(w.getByRole('button', { name: 'Start fine-tuning' })).toBeVisible();
  await close();
});

test('closing and reopening the Workshop reattaches to a running fine-tune', async () => {
  const started = await openWorkshop();
  const w = started.workshop;
  await trainedTiny(w, 20);
  await openFinetune(w);
  await w.getByLabel('Fine-tuning steps').fill('100000');
  await w.getByRole('button', { name: 'Start fine-tuning' }).click();
  await expect(w.getByText('Training…', { exact: true })).toBeVisible({ timeout: 60_000 });

  await w.close();
  const reopened = started.app.waitForEvent('window');
  await started.launcher.getByRole('button', { name: '▶ Start Workshop' }).click();
  const w2 = await reopened;
  await openFinetune(w2);
  await expect(w2.getByText('Training…', { exact: true })).toBeVisible({ timeout: 30_000 });
  await w2.getByRole('button', { name: 'End training' }).click();
  await expect(w2.getByText('Finished', { exact: true })).toBeVisible({ timeout: 60_000 });
  await started.close();
});
