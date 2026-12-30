import { expect, test } from '@playwright/test';
import { openWorkshop, workshopShown } from './launch';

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
  await expect(w.getByLabel('Name')).toHaveCount(0); // it stays the same model
  await expect(w.getByRole('radio', { name: 'Sums' })).toBeChecked();
  await expect(w.getByRole('radio', { name: 'Chat' })).toHaveCount(0); // it was not fine-tuned on conversations
  await w.getByLabel('Practice steps').fill('20');
  await w.getByRole('button', { name: 'Start reward learning' }).click();

  await expect(w.getByRole('heading', { level: 3, name: 'Sums' })).toBeVisible();
  await expect(w.getByRole('img', { name: 'Right answers (%) by step' })).toBeVisible();
  await expect(w.getByRole('list', { name: 'Legend' }).getByText('Right on test sums')).toBeVisible();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 240_000 });
  await expect(w.getByRole('list', { name: 'Watch it learn' }).getByRole('listitem').first()).toContainText(/[✓✗]/);
  await expect(w.locator('.path li.done .title').last()).toHaveText('Reward learning');

  await nav.getByRole('button', { name: /^Projects/ }).click();
  await expect(w.getByRole('table', { name: 'Models' })).toContainText('Trained → Reward learning', { timeout: 10_000 });
  await expect(w.getByRole('table', { name: 'Models' }).getByRole('row')).toHaveCount(2); // the head and one model
  await close();
});

test('a bot fine-tuned on the everyday conversations practises chat', async () => {
  const { workshop: w, close } = await openWorkshop();
  await w.evaluate(async () => {
    type Answer = Promise<{ status: number; data: any }>;
    const aiw = (window as unknown as { aiw: { engineRequest: (m: string, p: string, b?: unknown) => Answer } }).aiw;
    const every = { eval_every: 20, sample_every: 20, checkpoint_every: 20, batch_size: 8 };
    const finished = async (id: string) => {
      await aiw.engineRequest('POST', `/runs/${id}/start`);
      while ((await aiw.engineRequest('GET', `/runs/${id}`)).data.status !== 'finished') await new Promise((r) => setTimeout(r, 300));
      return id;
    };
    const base = await aiw.engineRequest('POST', '/runs', {
      name: 'Reader', source: ['shakespeare', 'arithmetic'], tokenizer: { kind: 'char' }, preset: 'tiny', train: { max_steps: 20, ...every },
    });
    const bot = await aiw.engineRequest('POST', `/runs/${await finished(base.data.id)}/finetune`, {
      name: 'Chatty', dataset: 'everyday-chat', train: { max_steps: 20, ...every },
    });
    await finished(bot.data.id);
  });
  await w.reload(); // the app didn't start these runs itself, so it has to ask for them
  await workshopShown(w);

  const nav = w.getByRole('navigation', { name: 'Steps' });
  await nav.getByRole('button', { name: /Reward learning/ }).click();
  await expect(w.getByLabel('Model').locator('option')).toHaveText(['Reader']); // the name it got in training
  await expect(w.getByRole('radio', { name: 'Chat' })).toBeChecked();
  await w.getByRole('radio', { name: 'Sums' }).click();
  await w.getByRole('radio', { name: 'Chat' }).click();
  await w.getByLabel('Practice steps').fill('4'); // too few for a sample: the engine's tests look at those
  await w.getByRole('button', { name: 'Start reward learning' }).click();
  await expect(w.getByRole('list', { name: 'Legend' }).getByText('Right on test tasks')).toBeVisible();
  await expect(w.getByText('Finished', { exact: true })).toBeVisible({ timeout: 240_000 });

  await nav.getByRole('button', { name: /^7 Chat/ }).click();
  await expect(w.getByLabel('Bot').locator('option')).toHaveText(['Reader — chat fine-tuned, practised']);
  await expect(w.getByRole('region', { name: 'Memory' })).toContainText('Nothing yet');
  await close();
});
