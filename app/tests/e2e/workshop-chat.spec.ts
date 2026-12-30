import { expect, test, type Page } from '@playwright/test';
import { openWorkshop } from './launch';

test.setTimeout(300_000);

type Aiw = { engineRequest: (m: string, p: string, b?: unknown) => Promise<{ status: number; data: any }> };

/** A Tiny pretraining run and a chat fine-tune of it, both trained 30 steps through the engine. */
async function twoBots(w: Page): Promise<{ base: string; chat: string }> {
  return w.evaluate(async () => {
    const aiw = (window as unknown as { aiw: Aiw }).aiw;
    const every = { eval_every: 10, sample_every: 10, checkpoint_every: 10 };
    const finished = async (id: string) => {
      await aiw.engineRequest('POST', `/runs/${id}/start`);
      for (;;) {
        if ((await aiw.engineRequest('GET', `/runs/${id}`)).data.status === 'finished') return;
        await new Promise((r) => setTimeout(r, 300));
      }
    };
    const base = await aiw.engineRequest('POST', '/runs', {
      name: 'Plain Tiny', source: 'shakespeare', tokenizer: { kind: 'char' }, preset: 'tiny',
      train: { max_steps: 30, batch_size: 8, ...every },
    });
    await finished(base.data.id);
    const chat = await aiw.engineRequest('POST', `/runs/${base.data.id}/finetune`, {
      name: 'Chatty Tiny', dataset: 'chat-basics', train: { max_steps: 30, batch_size: 8, ...every },
    });
    await finished(chat.data.id);
    return { base: base.data.id as string, chat: chat.data.id as string };
  });
}

/** Fine-tune a model on the everyday conversations, 10 steps, and open Chat with it. */
async function everydayBot(w: Page, base: string): Promise<void> {
  await w.evaluate(async (parent) => {
    const aiw = (window as unknown as { aiw: Aiw }).aiw;
    const run = await aiw.engineRequest('POST', `/runs/${parent}/finetune`, {
      name: 'Remembering Tiny', dataset: 'everyday-chat', train: { max_steps: 10, batch_size: 8, eval_every: 10, sample_every: 10, checkpoint_every: 10 },
    });
    await aiw.engineRequest('POST', `/runs/${run.data.id}/start`);
    while ((await aiw.engineRequest('GET', `/runs/${run.data.id}`)).data.status !== 'finished') await new Promise((r) => setTimeout(r, 300));
  }, base);
  const nav = w.getByRole('navigation', { name: 'Steps' });
  await nav.getByRole('button', { name: /^Projects/ }).click();
  await nav.getByRole('button', { name: /^7 Chat\b/ }).click({ timeout: 30_000 });
}

const replies = (conv: ReturnType<Page['getByRole']>) => conv.locator('li.bot');

test('chat with a fine-tuned bot, then compare it with the model it came from', async () => {
  const { workshop: w, close } = await openWorkshop();
  const ids = await twoBots(w);
  // The runs were trained outside the UI: moving to another step makes the sidebar look at the runs again.
  await w.getByRole('navigation', { name: 'Steps' }).getByRole('button', { name: /^Projects/ }).click();
  await w.getByRole('navigation', { name: 'Steps' }).getByRole('button', { name: /^7 Chat\b/ }).click({ timeout: 30_000 });
  await w.getByRole('heading', { level: 2, name: 'Chat' }).waitFor();
  const bot = w.getByLabel('Bot', { exact: true });
  await expect(bot).toHaveValue(ids.base); // one model, called what it was called in training
  await expect(bot.locator('option')).toHaveText(['Plain Tiny — chat fine-tuned']);

  // While a bot is answering, switching bots or starting over would mix its late reply into another conversation.
  await w.evaluate(() => {
    const flags = window as unknown as { switchable: boolean };
    flags.switchable = false;
    new MutationObserver(() => {
      if (!document.querySelector('li.thinking')) return;
      const bot = document.querySelector<HTMLSelectElement>('select[aria-label="Bot"]');
      const box = [...document.querySelectorAll('label')].find((l) => l.textContent === 'Compare with another bot')?.querySelector('input');
      const restart = [...document.querySelectorAll('button')].find((b) => b.textContent === 'New conversation');
      if (!bot?.disabled || !box?.disabled || !restart?.disabled) flags.switchable = true;
    }).observe(document.body, { subtree: true, childList: true, attributes: true });
  });
  await w.getByLabel('Message').fill('Hello');
  await w.getByLabel('Message').press('Enter');
  const first = w.getByRole('list', { name: 'Conversation' });
  await expect(first.locator('li.user')).toHaveText('Hello');
  await expect(replies(first)).toHaveCount(1, { timeout: 60_000 });
  await expect(w.locator('.path li.done .title')).toHaveText(['Chat']);
  expect(await w.evaluate(() => (window as unknown as { switchable: boolean }).switchable)).toBe(false);
  await expect(w.getByLabel('Bot', { exact: true })).toBeEnabled();

  await w.getByLabel('Compare with another bot').check();
  await expect(w.getByLabel('Second bot')).toHaveValue(ids.base); // what it was before fine-tuning
  await w.getByLabel('Message').fill('Who are you?');
  await w.getByRole('button', { name: 'Send' }).click();
  const convs = w.getByRole('list', { name: 'Conversation' });
  await expect(convs).toHaveCount(2);
  await expect(replies(convs.nth(0))).toHaveCount(2, { timeout: 60_000 });
  await expect(replies(convs.nth(1))).toHaveCount(1, { timeout: 60_000 });

  await w.getByRole('button', { name: 'New conversation' }).click();
  await expect(convs.nth(0).locator('li')).toHaveCount(0);
  await expect(convs.nth(1).locator('li')).toHaveCount(0);
  await close();
});

test('a bot remembers facts about the user in a new conversation, until told to forget them', async () => {
  const { workshop: w, close } = await openWorkshop();
  const { base } = await twoBots(w);
  await everydayBot(w, base);
  const bot = w.getByLabel('Bot', { exact: true });
  await expect(bot.locator('option')).toHaveText(['Plain Tiny — chat fine-tuned']);
  const memory = w.getByRole('region', { name: 'Memory' });
  await expect(memory).toContainText('Nothing yet');

  await w.getByLabel('Message').fill('Hi! My name is Tom and I like pizza.');
  await w.getByLabel('Message').press('Enter');
  await expect(memory.getByRole('listitem')).toHaveText([/Your name is Tom\./, /You like pizza\./], { timeout: 60_000 });
  await w.getByRole('button', { name: 'New conversation' }).click();
  await expect(memory.getByRole('listitem')).toHaveCount(2);

  await memory.getByRole('button', { name: 'Forget: You like pizza.' }).click();
  await expect(memory.getByRole('listitem')).toHaveText([/Your name is Tom\./]);

  // It is the same memory in Chat's comparison with an earlier step.
  await w.getByLabel('Compare with another bot').check();
  await expect(w.getByRole('region', { name: /Memory/ })).toHaveCount(1);
  await close();
});

test('a bot gets a score for each skill, next to the bot it is compared with', async () => {
  const { workshop: w, close } = await openWorkshop();
  const { base, chat } = await twoBots(w);
  await everydayBot(w, base);
  const panel = w.getByRole('region', { name: 'Test' });
  await expect(panel).toContainText('Asks 50 questions for each skill');
  await panel.getByRole('button', { name: 'Test this bot' }).click();
  const scores = panel.getByRole('table', { name: 'Right answers' });
  await expect(scores.getByRole('row', { name: /^All together \d+ of \d+$/ })).toBeVisible({ timeout: 120_000 });
  await expect(scores.getByRole('row', { name: /^Spelling \d+ of 50$/ })).toBeVisible();
  await expect(scores.getByRole('row', { name: /^Simple facts \d+ of 50$/ })).toBeVisible();
  await expect(panel.getByRole('button')).toHaveCount(0); // the same questions would only give the same score

  // The score is kept. A bot fine-tuned on other conversations has none.
  const nav = w.getByRole('navigation', { name: 'Steps' });
  await nav.getByRole('button', { name: /^Projects/ }).click();
  await nav.getByRole('button', { name: /^7 Chat\b/ }).click();
  await expect(scores.getByRole('row', { name: /^All together \d+ of \d+$/ })).toBeVisible();
  await w.getByLabel('Compare with another bot').check();
  await w.getByLabel('Second bot').selectOption(chat);
  await expect(scores.getByRole('columnheader')).toHaveText(['Right of 50', 'Bot', 'Second bot']);
  await expect(scores.getByRole('row', { name: /^Spelling \d+ –$/ })).toBeVisible();
  await expect(panel.getByRole('button')).toHaveCount(0);
  await close();
});
