import { expect, test } from '@playwright/test';
import { launchApp } from './launch';

test('the launcher has the new look', async () => {
  const { app, launcher } = await launchApp();
  const install = launcher.getByRole('button', { name: 'Install engine' });
  await expect(install).toBeVisible({ timeout: 30_000 });
  await launcher.evaluate(() => document.fonts.ready);
  const style = (sel: string) =>
    launcher
      .locator(sel)
      .first()
      .evaluate((e) => {
        const s = getComputedStyle(e);
        return { font: s.fontFamily, bg: s.backgroundColor, color: s.color, radius: s.borderRadius };
      });
  expect((await style('html')).bg).toBe('rgb(10, 10, 10)');
  expect((await style('h1')).font).toMatch(/^"?IBM Plex Mono/);
  expect((await style('.tagline')).font).toMatch(/^"?IBM Plex Sans/);
  expect(await install.evaluate((e) => getComputedStyle(e).fontFamily)).toMatch(/^"?IBM Plex Mono/);
  expect(
    await install.evaluate((e) => [getComputedStyle(e).backgroundColor, getComputedStyle(e).color, getComputedStyle(e).borderRadius]),
  ).toEqual(['rgb(255, 255, 255)', 'rgb(0, 0, 0)', '0px']);
  expect(await launcher.evaluate(() => document.fonts.check('600 16px "IBM Plex Mono"'))).toBe(true);
  // Text areas and explanations inside labels keep the reading font, whatever rule comes later.
  const fonts = await launcher.evaluate(() => {
    const box = document.createElement('div');
    box.innerHTML =
      '<label class="field"><span>Prompt</span><textarea></textarea></label>' +
      '<label class="check"><input type="checkbox"><span><span class="muted">Fewer characters to learn.</span></span></label>' +
      '<button class="choice"><span>Open model</span> <span class="muted">A small model others pretrained</span></button>';
    document.body.append(box);
    const f = (sel: string) => getComputedStyle(box.querySelector(sel)!).fontFamily;
    const out = [f('textarea'), f('.check .muted'), f('.choice .muted'), f('.field > span')];
    box.remove();
    return out;
  });
  expect(fonts.slice(0, 3).every((x) => /^"?IBM Plex Sans/.test(x))).toBe(true);
  expect(fonts[3]).toMatch(/^"?IBM Plex Mono/);
  await app.close();
});

test('the launcher name types out and then stays', async () => {
  const { app, launcher } = await launchApp();
  await expect(launcher.getByRole('heading', { name: 'AI Workshop' })).toBeVisible({ timeout: 30_000 });
  await expect(launcher.locator('h1 .typed')).toHaveText('AI Workshop', { timeout: 3_000 });
  await app.close();
});

test('with reduced motion the full name shows at once', async () => {
  const { app, launcher } = await launchApp();
  await launcher.emulateMedia({ reducedMotion: 'reduce' });
  await launcher.reload();
  await expect(launcher.locator('h1 .typed')).toHaveText('AI Workshop', { timeout: 500 });
  expect(await launcher.locator('h1 .cursor').evaluate((e) => getComputedStyle(e).animationName)).toBe('none');
  await app.close();
});
