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
  expect((await style('html')).bg).toBe('rgb(18, 51, 44)');
  expect((await style('h1')).font).toMatch(/^"?Spline Sans Variable/);
  expect((await style('.tagline')).font).toMatch(/^"?Spline Sans Variable/);
  expect(await install.evaluate((e) => getComputedStyle(e).fontFamily)).toMatch(/^"?Spline Sans Variable/);
  expect(
    await install.evaluate((e) => [getComputedStyle(e).backgroundColor, getComputedStyle(e).color, getComputedStyle(e).borderRadius]),
  ).toEqual(['rgb(234, 240, 226)', 'rgb(16, 36, 31)', '7px']);
  expect(await launcher.evaluate(() => document.fonts.check('600 16px "Spline Sans Variable"', 'Workshop'))).toBe(true);
  // Text for the model is set in the typewriter font, everything else in the reading font.
  const fonts = await launcher.evaluate(() => {
    const box = document.createElement('div');
    box.innerHTML =
      '<label class="field"><span>Prompt</span><textarea class="on-paper"></textarea></label>' +
      '<label class="check"><input type="checkbox"><span><span class="muted">Fewer characters to learn.</span></span></label>' +
      '<button class="choice"><span>Open model</span> <span class="muted">A small model others pretrained</span></button>';
    document.body.append(box);
    const f = (sel: string) => getComputedStyle(box.querySelector(sel)!).fontFamily;
    const out = [f('.check .muted'), f('.choice .muted'), f('.field > span'), f('textarea')];
    box.remove();
    return out;
  });
  expect(fonts.slice(0, 3).every((x) => /^"?Spline Sans Variable/.test(x))).toBe(true);
  expect(fonts[3]).toMatch(/^"?Spline Sans Mono Variable/);
  await app.close();
});

test('the launcher name is cut into three pieces, and reads as one name', async () => {
  const { app, launcher } = await launchApp();
  await expect(launcher.getByRole('heading', { name: 'AI Workshop', exact: true })).toBeVisible({ timeout: 30_000 });
  await expect(launcher.locator('h1 .piece')).toHaveText(['AI', 'Work', 'shop']);
  await app.close();
});

test('with reduced motion the launcher and its name show at once', async () => {
  const { app, launcher } = await launchApp();
  await launcher.emulateMedia({ reducedMotion: 'reduce' });
  await launcher.reload();
  await expect(launcher.locator('h1 .piece')).toHaveCount(3, { timeout: 5_000 });
  const names = await launcher.evaluate(() => ['.launcher', 'h1 .piece'].map((s) => getComputedStyle(document.querySelector(s)!).animationName));
  expect(names).toEqual(['none', 'none']);
  await app.close();
});
