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
  await app.close();
});
