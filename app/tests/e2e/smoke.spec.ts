import { expect, test } from '@playwright/test';
import { launchApp } from './launch';

test('launcher window opens with the app title', async () => {
  const { app, launcher } = await launchApp();
  await expect(launcher).toHaveTitle('AI Workshop');
  await expect(launcher.getByRole('heading', { name: 'AI Workshop' })).toBeVisible();
  expect(await launcher.evaluate(() => typeof (window as any).aiw)).toBe('object');
  expect(await launcher.evaluate(() => typeof (window as any).require)).toBe('undefined');
  await app.close();
});
