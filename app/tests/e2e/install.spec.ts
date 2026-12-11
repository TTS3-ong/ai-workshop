import { expect, test } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { launchApp } from './launch';

// Downloads Python and PyTorch: several minutes. Run with AIW_E2E_INSTALL=1.
test.skip(process.env.AIW_E2E_INSTALL !== '1', 'set AIW_E2E_INSTALL=1 to run the real install');

test('first run installs the engine; the next start goes straight to ready', async () => {
  test.setTimeout(20 * 60_000);
  const env = { AIW_TORCH_INDEX_URL: process.env.AIW_TORCH_INDEX_URL ?? 'https://pypi.org/simple' };

  const first = await launchApp(env);
  await first.launcher.getByRole('button', { name: 'Install engine' }).click({ timeout: 30_000 });
  await expect(first.launcher.getByText('Step 1 of 5')).toBeVisible({ timeout: 60_000 });
  await expect(first.launcher.getByText('Engine: ready')).toBeVisible({ timeout: 15 * 60_000 });

  const marker = JSON.parse(readFileSync(join(first.userData, 'data', 'engine', 'engine.json'), 'utf-8'));
  expect(marker.variant).toBe('cpu');
  await first.app.close();

  const second = await launchApp(env, first.userData);
  await expect(second.launcher.getByText('Engine: ready')).toBeVisible({ timeout: 60_000 });
  await expect(second.launcher.getByText('First-time setup')).toHaveCount(0);
  await second.app.close();
});
