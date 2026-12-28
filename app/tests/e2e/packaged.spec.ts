import { _electron as electron, expect, test } from '@playwright/test';
import { spawnSync } from 'node:child_process';
import { cpSync, existsSync, mkdtempSync, readdirSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import { APP_DIR, workshopShown } from './launch';

// The packaged app (npm run build && npm run fetch-uv && npm run dist:dir). Slow, so only on request.
// The release workflow runs these tests on every system, with the app it has just built.
test.skip(process.env.AIW_E2E_PACKAGED !== '1', 'set AIW_E2E_PACKAGED=1 after npm run dist:dir');

/** Where electron-builder leaves the unpacked app on this system, and what is where inside it. */
const UNPACKED = {
  linux: { folder: 'linux-unpacked', executable: 'ai-workshop', resources: 'resources', uv: 'uv' },
  win32: { folder: 'win-unpacked', executable: 'AI Workshop.exe', resources: 'resources', uv: 'uv.exe' },
  darwin: {
    folder: 'mac-arm64/AI Workshop.app',
    executable: 'Contents/MacOS/AI Workshop',
    resources: 'Contents/Resources',
    uv: 'uv',
  },
}[process.platform as 'linux' | 'win32' | 'darwin'];

/** A copy of the unpacked app in a folder whose path has spaces, like "C:\Users\Jane Doe\...\AI Workshop". */
function packagedCopy(): string {
  const dir = join(mkdtempSync(join(tmpdir(), 'aiw packaged ')), basename(UNPACKED.folder));
  // verbatimSymlinks: the links inside a macOS app must keep pointing into the copy.
  cpSync(join(APP_DIR, 'dist', UNPACKED.folder), dir, { recursive: true, verbatimSymlinks: true });
  return dir;
}

function hasPycache(dir: string): boolean {
  return readdirSync(dir).some((e) => {
    const p = join(dir, e);
    return statSync(p).isDirectory() && (e === '__pycache__' || hasPycache(p));
  });
}

async function launchPackaged(dir: string, extraEnv: Record<string, string> = {}) {
  const userData = join(mkdtempSync(join(tmpdir(), 'aiw user ')), 'user data');
  const env = { ...process.env } as Record<string, string>;
  delete env.NODE_OPTIONS;
  const app = await electron.launch({
    executablePath: join(dir, UNPACKED.executable),
    args: process.platform === 'linux' ? ['--no-sandbox'] : [],
    env: { ...env, AIW_USER_DATA: userData, ...extraEnv },
  });
  return { app, launcher: await app.firstWindow() };
}

test('the packaged app carries the engine and uv and starts from a path with spaces', async () => {
  const dir = packagedCopy();
  const resources = join(dir, UNPACKED.resources);
  const uv = spawnSync(join(resources, 'bin', UNPACKED.uv), ['--version'], { encoding: 'utf8' });
  expect(uv.stdout).toMatch(/^uv 0\.11\.32/);
  for (const f of ['pyproject.toml', 'src/aiw_engine/model.py', 'src/aiw_engine/assets/chat_basics.jsonl']) {
    expect(existsSync(join(resources, 'engine', f)), f).toBe(true);
  }
  expect(existsSync(join(resources, 'engine', 'tests'))).toBe(false);
  expect(existsSync(join(resources, 'engine', '.venv'))).toBe(false);
  expect(hasPycache(join(resources, 'engine'))).toBe(false);

  const { app, launcher } = await launchPackaged(dir);
  await expect(launcher.getByText('First-time setup')).toBeVisible({ timeout: 60_000 });
  await app.close();
});

test('the packaged app installs its engine with the bundled uv', async () => {
  test.skip(process.env.AIW_E2E_INSTALL !== '1', 'set AIW_E2E_INSTALL=1 to run the real install');
  test.setTimeout(25 * 60_000);
  // As in install.spec.ts: PyTorch's own index may be out of reach here, PyPI has the CPU build for Linux.
  const torchIndex = { AIW_TORCH_INDEX_URL: process.env.AIW_TORCH_INDEX_URL ?? 'https://pypi.org/simple' };
  const { app, launcher } = await launchPackaged(packagedCopy(), torchIndex);
  await launcher.getByRole('button', { name: 'Install engine' }).click({ timeout: 60_000 });
  // Stop at the first outcome, so a failed setup shows its message instead of a 20-minute timeout.
  const steps = launcher.getByRole('navigation', { name: 'Steps' });
  await expect(steps.or(launcher.getByText(/^Setup failed/))).toBeVisible({ timeout: 20 * 60_000 });
  await workshopShown(launcher);
  await app.close();
});
