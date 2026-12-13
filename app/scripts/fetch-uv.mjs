// Downloads the pinned uv (the Python installer the app ships with) into vendor/uv,
// so electron-builder can put it in the app's resources. Usage: node scripts/fetch-uv.mjs
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { chmodSync, copyFileSync, mkdirSync, mkdtempSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const UV_VERSION = '0.11.32';

const ASSETS = {
  'win32/x64': {
    file: 'uv-x86_64-pc-windows-msvc.zip',
    binary: 'uv.exe',
    sha256: 'acfde570451cfdb8689fa159a138ee805ba4e241c466432750302c86254b0984',
  },
  'darwin/arm64': {
    file: 'uv-aarch64-apple-darwin.tar.gz',
    binary: 'uv',
    sha256: 'ed336d0ba49db8ef89b2b41fffa372ce63bd032f22a56f001c265891aec32829',
  },
  'linux/x64': {
    file: 'uv-x86_64-unknown-linux-gnu.tar.gz',
    binary: 'uv',
    sha256: 'aab924fd522efd06f1c5f3b93a243864fc453132c94b2dc49f1371b528a4b967',
  },
};

/** The uv release file for a platform and CPU, with its checksum and the binary's name. */
export function uvAsset(platform, arch) {
  const asset = ASSETS[`${platform}/${arch}`];
  if (!asset) throw new Error(`No uv build for ${platform}/${arch}.`);
  return { ...asset };
}

export function checkSha256(data, expected) {
  const actual = createHash('sha256').update(data).digest('hex');
  if (actual !== expected) throw new Error('The uv download does not match its checksum.');
}

/** The first file called `name` under `dir`. */
function findFile(dir, name) {
  for (const entry of readdirSync(dir)) {
    const p = join(dir, entry);
    if (statSync(p).isDirectory()) {
      const found = findFile(p, name);
      if (found) return found;
    } else if (entry === name) {
      return p;
    }
  }
  return null;
}

async function main() {
  const appDir = join(dirname(fileURLToPath(import.meta.url)), '..');
  const asset = uvAsset(process.platform, process.arch);
  const url = `https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/${asset.file}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Downloading ${url} failed: HTTP ${res.status}`);
  const data = Buffer.from(await res.arrayBuffer());
  checkSha256(data, asset.sha256);

  const work = mkdtempSync(join(tmpdir(), 'aiw-uv-'));
  try {
    const archive = join(work, asset.file);
    writeFileSync(archive, data);
    // tar reads .zip too on Windows and macOS (bsdtar); Linux gets a .tar.gz.
    execFileSync('tar', ['-xf', archive, '-C', work]);
    const binary = findFile(work, asset.binary);
    if (!binary) throw new Error(`${asset.file} has no ${asset.binary}.`);
    const outDir = join(appDir, 'vendor', 'uv');
    rmSync(outDir, { recursive: true, force: true });
    mkdirSync(outDir, { recursive: true });
    const out = join(outDir, asset.binary);
    copyFileSync(binary, out);
    if (process.platform !== 'win32') chmodSync(out, 0o755);
    console.log(`uv ${UV_VERSION} → vendor/uv/${asset.binary}`);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

/** True when this file was started with `node scripts/fetch-uv.mjs` (not imported by a test). */
function runDirectly() {
  if (!process.argv[1]) return false;
  const norm = (p) => (process.platform === 'win32' ? resolve(p).toLowerCase() : resolve(p));
  return norm(fileURLToPath(import.meta.url)) === norm(process.argv[1]);
}

if (runDirectly()) {
  main().catch((err) => {
    console.error(err instanceof Error ? err.message : err);
    process.exit(1);
  });
}
