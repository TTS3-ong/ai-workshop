// Release check: the pushed tag must be "v" plus the app version in app/package.json.
// Usage: node scripts/check-version.mjs <tag>
import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export function tagMatches(tag, version) {
  return tag === `v${version}`;
}

function runDirectly() {
  if (!process.argv[1]) return false;
  const norm = (p) => (process.platform === 'win32' ? resolve(p).toLowerCase() : resolve(p));
  return norm(fileURLToPath(import.meta.url)) === norm(process.argv[1]);
}

if (runDirectly()) {
  const tag = process.argv[2] ?? '';
  const pkg = join(dirname(fileURLToPath(import.meta.url)), '..', 'package.json');
  const { version } = JSON.parse(readFileSync(pkg, 'utf8'));
  if (!tagMatches(tag, version)) {
    console.error(`Tag ${tag} does not match the app version ${version} in app/package.json.`);
    process.exit(1);
  }
}
