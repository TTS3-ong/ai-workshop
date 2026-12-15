import { readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, test } from 'vitest';

const SRC = resolve(__dirname, '../../src');

function files(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? files(join(dir, e.name)) : [join(dir, e.name)]));
}

describe('source file names', () => {
  // Windows ignores letter case, so './Tour' could load tour.ts instead of Tour.tsx there.
  test('no two modules differ only in letter case', () => {
    const seen = new Map<string, string>();
    const clashes: string[] = [];
    for (const f of files(SRC)) {
      const key = f.replace(/\.(tsx|ts)$/, '').toLowerCase();
      if (seen.has(key)) clashes.push(`${seen.get(key)} / ${f}`);
      else seen.set(key, f);
    }
    expect(clashes).toEqual([]);
  });
});
