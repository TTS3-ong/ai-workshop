import { expect, test } from 'vitest';
import { realRunner } from '../../src/main/runner';

test('merges stdout and stderr into lines', async () => {
  const lines: string[] = [];
  const r = await realRunner(process.execPath, ['-e', "console.log('a');console.error('b')"], { onLine: (l) => lines.push(l) });
  expect(r.code).toBe(0);
  expect(r.output).toContain('a');
  expect(r.output).toContain('b');
  expect(lines.sort()).toEqual(['a', 'b']);
});

test('non-zero exit code is reported', async () => {
  const r = await realRunner(process.execPath, ['-e', 'process.exit(3)'], {});
  expect(r.code).toBe(3);
});

test('missing executable resolves with code -1', async () => {
  const r = await realRunner('definitely-not-a-real-command-aiw', [], {});
  expect(r.code).toBe(-1);
  expect(r.output.length).toBeGreaterThan(0);
});

test('timeout kills the process', async () => {
  const r = await realRunner(process.execPath, ['-e', 'setTimeout(()=>{}, 10000)'], { timeoutMs: 200 });
  expect(r.code).not.toBe(0);
});
