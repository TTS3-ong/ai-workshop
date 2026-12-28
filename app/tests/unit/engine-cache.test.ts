import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, expect, test, vi } from 'vitest';

type Reply = { status: number; data: unknown };

let cache: typeof import('../../src/renderer/engine-cache');
let asked: { method: string; path: string; body: unknown; answer: (r: Reply) => Promise<void> }[];

beforeEach(async () => {
  vi.resetModules(); // each test starts with an empty cache
  asked = [];
  vi.stubGlobal('window', {
    aiw: {
      engineRequest: (method: string, path: string, body?: unknown) =>
        new Promise<Reply>((resolve) => {
          asked.push({
            method,
            path,
            body,
            answer: async (r) => {
              resolve(r);
              await new Promise((done) => setTimeout(done));
            },
          });
        }),
    },
  });
  cache = await import('../../src/renderer/engine-cache');
});
afterEach(() => vi.unstubAllGlobals());

/** What a component that asks for `path` shows at this moment. */
function shown(path: string, body?: unknown): { data: unknown; error: string | null } {
  let answer: { data: unknown; error: string | null } = { data: null, error: null };
  function Probe() {
    answer = cache.useEngine(path, 'It could not be loaded.', body);
    return null;
  }
  renderToStaticMarkup(createElement(Probe));
  return answer;
}

test('an answer is kept: the next time it is shown at once', async () => {
  cache.look('/runs');
  expect(shown('/runs')).toEqual({ data: null, error: null });
  await asked[0].answer({ status: 200, data: ['a'] });
  expect(shown('/runs')).toEqual({ data: ['a'], error: null });
});

test('a question already on its way is not asked twice', async () => {
  cache.look('/runs');
  cache.look('/runs');
  expect(asked).toHaveLength(1);
  await asked[0].answer({ status: 200, data: [] });
  cache.look('/runs');
  expect(asked).toHaveLength(2);
});

test('after a change the engine is asked again, even when an older question is still open', async () => {
  cache.look('/runs');
  const done = cache.reload('/runs');
  await asked[0].answer({ status: 200, data: ['before'] });
  expect(asked).toHaveLength(2);
  await asked[1].answer({ status: 200, data: ['after'] });
  await done;
  expect(shown('/runs').data).toEqual(['after']);
});

test('while the engine is down its last answer stays', async () => {
  cache.look('/runs');
  await asked[0].answer({ status: 200, data: ['a'] });
  cache.look('/runs');
  await asked[1].answer({ status: 503, data: { error: 'The engine is not running.' } });
  expect(shown('/runs')).toEqual({ data: ['a'], error: null });
});

test("a refusal shows the engine's reason, or the fallback", async () => {
  cache.look('/a');
  await asked[0].answer({ status: 404, data: { error: 'Not here.' } });
  expect(shown('/a')).toEqual({ data: null, error: 'Not here.' });
  cache.look('/b');
  await asked[1].answer({ status: 500, data: null });
  expect(shown('/b')).toEqual({ data: null, error: 'It could not be loaded.' });
});

test('the same path with another body is another question', async () => {
  cache.look('/x');
  await asked[0].answer({ status: 200, data: 1 });
  expect(shown('/x', { source: 'a' }).data).toBeNull();
  expect(shown('/x').data).toBe(1);
});

test('answers nobody shows are dropped, oldest first', async () => {
  for (let i = 0; i < 60; i += 1) {
    cache.look(`/p${i}`);
    await asked[i].answer({ status: 200, data: i });
  }
  expect(shown('/p59').data).toBe(59);
  expect(shown('/p0').data).toBeNull();
});
