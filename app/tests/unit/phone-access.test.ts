import { createSocket } from 'node:dgram';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { request } from 'node:https';
import type { IncomingMessage } from 'node:http';
import { createServer, type AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, expect, test, vi } from 'vitest';
import { createPhoneAccess, type PhoneAccess } from '../../src/main/phone-access';
import type { PhoneAccessState, PhoneChange } from '../../src/shared/types';

const open: PhoneAccess[] = [];
afterEach(async () => {
  vi.useRealTimers();
  await Promise.all(open.splice(0).map((p) => p.close()));
});

function setup(file = join(mkdtempSync(join(tmpdir(), 'aiw-phone-')), 'phone.json'), port = 0) {
  const asked: string[] = [];
  const changes: PhoneChange[] = [];
  const states: PhoneAccessState[] = [];
  const subs = new Map<number, { runId: string; send: (e: unknown) => void }>();
  const engine = { ready: true, starting: false };
  let next = 1;
  const phone = createPhoneAccess({
    file, port, computerName: 'Desk', patienceMs: 300,
    request: async (method, path) => {
      if (engine.starting) return new Promise(() => {}); // waits until the engine is ready
      if (!engine.ready) return { status: 503, data: { error: 'Engine is not running.' } };
      asked.push(`${method} ${path}`);
      if (path === '/runs/busy/start') return { status: 409, data: { error: 'Another run is already training. Stop it first.' } };
      return { status: 200, data: { path } };
    },
    subscribe: (runId, send) => (subs.set(next, { runId, send }), next++),
    unsubscribe: (id) => void subs.delete(id),
    changed: (c) => changes.push(c),
    broadcast: (s) => states.push(s),
  });
  open.push(phone);
  return { phone, file, asked, changes, states, subs, engine };
}

function call(port: number, method: string, path: string, token?: string, body?: unknown): Promise<IncomingMessage> {
  return new Promise((resolve, reject) => {
    const req = request({
      host: '127.0.0.1', port, method, path, rejectUnauthorized: false, agent: false,
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    }, resolve);
    req.on('error', reject);
    req.end(body === undefined ? undefined : JSON.stringify(body));
  });
}

async function ask(port: number, method: string, path: string, token?: string, body?: unknown) {
  const res = await call(port, method, path, token, body);
  let text = '';
  for await (const chunk of res) text += chunk;
  return { status: res.statusCode, data: JSON.parse(text) as any };
}

async function paired(s = setup()) {
  await s.phone.setEnabled(true);
  const { c } = JSON.parse((await s.phone.newCode())!);
  const { data } = await ask(s.phone.port(), 'POST', '/pair', undefined, { code: c, name: 'Pixel' });
  return { ...s, port: s.phone.port(), token: data.token as string };
}

/** Collects a live view's lines. */
async function live(port: number, token: string, id = 'r1') {
  const res = await call(port, 'GET', `/runs/${id}/events`, token);
  const events: unknown[] = [];
  const lines: string[] = [];
  let ended = false;
  let rest = '';
  res.on('data', (d) => {
    const parts = (rest + d).split('\n');
    rest = parts.pop()!;
    for (const line of parts) { lines.push(line); events.push(...JSON.parse(line)); }
  });
  res.on('error', () => {});
  res.on('close', () => (ended = true));
  return { events, lines, ended: () => ended };
}

test('off until it is switched on, and closed again when it is switched off', async () => {
  const { phone } = setup();
  expect(phone.state()).toEqual({ enabled: false, error: null, phones: [] });
  await phone.start();
  expect(await phone.newCode()).toBeNull();
  expect(await phone.setEnabled(true)).toMatchObject({ enabled: true, error: null });
  const port = phone.port();
  expect((await ask(port, 'GET', '/runs')).status).toBe(401);
  await phone.setEnabled(false);
  await expect(ask(port, 'GET', '/runs')).rejects.toThrow();
});

test('a code pairs one phone, once', async () => {
  const { phone, states } = setup();
  await phone.setEnabled(true);
  const { v, f, c } = JSON.parse((await phone.newCode())!);
  expect(v).toBe(1);
  expect(f).toMatch(/^[0-9a-f]{64}$/);
  const port = phone.port();
  expect((await ask(port, 'POST', '/pair', undefined, { code: 'wrong', name: 'x' })).status).toBe(403);
  const ok = await ask(port, 'POST', '/pair', undefined, { code: c, name: 'Pixel' });
  expect(ok).toMatchObject({ status: 200, data: { computer: 'Desk' } });
  expect((await ask(port, 'POST', '/pair', undefined, { code: c, name: 'Other' })).status).toBe(403);
  expect(phone.state().phones.map((p) => p.name)).toEqual(['Pixel']);
  expect(states.at(-1)!.phones).toHaveLength(1);
  expect(await ask(port, 'GET', '/hello', ok.data.token)).toEqual({ status: 200, data: { computer: 'Desk', ready: true } });
});

test('a code stops working after ten minutes, and when a newer one is shown', async () => {
  const { phone } = setup();
  await phone.setEnabled(true);
  const first = JSON.parse((await phone.newCode())!).c;
  const second = JSON.parse((await phone.newCode())!).c;
  expect((await ask(phone.port(), 'POST', '/pair', undefined, { code: first })).status).toBe(403);
  vi.useFakeTimers({ toFake: ['Date'], now: Date.now() + 11 * 60_000 });
  expect((await ask(phone.port(), 'POST', '/pair', undefined, { code: second })).status).toBe(403);
});

test('a paired phone can watch and control runs', async () => {
  const { port, token, asked, changes } = await paired();
  for (const path of ['/runs', '/runs/20261229-101010-abcdef']) {
    expect(await ask(port, 'GET', path, token)).toEqual({ status: 200, data: { path } });
  }
  for (const action of ['start', 'stop', 'finish', 'delete']) {
    expect((await ask(port, 'POST', `/runs/r1/${action}`, token, { secret: 1 })).status).toBe(200);
  }
  expect(changes.map((c) => c.action)).toEqual(['start', 'stop', 'finish', 'delete']);
  expect(asked).toHaveLength(6);
  const busy = await ask(port, 'POST', '/runs/busy/start', token);
  expect(busy).toEqual({ status: 409, data: { error: 'Another run is already training. Stop it first.' } });
  expect(changes).toHaveLength(4);
});

test('nothing else reaches the engine', async () => {
  const { port, token, asked } = await paired();
  const refused: [string, string][] = [
    ['POST', '/shutdown'], ['POST', '/runs'], ['POST', '/runs/r1'], ['POST', '/runs/r1/chat'], ['POST', '/runs/r1/export'],
    ['POST', '/runs/import'], ['GET', '/runs/r1/memory'], ['GET', '/hardware'], ['GET', '/runs/../shutdown'], ['GET', '/runs/%2e%2e'],
    ['GET', '/runs?x=1'], ['GET', '/runs/r1/start'], ['DELETE', '/runs/r1'], ['POST', '/runs/r1/events'],
  ];
  for (const [method, path] of refused) expect((await ask(port, method, path, token)).status, `${method} ${path}`).toBe(404);
  expect((await ask(port, 'GET', '/runs', 'f'.repeat(64))).status).toBe(401);
  expect(asked).toEqual([]);
});

test('the live view sends events together and in order', async () => {
  const { port, token, subs } = await paired();
  const view = await live(port, token);
  await vi.waitFor(() => expect(view.lines).toEqual(['[]']));
  const [sub] = subs.values();
  expect(sub.runId).toBe('r1');
  for (let step = 1; step <= 500; step++) sub.send({ type: 'step', step });
  sub.send({ type: 'stopped', step: 500 });
  await vi.waitFor(() => expect(view.events).toHaveLength(501));
  expect(view.lines.length).toBeLessThan(5);
  expect(view.events.at(-1)).toEqual({ type: 'stopped', step: 500 });
});

test('the live view ends when the engine stops, and says so when it is not running', async () => {
  const { phone, port, token, subs, engine } = await paired();
  const view = await live(port, token);
  phone.engineDown();
  await vi.waitFor(() => expect(view.ended()).toBe(true));
  await vi.waitFor(() => expect(subs.size).toBe(0));
  engine.ready = false;
  expect((await ask(port, 'GET', '/runs/r1/events', token)).status).toBe(503);
  expect((await ask(port, 'GET', '/hello', token)).data).toEqual({ computer: 'Desk', ready: false });
});

test('while the engine starts, the phone hears that it is not running yet', async () => {
  const { port, token, engine } = await paired();
  engine.starting = true;
  expect((await ask(port, 'GET', '/runs', token)).status).toBe(503);
  expect((await ask(port, 'GET', '/hello', token)).data).toEqual({ computer: 'Desk', ready: false });
});

test('a phone that stopped reading is hung up on', async () => {
  const { port, token, subs } = await paired();
  const res = await call(port, 'GET', '/runs/r1/events', token);
  res.on('error', () => {});
  res.pause();
  const [sub] = subs.values();
  const text = 'x'.repeat(400_000);
  await vi.waitFor(() => {
    sub.send({ type: 'sample', text });
    expect(subs.size).toBe(0);
  }, { timeout: 30_000, interval: 60 });
});

test('an unpaired phone is locked out at once', async () => {
  const { phone, port, token } = await paired();
  const view = await live(port, token);
  expect(phone.unpair(phone.state().phones[0].id).phones).toEqual([]);
  await vi.waitFor(() => expect(view.ended()).toBe(true));
  expect((await ask(port, 'GET', '/runs', token)).status).toBe(401);
});

test('a paired phone still works after a restart, and the file does not hold its token', async () => {
  const first = await paired();
  const f = JSON.parse((await first.phone.newCode())!).f;
  await first.phone.close();
  expect(readFileSync(first.file, 'utf8')).not.toContain(first.token);
  const again = setup(first.file);
  await again.phone.start();
  expect((await ask(again.phone.port(), 'GET', '/runs', first.token)).status).toBe(200);
  expect(JSON.parse((await again.phone.newCode())!).f).toBe(f);
});

test('a damaged file means pairing again, not a crash', async () => {
  const { file } = setup();
  writeFileSync(file, '{"enabled":true,"cert":"nonsense"');
  const { phone } = setup(file);
  await phone.start();
  expect(phone.state()).toEqual({ enabled: false, error: null, phones: [] });
  expect((await phone.setEnabled(true)).enabled).toBe(true);
});

test('a port another program uses is reported', async () => {
  const other = createServer().listen(0, '0.0.0.0');
  await new Promise((r) => other.once('listening', r));
  const { port } = other.address() as AddressInfo;
  const { phone } = setup(undefined, port);
  expect((await phone.setEnabled(true)).error).toContain(`port ${port}`);
  expect(await phone.newCode()).toBeNull();
  await phone.setEnabled(false);
  await new Promise((r) => other.close(r));
  expect((await phone.setEnabled(true)).error).toBeNull();
});

test('a phone finds the computer again, but only the computer it knows', async () => {
  const { phone } = setup();
  await phone.setEnabled(true);
  const mark = JSON.parse((await phone.newCode())!).f.slice(0, 16);
  const heard: string[] = [];
  const u = createSocket('udp4');
  u.on('message', (m) => heard.push(m.toString()));
  u.send(`AIW? ${'0'.repeat(16)}`, phone.port(), '127.0.0.1');
  u.send('hello', phone.port(), '127.0.0.1');
  await vi.waitFor(() => {
    u.send(`AIW? ${mark}`, phone.port(), '127.0.0.1');
    expect(heard.length).toBeGreaterThan(0);
  });
  expect(new Set(heard)).toEqual(new Set([`AIW! ${mark}`]));
  u.close();
});
