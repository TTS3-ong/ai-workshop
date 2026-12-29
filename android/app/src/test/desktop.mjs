// The desktop app's real phone access (app/src/main/phone-access.ts) with a stand-in for the engine, for the JVM tests.
// Prints one JSON line when it is ready; then every line on stdin is a command, answered with one line.
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { createPhoneAccess } from '../../../../app/src/main/phone-access.ts';

const subs = new Map();
const asked = [];
let next = 1;
const phones = createPhoneAccess({
  file: join(mkdtempSync(join(tmpdir(), 'aiw-android-')), 'phone.json'), port: 0, computerName: 'Desk "1"',
  request: async (method, path) => (asked.push(`${method} ${path}`), { status: 200, data: { path, text: 'ä\u2028"' } }),
  subscribe: (_run, send) => (subs.set(next, send), next++),
  unsubscribe: (id) => void subs.delete(id),
  changed: () => {}, broadcast: () => {},
});
await phones.setEnabled(true);
const commands = {
  code: () => phones.newCode(),
  send: () => (subs.forEach((s) => s({ type: 'sample', text: 'hi' })), 'ok'),
  down: () => (phones.engineDown(), 'ok'),
  subs: () => String(subs.size),
  asked: () => JSON.stringify(asked.splice(0)),
  unpair: () => (phones.state().phones.forEach((p) => phones.unpair(p.id)), 'ok'),
};
console.log('ready');
for await (const line of createInterface({ input: process.stdin })) console.log(await commands[line]());
process.exit(0);
