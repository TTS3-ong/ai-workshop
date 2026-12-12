import { existsSync, mkdtempSync, readFileSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, test } from 'vitest';
import { downloadFile } from '../../src/main/download';

const BODY = Buffer.alloc(300_000, 'a');
const servers: Server[] = [];

/** mode 'ok' sends BODY; '404' answers 404; 'stall' sends half and then nothing. */
function serve(mode: 'ok' | '404' | 'stall'): Promise<string> {
  const srv = createServer((_req, res) => {
    if (mode === '404') {
      res.writeHead(404).end('nope');
      return;
    }
    res.writeHead(200, { 'Content-Length': String(BODY.length) });
    if (mode === 'ok') res.end(BODY);
    else res.write(BODY.subarray(0, BODY.length / 2));
  });
  servers.push(srv);
  return new Promise((r) => srv.listen(0, '127.0.0.1', () => r(`http://127.0.0.1:${(srv.address() as AddressInfo).port}/f.txt`)));
}
afterEach(() => {
  for (const s of servers.splice(0)) s.closeAllConnections(), s.close();
});

const dest = () => join(mkdtempSync(join(tmpdir(), 'aiw-dl-')), 'set.txt');

describe('downloadFile', () => {
  test('writes the file and reports growing progress up to the total', async () => {
    const url = await serve('ok');
    const d = dest();
    const seen: [number, number | null][] = [];
    await downloadFile(fetch, url, d, (r, t) => seen.push([r, t]), new AbortController().signal);
    expect(readFileSync(d).length).toBe(BODY.length);
    expect(existsSync(d + '.part')).toBe(false);
    expect(seen.at(-1)).toEqual([BODY.length, BODY.length]);
    for (let i = 1; i < seen.length; i++) expect(seen[i][0]).toBeGreaterThanOrEqual(seen[i - 1][0]);
  });

  test('a 404 throws the message and leaves neither file nor .part', async () => {
    const url = await serve('404');
    const d = dest();
    await expect(downloadFile(fetch, url, d, () => {}, new AbortController().signal)).rejects.toThrow(
      'The download failed (the server answered 404).',
    );
    expect(existsSync(d)).toBe(false);
    expect(existsSync(d + '.part')).toBe(false);
  });

  test('aborting mid-way leaves neither file nor .part', async () => {
    const url = await serve('stall');
    const d = dest();
    const ac = new AbortController();
    const p = downloadFile(fetch, url, d, (r) => r > 0 && ac.abort(), ac.signal);
    await expect(p).rejects.toThrow();
    expect(existsSync(d)).toBe(false);
    expect(existsSync(d + '.part')).toBe(false);
  });

  test('a write error (e.g. a full disk) rejects instead of crashing or hanging', async () => {
    const url = await serve('ok');
    const d = join(mkdtempSync(join(tmpdir(), 'aiw-dl-')), 'missing-folder', 'set.txt');
    await expect(downloadFile(fetch, url, d, () => {}, new AbortController().signal)).rejects.toThrow();
    expect(existsSync(d)).toBe(false);
    expect(existsSync(d + '.part')).toBe(false);
  }, 10_000);
});
