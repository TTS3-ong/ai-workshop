import { createHash, randomBytes, timingSafeEqual, X509Certificate } from 'node:crypto';
import { createSocket, type Socket } from 'node:dgram';
import { readFileSync, renameSync, writeFileSync } from 'node:fs';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { createServer, type Server } from 'node:https';
import { networkInterfaces } from 'node:os';
import { toDataURL } from 'qrcode';
import { generate } from 'selfsigned';
import type { EngineResponse, PhoneAccessState, PhoneChange } from '../shared/types';

/** TCP: the phone's requests, over HTTPS. UDP: how a phone finds the computer after its address changed. */
export const PHONE_PORT = 47615;
const CODE_LIFETIME_MS = 10 * 60_000;
/** Training steps can come hundreds of times a second; a phone gets them together this often. */
const SEND_EVERY_MS = 250;
/** An empty line this often tells the phone that the connection still works. */
const HEARTBEAT_MS = 10_000;
/** A phone that fell asleep reads nothing: hang up instead of keeping everything for it. */
const MAX_UNREAD_BYTES = 1_000_000;
const MAX_BODY_BYTES = 4096;
/** While the engine starts, questions wait for it. Answer before the phone gives up and calls the computer unreachable. */
const PATIENCE_MS = 8000;

interface PairedPhone {
  id: string;
  name: string;
  /** SHA-256 of the phone's token. The token itself is only on the phone. */
  tokenHash: string;
}

/** phone.json. The key and certificate stay the same, so a paired phone always recognises this computer. */
interface Stored {
  enabled: boolean;
  key: string;
  cert: string;
  phones: PairedPhone[];
}

export interface PhoneAccessDeps {
  file: string;
  port?: number;
  patienceMs?: number;
  computerName: string;
  request: (method: 'GET' | 'POST', path: string) => Promise<EngineResponse>;
  subscribe: (runId: string, send: (event: unknown) => void) => number;
  unsubscribe: (id: number) => void;
  /** A phone changed a run. */
  changed: (change: PhoneChange) => void;
  broadcast: (state: PhoneAccessState) => void;
}

const sha256 = (text: string) => createHash('sha256').update(text).digest('hex');
const sameHash = (a: string, b: string) => a.length === b.length && timingSafeEqual(Buffer.from(a), Buffer.from(b));
/** A certificate's SHA-256 in hex: what the phone checks instead of a certificate authority. */
const fingerprintOf = (cert: string) => new X509Certificate(cert).fingerprint256.replaceAll(':', '').toLowerCase();

/** This computer's addresses in its networks. */
function addresses(): string[] {
  return Object.values(networkInterfaces())
    .flatMap((list) => list ?? [])
    .filter((a) => a.family === 'IPv4' && !a.internal && !a.address.startsWith('169.254.'))
    .map((a) => a.address);
}

function load(file: string): Stored | null {
  try {
    const s = JSON.parse(readFileSync(file, 'utf8')) as Stored;
    fingerprintOf(s.cert);
    return typeof s.key === 'string' && Array.isArray(s.phones) ? s : null;
  } catch {
    return null; // not there yet, or damaged: phones pair again
  }
}

async function readJson(req: IncomingMessage): Promise<Record<string, unknown>> {
  let text = '';
  for await (const chunk of req) {
    text += chunk;
    if (text.length > MAX_BODY_BYTES) return {};
  }
  try {
    const body = JSON.parse(text);
    return body && typeof body === 'object' ? body : {};
  } catch {
    return {};
  }
}

function answer(res: ServerResponse, status: number, data: unknown): void {
  res.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(data));
}

/**
 * Lets paired phones in the same network watch and control runs. The engine itself stays closed to the network:
 * a phone reaches only the requests listed in `handle`, never the engine or its token.
 */
export function createPhoneAccess(deps: PhoneAccessDeps) {
  const port = deps.port ?? PHONE_PORT;
  let stored = load(deps.file);
  let server: Server | null = null;
  let finder: Socket | null = null;
  let error: string | null = null;
  let code: { hash: string; expires: number } | null = null;
  /** Open live views, each with the phone it belongs to. */
  const streams = new Map<ServerResponse, string>();
  /** Switching on and off, one after the other. */
  let switching: Promise<unknown> = Promise.resolve();

  const state = (): PhoneAccessState => ({
    enabled: stored?.enabled ?? false,
    error,
    phones: (stored?.phones ?? []).map(({ id, name }) => ({ id, name })),
  });

  function save(next: Stored): void {
    const tmp = `${deps.file}.tmp`;
    writeFileSync(tmp, JSON.stringify(next, null, 2), { encoding: 'utf8', mode: 0o600 }); // it holds the private key
    renameSync(tmp, deps.file);
    stored = next;
  }

  async function ask(path: string): Promise<EngineResponse> {
    let timer: NodeJS.Timeout | undefined;
    const late = new Promise<EngineResponse>((resolve) => {
      timer = setTimeout(() => resolve({ status: 503, data: { error: 'Engine is not running.' } }), deps.patienceMs ?? PATIENCE_MS);
    });
    return Promise.race([deps.request('GET', path), late]).finally(() => clearTimeout(timer));
  }

  function endStreams(phoneId?: string): void {
    for (const [res, owner] of streams) if (phoneId === undefined || owner === phoneId) res.destroy();
  }

  async function pair(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const body = await readJson(req);
    const given = typeof body.code === 'string' ? sha256(body.code) : '';
    if (!stored || !code || Date.now() > code.expires || !sameHash(given, code.hash)) {
      answer(res, 403, { error: 'This code no longer works. Show a new one on the computer: Settings, Phone access.' });
      return;
    }
    code = null;
    const token = randomBytes(32).toString('hex');
    const name = (typeof body.name === 'string' && body.name.trim().slice(0, 60)) || 'Phone';
    save({ ...stored, phones: [...stored.phones, { id: randomBytes(6).toString('hex'), name, tokenHash: sha256(token) }] });
    answer(res, 200, { token, computer: deps.computerName });
    deps.broadcast(state());
  }

  function stream(runId: string, phoneId: string, res: ServerResponse): void {
    let waiting: unknown[] = [];
    let timer: NodeJS.Timeout | null = null;
    const send = () => {
      timer = null;
      if (res.writableLength > MAX_UNREAD_BYTES) return void res.destroy();
      res.write(`${JSON.stringify(waiting)}\n`);
      waiting = [];
    };
    const sub = deps.subscribe(runId, (event) => {
      waiting.push(event);
      timer ??= setTimeout(send, SEND_EVERY_MS);
    });
    const heartbeat = setInterval(() => timer ?? send(), HEARTBEAT_MS);
    streams.set(res, phoneId);
    res.on('close', () => {
      streams.delete(res);
      clearInterval(heartbeat);
      if (timer) clearTimeout(timer);
      deps.unsubscribe(sub);
    });
    res.writeHead(200, { 'Content-Type': 'application/x-ndjson' });
    send();
  }

  async function handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const { method, url = '' } = req;
    if (method === 'POST' && url === '/pair') return pair(req, res);

    const given = sha256(/^Bearer (.+)$/.exec(req.headers.authorization ?? '')?.[1] ?? '');
    const phone = stored?.phones.find((p) => sameHash(p.tokenHash, given));
    if (!phone) return answer(res, 401, { error: 'This phone is not paired with the computer.' });
    if (method === 'GET' && url === '/hello') {
      const engine = await ask('/health');
      return answer(res, 200, { computer: deps.computerName, ready: engine.status === 200 });
    }

    const run = /^\/runs(?:\/([A-Za-z0-9-]+)(?:\/([a-z]+))?)?$/.exec(url);
    const [, id, action] = run ?? [];
    if (run && method === 'GET' && action === undefined) {
      const r = await ask(url);
      return answer(res, r.status, r.data);
    }
    if (method === 'GET' && action === 'events') {
      const r = await ask('/health');
      return r.status === 200 ? stream(id, phone.id, res) : answer(res, r.status, r.data);
    }
    if (method === 'POST' && (action === 'start' || action === 'stop' || action === 'finish' || action === 'delete')) {
      const r = await deps.request('POST', url);
      if (r.status === 200) deps.changed({ runId: id, action });
      return answer(res, r.status, r.data);
    }
    answer(res, 404, { error: 'The phone app cannot do this.' });
  }

  async function open(): Promise<void> {
    if (server || !stored?.enabled) return;
    const s = createServer({ key: stored.key, cert: stored.cert, minVersion: 'TLSv1.2' }, (req, res) => {
      handle(req, res).catch(() => {
        if (res.headersSent) res.destroy();
        else answer(res, 500, { error: 'That did not work. Try again.' });
      });
    });
    s.maxConnections = 64;
    try {
      await new Promise<void>((resolve, reject) => {
        s.once('error', reject);
        s.listen(port, '0.0.0.0', resolve);
      });
    } catch (err) {
      const taken = (err as NodeJS.ErrnoException).code === 'EADDRINUSE';
      error = taken
        ? `Phones can't connect: another program uses port ${port}. Close it, then switch this off and on.`
        : `Phones can't connect: ${(err as Error).message}`;
      return;
    }
    s.on('error', () => {}); // one failed connection must not end the app
    server = s;
    error = null;

    // Only the phone that knows this computer's certificate gets an answer.
    const mark = fingerprintOf(stored.cert).slice(0, 16);
    const u = createSocket('udp4');
    u.on('error', () => {}); // without it phones still connect, as long as the address stays the same
    u.on('message', (msg, from) => {
      if (msg.toString('latin1') === `AIW? ${mark}`) u.send(`AIW! ${mark}`, from.port, from.address);
    });
    u.bind(boundPort());
    finder = u;
  }

  function boundPort(): number {
    const a = server?.address();
    return a && typeof a === 'object' ? a.port : port;
  }

  async function close(): Promise<void> {
    const s = server;
    const u = finder;
    server = null;
    finder = null;
    code = null;
    error = null;
    endStreams();
    if (u) await new Promise<void>((resolve) => u.close(() => resolve()));
    if (!s) return;
    const closed = new Promise<void>((resolve) => s.close(() => resolve()));
    s.closeAllConnections();
    await closed;
  }

  function queued<T>(work: () => Promise<T>): Promise<T> {
    const next = switching.then(work);
    switching = next.catch(() => {});
    return next;
  }

  return {
    state,
    port: boundPort,

    /** Open for phones again if it was on when the app last ran. */
    start: () => queued(open),

    setEnabled: (on: boolean): Promise<PhoneAccessState> =>
      queued(async () => {
        if (!on) {
          if (stored) save({ ...stored, enabled: false });
          await close();
        } else {
          if (stored) save({ ...stored, enabled: true });
          else {
            const pems = await generate([{ name: 'commonName', value: 'AI Workshop' }], {
              keyType: 'ec',
              algorithm: 'sha256',
              notAfterDate: new Date('2099-12-31'),
            });
            save({ enabled: true, key: pems.private, cert: pems.cert, phones: [] });
          }
          await open();
        }
        return state();
      }),

    /** A new code; the one before stops working. */
    async newCode(): Promise<string | null> {
      await switching;
      if (!server || !stored) return null;
      const secret = randomBytes(16).toString('hex');
      code = { hash: sha256(secret), expires: Date.now() + CODE_LIFETIME_MS };
      return JSON.stringify({ v: 1, h: addresses(), p: boundPort(), f: fingerprintOf(stored.cert), c: secret });
    },

    unpair(id: string): PhoneAccessState {
      if (stored) save({ ...stored, phones: stored.phones.filter((p) => p.id !== id) });
      endStreams(id);
      return state();
    },

    /** The engine stopped: no more events will come, so tell the phones by hanging up. */
    engineDown: () => endStreams(),

    close: () => queued(close),
  };
}

export type PhoneAccess = ReturnType<typeof createPhoneAccess>;

/** The code as a picture for Settings. */
export const qrImage = (text: string): Promise<string> => toDataURL(text, { margin: 2, scale: 8, errorCorrectionLevel: 'L' });
