import { spawn, type ChildProcess } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { createServer } from 'node:net';
import type { EngineResponse, EngineState } from '../shared/types';

export type { EngineState };

export interface EngineOptions {
  python: string;
  dataDir: string;
  gpuMemoryPercent: number;
  cpuThreads: number | null;
  startTimeoutMs?: number;
  stopTimeoutMs?: number;
}

const LOG_LINES = 200;

function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Starts, watches and stops the Python engine. Only this object knows the engine's token. */
export class EngineProcess {
  state: EngineState = { status: 'stopped' };
  private child: ChildProcess | null = null;
  private port = 0;
  private token = '';
  private log: string[] = [];
  private stopping = false;
  private listeners = new Set<(s: EngineState) => void>();
  private sockets = new Set<WebSocket>();
  private exited: Promise<void> = Promise.resolve();

  constructor(private opts: EngineOptions) {}

  get pid(): number | undefined {
    return this.child?.pid;
  }

  onStateChange(cb: (s: EngineState) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  private setState(s: EngineState) {
    this.state = s;
    for (const cb of this.listeners) cb(s);
  }

  private crashed(message: string) {
    this.setState({ status: 'crashed', message, logTail: this.log.slice(-40) });
  }

  async start(): Promise<EngineState> {
    if (this.state.status === 'ready' || this.state.status === 'starting') return this.state;
    this.setState({ status: 'starting' });
    this.stopping = false;
    this.log = [];
    this.port = await freePort();
    if ((this.state as EngineState).status !== 'starting') return this.state; // stopped meanwhile
    this.token = randomBytes(32).toString('hex');

    const args = ['-m', 'aiw_engine', '--port', String(this.port), '--data-dir', this.opts.dataDir,
      '--gpu-memory-percent', String(this.opts.gpuMemoryPercent)];
    if (this.opts.cpuThreads !== null) args.push('--cpu-threads', String(this.opts.cpuThreads));

    let child: ChildProcess;
    try {
      child = spawn(this.opts.python, args, {
        env: { ...process.env, AIW_ENGINE_TOKEN: this.token, PYTHONUNBUFFERED: '1' },
        windowsHide: true,
      });
    } catch (err) {
      // Windows refuses a damaged python.exe right here, not with an 'error' event.
      this.crashed(`The engine could not be started: ${(err as Error).message}`);
      return this.state;
    }
    this.child = child;
    const onData = (chunk: Buffer) => {
      for (const line of chunk.toString('utf8').split(/\r?\n/)) if (line) this.log.push(line);
      if (this.log.length > LOG_LINES) this.log.splice(0, this.log.length - LOG_LINES);
    };
    child.stdout?.on('data', onData);
    child.stderr?.on('data', onData);
    const exited = new Promise<void>((resolve) => {
      child.on('error', (err) => {
        this.log.push(`Could not start the engine: ${err.message}`);
      });
      child.on('close', (code) => {
        if (this.child === child) this.child = null;
        this.closeSockets();
        if (this.stopping) this.setState({ status: 'stopped' });
        else this.crashed(`The engine stopped unexpectedly (exit code ${code ?? 'unknown'}).`);
        resolve();
      });
    });
    this.exited = exited;

    const deadline = Date.now() + (this.opts.startTimeoutMs ?? 60_000);
    while (Date.now() < deadline) {
      if (this.child !== child || this.stopping) {
        await exited; // exited or stopped during start; the state is final once the process has ended
        return this.state;
      }
      try {
        const r = await fetch(this.url('/health'), { headers: { 'X-AIW-Token': this.token } });
        if (r.ok && !this.stopping) {
          const body = (await r.json()) as { version?: string };
          this.setState({ status: 'ready', port: this.port, version: String(body.version ?? '') });
          return this.state;
        }
      } catch {
        // not listening yet
      }
      await sleep(40);
    }
    this.stopping = true;
    child.kill('SIGKILL');
    await this.exited;
    this.crashed(`The engine did not start within ${Math.round((this.opts.startTimeoutMs ?? 60_000) / 1000)} s.`);
    return this.state;
  }

  private url(path: string): string {
    return `http://127.0.0.1:${this.port}${path}`;
  }

  async request<T = unknown>(method: 'GET' | 'POST', path: string, body?: unknown): Promise<EngineResponse<T>> {
    if (this.state.status !== 'ready') {
      return { status: 503, data: { error: 'Engine is not running.' } as T };
    }
    try {
      const r = await fetch(this.url(path), {
        method,
        headers: { 'X-AIW-Token': this.token, 'Content-Type': 'application/json' },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
      const text = await r.text();
      let data: unknown = null;
      try {
        data = text ? JSON.parse(text) : null;
      } catch {
        data = { error: text };
      }
      return { status: r.status, data: data as T };
    } catch (err) {
      return { status: 503, data: { error: `Engine unreachable: ${(err as Error).message}` } as T };
    }
  }

  /** Live training events for a run. Returns a function that ends the subscription. */
  subscribe(runId: string, onEvent: (e: unknown) => void): () => void {
    if (this.state.status !== 'ready') return () => {};
    const ws = new WebSocket(`ws://127.0.0.1:${this.port}/runs/${encodeURIComponent(runId)}/events?token=${this.token}`);
    this.sockets.add(ws);
    ws.onmessage = (msg) => {
      try {
        onEvent(JSON.parse(String(msg.data)));
      } catch {
        // ignore malformed messages
      }
    };
    ws.onclose = () => this.sockets.delete(ws);
    return () => {
      this.sockets.delete(ws);
      ws.close();
    };
  }

  private closeSockets() {
    for (const ws of this.sockets) ws.close();
    this.sockets.clear();
  }

  /** Ask the engine to save and exit; force it after stopTimeoutMs. */
  async stop(): Promise<void> {
    const child = this.child;
    if (!child) {
      if (this.state.status !== 'crashed') this.setState({ status: 'stopped' });
      return;
    }
    this.stopping = true;
    if (this.state.status === 'starting') {
      // Nothing to save yet, and it can't hear /shutdown before it listens.
      child.kill();
      await this.exited;
      return;
    }
    this.closeSockets(); // open sockets would delay the engine's shutdown
    try {
      await fetch(this.url('/shutdown'), { method: 'POST', headers: { 'X-AIW-Token': this.token } });
    } catch {
      // already gone or not listening yet
    }
    const timeout = sleep(this.opts.stopTimeoutMs ?? 70_000).then(() => 'timeout' as const);
    if ((await Promise.race([this.exited.then(() => 'exited' as const), timeout])) === 'timeout') {
      child.kill('SIGKILL');
      await this.exited;
    }
  }
}
