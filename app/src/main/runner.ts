import { spawn } from 'node:child_process';

export interface RunOptions {
  env?: Record<string, string>;
  cwd?: string;
  /** Called for every output line (stdout and stderr together). */
  onLine?: (line: string) => void;
  timeoutMs?: number;
}

export interface RunResult {
  /** Exit code; -1 when the program could not be started or was killed. */
  code: number;
  output: string;
}

/** Runs a program. Never rejects: problems show up as a non-zero code. */
export type CommandRunner = (cmd: string, args: string[], opts: RunOptions) => Promise<RunResult>;

export const realRunner: CommandRunner = (cmd, args, opts) =>
  new Promise((resolve) => {
    const lines: string[] = [];
    const push = (line: string) => {
      lines.push(line);
      opts.onLine?.(line);
    };
    let child: ReturnType<typeof spawn>;
    try {
      child = spawn(cmd, args, {
        cwd: opts.cwd,
        env: opts.env ? { ...process.env, ...opts.env } : process.env,
        shell: false,
        windowsHide: true,
      });
    } catch (err) {
      resolve({ code: -1, output: String(err) });
      return;
    }

    const attach = (stream: NodeJS.ReadableStream | null) => {
      if (!stream) return;
      let buf = '';
      stream.setEncoding('utf8');
      stream.on('data', (chunk: string) => {
        buf += chunk;
        const parts = buf.split(/\r?\n|\r/);
        buf = parts.pop() ?? '';
        for (const p of parts) if (p.length) push(p);
      });
      stream.on('end', () => {
        if (buf.length) push(buf);
        buf = '';
      });
    };
    attach(child.stdout);
    attach(child.stderr);

    let settled = false;
    const finish = (code: number, extra?: string) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (extra) push(extra);
      resolve({ code, output: lines.join('\n') });
    };
    const timer = opts.timeoutMs
      ? setTimeout(() => {
          child.kill();
          finish(-1, `Stopped after ${Math.round(opts.timeoutMs! / 1000)} s without finishing.`);
        }, opts.timeoutMs)
      : undefined;
    child.on('error', (err) => finish(-1, `Could not start ${cmd}: ${err.message}`));
    child.on('close', (code) => finish(code ?? -1));
  });
