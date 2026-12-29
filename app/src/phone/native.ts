import type { AiwApi, EngineResponse, LauncherState, PhoneChange } from '../shared/types';

/** The Kotlin part of the app (android/, MainActivity.kt): it scans the code and holds the connection to the computer. */
interface AiwNative {
  /** JSON: Paired */
  info(): string;
  /** Scan a code and pair. Ends in a 'paired', 'pair-failed' or 'scan-cancelled' message. */
  scan(): void;
  request(id: number, method: string, path: string): void;
  subscribe(id: number, runId: string): void;
  unsubscribe(id: number): void;
}

type NativeMessage =
  | { type: 'paired'; computer: string }
  | { type: 'pair-failed'; message: string }
  | { type: 'scan-cancelled' }
  /** status 0: the computer could not be reached. */
  | { type: 'answer'; id: number; status: number; body: string }
  | { type: 'events'; id: number; events: unknown[] }
  | { type: 'closed'; id: number };

declare global {
  interface Window {
    AiwNative: AiwNative;
    aiwNative: (message: NativeMessage) => void;
  }
}

export interface Connection {
  /** The paired computer's name, or null before pairing. */
  computer: string | null;
  /** connecting: not known yet. engine-down: the computer answers, but its engine doesn't run. */
  link: 'connecting' | 'ok' | 'engine-down' | 'unreachable';
  pairing: boolean;
  pairError: string | null;
}

const native = window.AiwNative;
let connection: Connection = {
  computer: (JSON.parse(native.info()) as { computer: string | null }).computer,
  link: 'connecting',
  pairing: false,
  pairError: null,
};

const connectionListeners = new Set<() => void>();
const launcherListeners = new Set<(s: LauncherState) => void>();
const changeListeners = new Set<(c: PhoneChange) => void>();
const answers = new Map<number, (r: EngineResponse) => void>();
interface Stream {
  onEvent: (e: unknown) => void;
  opened: Promise<void>;
  open: () => void;
}
const streams = new Map<number, Stream>();
/** The live view that is opening, by run: what is saved is only asked for once no event can be missed. */
const opening = new Map<string, Promise<void>>();
let nextId = 1;

export const getConnection = () => connection;
export function onConnection(cb: () => void): () => void {
  connectionListeners.add(cb);
  return () => connectionListeners.delete(cb);
}

function update(next: Partial<Connection>): void {
  const before = connection.link;
  connection = { ...connection, ...next };
  for (const tell of [...connectionListeners]) tell();
  // LiveRun only looks at whether the engine is there; it loads the run again once it is back.
  if (connection.link !== before) {
    const state = { engine: { status: connection.link === 'ok' ? 'ready' : 'stopped' } } as LauncherState;
    for (const tell of [...launcherListeners]) tell(state);
  }
}

window.aiwNative = (m) => {
  switch (m.type) {
    case 'paired':
      dropStreams();
      update({ computer: m.computer, link: 'connecting', pairing: false, pairError: null });
      break;
    case 'pair-failed':
      update({ pairing: false, pairError: m.message });
      break;
    case 'scan-cancelled':
      update({ pairing: false });
      break;
    case 'answer': {
      const done = answers.get(m.id);
      answers.delete(m.id);
      done?.(understood(m.status, m.body));
      break;
    }
    case 'events': {
      const s = streams.get(m.id);
      s?.open();
      for (const e of m.events) s?.onEvent(e);
      break;
    }
    case 'closed': {
      const s = streams.get(m.id);
      if (!s) break;
      streams.delete(m.id);
      s.open();
      if (connection.link === 'ok') update({ link: 'connecting' });
      break;
    }
  }
};

function understood(status: number, body: string): EngineResponse {
  if (status === 0) {
    update({ link: 'unreachable' });
    return { status: 503, data: { error: `Can't reach ${connection.computer ?? 'your computer'}.` } };
  }
  if (status === 401) {
    dropStreams();
    update({ computer: null, link: 'connecting', pairError: 'This phone was unpaired on the computer. Scan a new code to connect again.' });
  } else {
    update({ link: status === 503 ? 'engine-down' : 'ok' });
  }
  try {
    return { status, data: JSON.parse(body) };
  } catch {
    return { status, data: { error: 'The computer gave an answer this app does not understand.' } };
  }
}

function dropStreams(): void {
  for (const [id, s] of streams) {
    native.unsubscribe(id);
    s.open();
  }
  streams.clear();
}

/** The app left the screen: let go of the live view. Coming back connects and loads again. */
export function sleep(): void {
  dropStreams();
  if (connection.link === 'ok') update({ link: 'connecting' });
}

export function scan(): void {
  update({ pairing: true, pairError: null });
  native.scan();
}

/** Tell an open run that it was ended somewhere else. */
export function runEnded(runId: string): void {
  for (const tell of [...changeListeners]) tell({ runId, action: 'finish' });
}

async function engineRequest<T>(method: 'GET' | 'POST', path: string): Promise<EngineResponse<T>> {
  const run = /^\/runs\/([^/]+)$/.exec(path);
  if (method === 'GET' && run) await opening.get(run[1]);
  return new Promise((resolve) => {
    const id = nextId++;
    answers.set(id, resolve as (r: EngineResponse) => void);
    native.request(id, method, path);
  });
}

function subscribeRun(runId: string, onEvent: (e: unknown) => void): () => void {
  const id = nextId++;
  let open = () => {};
  const opened = new Promise<void>((resolve) => (open = resolve));
  streams.set(id, { onEvent, opened, open });
  opening.set(runId, opened);
  native.subscribe(id, runId);
  return () => {
    if (!streams.delete(id)) return;
    open();
    native.unsubscribe(id);
  };
}

function listen<T>(set: Set<T>) {
  return (cb: T) => {
    set.add(cb);
    return () => void set.delete(cb);
  };
}

/** The part of the desktop app's API that the shared run view uses. */
const api: Pick<AiwApi, 'engineRequest' | 'subscribeRun' | 'onLauncherState' | 'onRunsChanged'> = {
  engineRequest,
  subscribeRun,
  onLauncherState: listen(launcherListeners),
  onRunsChanged: listen(changeListeners),
};
window.aiw = api as AiwApi;
