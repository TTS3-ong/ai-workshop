import { useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from 'react';
import type { EngineResponse } from '../shared/types';

/**
 * Answers of the engine, kept while the app is open: a step that was open before shows its content
 * at once, and the newest answer replaces it a moment later.
 */

interface Entry {
  answer: EngineResponse<unknown> | null;
  /** The answer as text: an unchanged answer must not redraw anything. */
  text: string;
  asking: Promise<EngineResponse<unknown>> | null;
  listeners: Set<() => void>;
  ask: () => Promise<EngineResponse<unknown>>;
}

/** Answers nobody shows are dropped beyond this many, oldest first. */
const MAX_UNUSED = 40;
const entries = new Map<string, Entry>();

const keyOf = (path: string, body?: unknown) => (body === undefined ? path : `${path} ${JSON.stringify(body)}`);

function entryOf(path: string, body?: unknown): Entry {
  const key = keyOf(path, body);
  let entry = entries.get(key);
  if (!entry) {
    entry = {
      answer: null,
      text: '',
      asking: null,
      listeners: new Set(),
      ask: () => window.aiw.engineRequest(body === undefined ? 'GET' : 'POST', path, body),
    };
    entries.set(key, entry);
    const unused = [...entries].filter(([k, e]) => k !== key && !e.asking && e.listeners.size === 0);
    for (const [k] of unused.slice(0, Math.max(0, unused.length - MAX_UNUSED))) entries.delete(k);
  }
  return entry;
}

/** Ask the engine again. Questions already on their way are shared, not repeated. */
function refresh(entry: Entry): Promise<EngineResponse<unknown>> {
  entry.asking ??= entry.ask().then((answer) => {
    entry.asking = null;
    // While the engine is down, what it said before is still the best answer.
    if (answer.status === 503 && entry.answer?.status === 200) return answer;
    const text = JSON.stringify(answer);
    if (text !== entry.text) {
      entry.answer = answer;
      entry.text = text;
      for (const tell of [...entry.listeners]) tell();
    }
    return answer;
  });
  return entry.asking;
}

/** Look at a GET path again, in case something changed. */
export function look(path: string): void {
  void refresh(entryOf(path));
}

/** The newest answer for a GET path, after something changed. Everything that shows it is updated. */
export async function reload(path: string): Promise<void> {
  const entry = entryOf(path);
  // An answer already on its way may be from before the change: wait for it, then ask again.
  if (entry.asking) await entry.asking;
  await refresh(entry);
}

/** Ask again for everything on screen, once the engine is back. */
export function reloadShown(): void {
  for (const entry of entries.values()) if (entry.listeners.size > 0) void refresh(entry);
}

export interface Answer<T> {
  /** The answer, or null while it is unknown or when the engine refused. */
  data: T | null;
  /** Why the engine refused, or null. */
  error: string | null;
}

const none = () => () => {};

/**
 * What the engine answers to GET `path`, or to POST `path` with `body` (for questions that change nothing).
 * A null path asks nothing. `fallback` is the error shown when the engine gives no reason.
 */
export function useEngine<T>(path: string | null, fallback: string, body?: unknown): Answer<T> {
  const key = path === null ? null : keyOf(path, body);
  // eslint-disable-next-line react-hooks/exhaustive-deps -- the key holds the path and the body
  const entry = useMemo(() => (path === null ? null : entryOf(path, body)), [key]);
  const subscribe = useCallback(
    (tell: () => void) => {
      if (!entry) return none();
      entry.listeners.add(tell);
      return () => void entry.listeners.delete(tell);
    },
    [entry],
  );
  const now = () => entry?.answer ?? null;
  const answer = useSyncExternalStore(subscribe, now, now);
  useEffect(() => {
    if (entry) void refresh(entry);
  }, [entry]);
  return useMemo(() => {
    if (!answer) return { data: null, error: null };
    if (answer.status === 200) return { data: answer.data as T, error: null };
    return { data: null, error: (answer.data as { error?: string } | null)?.error ?? fallback };
  }, [answer, fallback]);
}

/** `value`, or the last one that was not null: keeps the old content on screen while the next loads. */
export function useLast<T>(value: T | null): T | null {
  const last = useRef(value);
  if (value !== null) last.current = value;
  return last.current;
}
