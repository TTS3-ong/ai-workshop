import { useState } from 'react';
import { reload, useEngine } from '../engine-cache';
import { errorOf } from './LiveRun';

type Remembered = { available: boolean; notes: string[] };
export const memoryPath = (runId: string) => `/runs/${runId}/memory`;

/** What a bot remembers about the user, with a button to make it forget each note. */
export function Memory({ runId, title }: { runId: string; title: string }) {
  const { data, error } = useEngine<Remembered>(memoryPath(runId), 'The memory could not be loaded.');
  const [problem, setProblem] = useState<string | null>(null);

  async function forget(text: string) {
    const r = await window.aiw.engineRequest('POST', `${memoryPath(runId)}/forget`, { text });
    setProblem(r.status === 200 ? null : errorOf(r, 'The note could not be deleted.'));
    void reload(memoryPath(runId));
  }

  return (
    <section className="group memory" aria-label={title}>
      <h3>{title}</h3>
      {data && !data.available && (
        <p className="muted small">
          This bot has no memory. Bots that you fine-tune on <strong>Everyday chat and instructions</strong> have one, since version 0.5.3.
        </p>
      )}
      {data?.available && data.notes.length === 0 && (
        <p className="muted small">Nothing yet. Tell it something about you, like "My name is Tom" or "I like pizza".</p>
      )}
      {data?.available && data.notes.length > 0 && (
        <ul>
          {data.notes.map((text) => (
            <li key={text}>
              <span>{text}</span>
              <button className="link" aria-label={`Forget: ${text}`} onClick={() => void forget(text)}>
                Forget
              </button>
            </li>
          ))}
        </ul>
      )}
      {(problem ?? error) && (
        <p className="error-text small" role="alert">
          {problem ?? error}
        </p>
      )}
    </section>
  );
}
