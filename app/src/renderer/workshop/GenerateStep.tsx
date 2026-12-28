import { useState } from 'react';
import { useEngine } from '../engine-cache';
import { useDraft } from './context';
import { StepFrame } from './StepFrame';

interface RunSummary {
  id: string;
  name: string;
  has_checkpoint: boolean;
}

/** A fixed example: what a model might give as the next token after "The cat sat on the". */
const EXAMPLE: { token: string; logit: number }[] = [
  { token: 'mat', logit: 3.0 },
  { token: 'floor', logit: 2.2 },
  { token: 'roof', logit: 1.4 },
  { token: 'moon', logit: 0.4 },
  { token: 'and', logit: -0.4 },
];

function softmax(logits: number[], temperature: number): number[] {
  const scaled = logits.map((l) => l / temperature);
  const max = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function TemperatureDiagram() {
  const temps = [0.5, 1, 1.5];
  const colW = 108;
  const barH = 13;
  const labelW = 40;
  const barMax = colW - labelW - 26;
  const height = 24 + EXAMPLE.length * (barH + 6);
  return (
    <svg viewBox={`0 0 ${colW * temps.length} ${height}`} role="img" aria-label="Next-token chances at temperature 0.5, 1 and 1.5">
      {temps.map((t, c) => {
        const probs = softmax(
          EXAMPLE.map((e) => e.logit),
          t,
        );
        const x0 = c * colW;
        return (
          <g key={t}>
            <text x={x0 + 4} y={12} fill="var(--text)" fontSize={11} fontWeight={600}>
              Temperature {t}
            </text>
            {EXAMPLE.map((e, i) => {
              const y = 22 + i * (barH + 6);
              const w = Math.max(2, probs[i] * barMax);
              return (
                <g key={e.token}>
                  <text x={x0 + 4} y={y + barH - 3} fill="var(--muted)" fontSize={10}>
                    {e.token}
                  </text>
                  <rect x={x0 + labelW} y={y} width={w} height={barH} rx={2} fill="var(--paper)" />
                  <text x={x0 + labelW + w + 3} y={y + barH - 3} fill="var(--muted)" fontSize={9}>
                    {Math.round(probs[i] * 100)}%
                  </text>
                </g>
              );
            })}
          </g>
        );
      })}
    </svg>
  );
}

const learn = (
  <>
    <p>
      The model writes one token at a time. For every possible next token it gives a chance, then one token is drawn at random by those chances,
      added to the text, and the model looks again.
    </p>
    <p>
      <strong>Temperature</strong> changes how even those chances are. The same example at three temperatures, after "The cat sat on the":
    </p>
    <TemperatureDiagram />
    <p>
      Low temperature almost always picks the likeliest token: safer, but repetitive. High temperature gives unlikely tokens more room: more
      surprising, and more often wrong.
    </p>
    <p>
      <strong>Top-k</strong> cuts off the unlikely tokens: only the k likeliest can be picked at all.
    </p>
    <p>A small model's text is often nonsense, especially after a short training. Look for what it did learn: spelling, names, line breaks.</p>
  </>
);

export function GenerateStep() {
  const [draft, setDraft] = useDraft();
  const { data, error: loadError } = useEngine<RunSummary[]>('/runs', 'The trained models could not be loaded.');
  const runs = loadError ? [] : (data?.filter((x) => x.has_checkpoint) ?? null);
  /** The model picked here; until then the one shown in Training, or the newest. */
  const [picked, setPicked] = useState<string | null>(null);
  const runId = [picked, draft.activeRunId].find((id) => runs?.some((x) => x.id === id)) ?? runs?.[0]?.id ?? '';
  const [prompt, setPrompt] = useState('');
  const [length, setLength] = useState('200');
  const [temperature, setTemperature] = useState('1.0');
  const [useTopK, setUseTopK] = useState(true);
  const [topK, setTopK] = useState('40');
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ prompt: string; text: string } | null>(null);
  const [writeError, setWriteError] = useState<string | null>(null);
  const error = writeError ?? loadError;

  const n = Number(length);
  const lengthOk = Number.isInteger(n) && n >= 1 && n <= 2000;
  const k = Number(topK);
  const topKOk = !useTopK || (Number.isInteger(k) && k >= 1 && k <= 200);
  const ok = runId !== '' && lengthOk && topKOk && !busy;

  async function write() {
    setBusy(true);
    setWriteError(null);
    const r = await window.aiw.engineRequest<{ text: string; error?: string }>('POST', `/runs/${runId}/generate`, {
      prompt,
      max_new_tokens: n,
      temperature: Number(temperature),
      top_k: useTopK ? k : null,
    });
    setBusy(false);
    if (r.status === 200) {
      setResult({ prompt, text: r.data.text });
      setDraft((d) => ({ ...d, generated: true }));
    } else setWriteError(r.data?.error ?? 'The model could not write text.');
  }

  return (
    <StepFrame title="Generate" learn={learn}>
      <div className="split">
        <section className="group tools">
          <h3>Let a trained model write</h3>
          {runs === null ? (
            <p className="muted">Loading the trained models…</p>
          ) : runs.length === 0 ? (
            <p className="muted">No model has been trained yet. Train one in step 4 first.</p>
          ) : (
            <>
              <label className="field">
                <span>Model</span>
                <select className="wide" value={runId} onChange={(e) => setPicked(e.target.value)}>
                  {runs.map((x) => (
                    <option key={x.id} value={x.id}>
                      {x.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field stacked">
                <span>Prompt</span>
                <textarea className="on-paper" rows={3} value={prompt} maxLength={10_000} onChange={(e) => setPrompt(e.target.value)} placeholder="The start of the text, e.g. ROMEO:" />
              </label>
              <label className="field">
                <span>Length</span>
                <input type="number" min={1} max={2000} value={length} onChange={(e) => setLength(e.target.value)} />
                <span className="muted small">tokens</span>
              </label>
              {!lengthOk && <p className="error-text small">The length must be a whole number from 1 to 2000.</p>}
              <label className="field">
                <span>Temperature</span>
                <input type="range" aria-label="Temperature" min={0.1} max={2} step={0.1} value={temperature} onChange={(e) => setTemperature(e.target.value)} />
                <span className="tabular">{Number(temperature).toFixed(1)}</span>
              </label>
              <div className="field">
                <label className="check">
                  <input type="checkbox" checked={useTopK} onChange={(e) => setUseTopK(e.target.checked)} />
                  <span>Only pick from the top k tokens</span>
                </label>
                <input
                  type="number"
                  min={1}
                  max={200}
                  value={topK}
                  disabled={!useTopK}
                  aria-label="k"
                  onChange={(e) => setTopK(e.target.value)}
                />
              </div>
              {!topKOk && <p className="error-text small">k must be a whole number from 1 to 200.</p>}
              <div className="actions">
                <button className="primary" data-tour="write" disabled={!ok} onClick={() => void write()}>
                  {busy ? 'Writing…' : 'Write'}
                </button>
              </div>
            </>
          )}
          {error && (
            <p className="error-text" role="alert">
              {error}
            </p>
          )}
        </section>
        <div className="paper sheet-of-text" aria-busy={busy}>
          {result && (
            <pre className="written" aria-label="Written text">
              <span className="prompt-part">{result.text.slice(0, result.prompt.length)}</span>
              {result.text.slice(result.prompt.length)}
            </pre>
          )}
        </div>
      </div>
    </StepFrame>
  );
}
