import { useEffect, useState } from 'react';
import modelSource from '../../../../engine/src/aiw_engine/model.py?raw';
import type { PresetSummary } from '../../shared/types';
import { useEngine } from '../engine-cache';
import { formatParams } from '../format';
import { extractPythonClass } from './code';
import { useDraft, useGoTo } from './context';
import { withModel, type ModelChoice } from './draft';
import { StepFrame } from './StepFrame';
import { TransformerDiagram } from './TransformerDiagram';
import { formatDuration } from './training';

type Preset = PresetSummary & { suggested_steps: number; n_layer: number; n_head: number; n_embd: number };
type Fit = PresetSummary['fit'];
interface Speed { seconds_per_step: number | null; steps: number; total_seconds: number | null }
interface Spec { n_layer: number; n_head: number; n_embd: number; block_size: number }

const REAL_CODE = ['Block', 'CausalSelfAttention', 'MLP'].map((n) => extractPythonClass(modelSource, n)).filter(Boolean).join('\n\n\n');

export function FitLine({ fit }: { fit: Fit }) {
  if (fit.status === 'fits') return <span className="fit fits">Fits your computer</span>;
  if (fit.status === 'tight') return <span className="fit tight">Tight: may be slow or run out of memory</span>;
  return <span className="fit too-big">Too big: {fit.reason}</span>;
}

function SpeedLine({ preset, vocab }: { preset: Preset; vocab: number }) {
  const [state, setState] = useState<'idle' | 'busy' | Speed | string>('idle');
  const measure = async () => {
    setState('busy');
    const r = await window.aiw.engineRequest<Speed & { error?: string }>('POST', `/presets/${preset.key}/benchmark?vocab_size=${vocab}`);
    setState(r.status === 200 ? r.data : (r.data?.error ?? 'The speed test failed.'));
  };
  if (state === 'busy') return <span className="muted small">Measuring…</span>;
  if (typeof state === 'string' && state !== 'idle') return <span className="error-text small">{state}</span>;
  if (typeof state === 'object' && state.total_seconds !== null) {
    return <span className="small">About {formatDuration(state.total_seconds)} for a decent result ({state.steps.toLocaleString('en')} steps)</span>;
  }
  return (
    <button className="link" onClick={() => void measure()}>
      Measure speed (about 30 s)
    </button>
  );
}

/** The shape of a model, drawn to scale: a strip per layer, as wide as its embedding. */
export function ModelShape({ layers, embd, widest }: { layers: number; embd: number; widest: number }) {
  const W = 72;
  const H = 48;
  const pitch = Math.min(7, H / layers);
  const w = Math.max(6, (W * embd) / widest);
  return (
    <svg className="model-shape" viewBox={`0 0 ${W} ${H}`} width={W} height={H} aria-hidden="true">
      {Array.from({ length: layers }, (_, i) => (
        <rect key={i} x={(W - w) / 2} y={(H - layers * pitch) / 2 + i * pitch} width={w} height={pitch * 0.72} />
      ))}
    </svg>
  );
}

function CustomSize({ vocab, onUse }: { vocab: number; onUse: (c: ModelChoice) => void }) {
  const [spec, setSpec] = useState<Spec>({ n_layer: 4, n_head: 4, n_embd: 128, block_size: 128 });
  const [batch, setBatch] = useState(16);
  const [result, setResult] = useState<{ params: number; fit: Fit; suggested_steps: number } | string | null>(null);

  useEffect(() => {
    let current = true;
    const t = setTimeout(() => {
      void window.aiw
        .engineRequest<{ params: number; fit: Fit; suggested_steps: number; error?: string }>('POST', '/models/assess', {
          model: spec,
          vocab_size: vocab,
          batch_size: batch,
        })
        .then((r) => {
          if (!current) return;
          if (r.status === 200) setResult(r.data);
          else setResult(typeof r.data?.error === 'string' ? r.data.error : 'Check the numbers: each must be a whole number in range.');
        });
    }, 250);
    return () => {
      current = false;
      clearTimeout(t);
    };
  }, [spec, batch, vocab]);

  const num = (label: string, value: number, set: (n: number) => void) => (
    <label className="field">
      <span>{label}</span>
      <input type="number" min={1} value={value} onChange={(e) => set(Number(e.target.value))} aria-label={label} />
    </label>
  );
  const usable = typeof result === 'object' && result !== null && result.fit.status !== 'too_big';
  return (
    <details className="group">
      <summary>Advanced: custom size</summary>
      <div className="custom-grid">
        {num('Layers', spec.n_layer, (n) => setSpec({ ...spec, n_layer: n }))}
        {num('Heads', spec.n_head, (n) => setSpec({ ...spec, n_head: n }))}
        {num('Embedding size', spec.n_embd, (n) => setSpec({ ...spec, n_embd: n }))}
        {num('Context length', spec.block_size, (n) => setSpec({ ...spec, block_size: n }))}
        {num('Batch size', batch, setBatch)}
      </div>
      <div className="row-actions" aria-label="Custom size result" role="group">
        {typeof result === 'string' && <p className="error-text">{result}</p>}
        {typeof result === 'object' && result !== null && (
          <>
            <span>{formatParams(result.params)} parameters</span>
            <FitLine fit={result.fit} />
          </>
        )}
        <button
          disabled={!usable}
          onClick={() =>
            usable &&
            onUse({ kind: 'custom', spec, batchSize: batch, params: result.params, suggestedSteps: result.suggested_steps })
          }
        >
          Use this size
        </button>
      </div>
    </details>
  );
}

export function ModelStep() {
  const [draft, setDraft] = useDraft();
  const goTo = useGoTo();
  const vocab = draft.tokenizer?.actualVocab ?? 2;
  const { data: presets, error } = useEngine<Preset[]>(`/presets?vocab_size=${vocab}`, 'The sizes could not be loaded.');

  const chosen = draft.model;
  const shown: Spec =
    chosen?.kind === 'custom'
      ? chosen.spec
      : (() => {
          const p = presets?.find((x) => x.key === (chosen?.kind === 'preset' ? chosen.key : 'tiny'));
          return p ? { n_layer: p.n_layer, n_head: p.n_head, n_embd: p.n_embd, block_size: p.block_size } : { n_layer: 4, n_head: 4, n_embd: 128, block_size: 128 };
        })();
  const widest = Math.max(1, ...(presets ?? []).map((p) => p.n_embd));
  const use = (m: ModelChoice) => setDraft(withModel(draft, m));

  const learn = (
    <>
      <p>
        Every model here is a <em>Transformer</em>, the same design as the large chatbots, only smaller. Text goes in at the bottom; at the top
        comes a guess for the next token.
      </p>
      <TransformerDiagram layers={shown.n_layer} heads={shown.n_head} embd={shown.n_embd} context={shown.block_size} />
      <p>
        <em>Parameters</em> are the numbers the model adjusts while it learns. More parameters can hold more knowledge, but need more memory
        and more training time.
      </p>
      <details>
        <summary>The real code</summary>
        <pre className="preview code">{REAL_CODE}</pre>
      </details>
    </>
  );

  const next = (
    <>
      {chosen && (
        <span>
          Chosen: {chosen.kind === 'preset' ? chosen.name : 'Custom size'} ({formatParams(chosen.params)} parameters)
        </span>
      )}
      <button className="primary" data-tour="next" disabled={!chosen} onClick={() => goTo('training')}>
        Next: Training
      </button>
    </>
  );

  return (
    <StepFrame title="Model" learn={learn} next={next}>
      {error && <p className="error-text">{error}</p>}
      <div className="sizes">
        {(presets ?? []).map((p) => {
          const picked = chosen?.kind === 'preset' && chosen.key === p.key;
          return (
            <article key={p.key} className={`size ${picked ? 'picked' : ''} ${p.fit.status === 'too_big' ? 'too-big' : ''}`} aria-label={p.name}>
              <ModelShape layers={p.n_layer} embd={p.n_embd} widest={widest} />
              <div className="size-text">
                <div className="size-head">
                  <h3>{p.name}</h3>
                  <span className="params">{formatParams(p.params)} parameters</span>
                </div>
                <p className="muted small">{p.blurb}</p>
                <p className="small shape">
                  {p.n_layer} layers, {p.n_head} heads, embedding size {p.n_embd}, context {p.block_size} tokens
                </p>
              </div>
              <div className="size-side">
                <FitLine fit={p.fit} />
                <div className="row-actions">
                  {p.fit.status !== 'too_big' && <SpeedLine preset={p} vocab={vocab} />}
                  <button
                    className={picked ? 'primary' : ''}
                    data-tour={p.key === 'tiny' ? 'use-tiny' : undefined}
                    disabled={p.fit.status === 'too_big'}
                    onClick={() =>
                      use({ kind: 'preset', key: p.key, name: p.name, params: p.params, batchSize: p.batch_size, blockSize: p.block_size, suggestedSteps: p.suggested_steps })
                    }
                  >
                    Use {p.name}
                  </button>
                </div>
              </div>
            </article>
          );
        })}
      </div>
      <CustomSize vocab={vocab} onUse={use} />
    </StepFrame>
  );
}
