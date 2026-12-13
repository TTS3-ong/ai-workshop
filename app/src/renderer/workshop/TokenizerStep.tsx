import { useEffect, useState } from 'react';
import { useDraft, useGoTo } from './context';
import { withTokenizer } from './draft';
import { StepFrame } from './StepFrame';

interface PreviewResult { tokens: string[]; ids: number[]; vocab_size: number }
const VOCAB_SIZES = [512, 1024, 2048, 4096, 8192];
const SAMPLE = 'To be, or not to be, that is the question.';

/** Spaces and line breaks are invisible; show them as symbols inside a token. */
const visible = (t: string) => t.replace(/ /g, '␣').replace(/\n/g, '↵');

function TokenDiagram() {
  const parts = [['The', '464'], ['␣cat', '3797'], ['␣sat', '3332']];
  return (
    <svg viewBox="0 0 300 108" role="img" aria-label="Text is cut into tokens, and each token becomes a number">
      <text x="0" y="16" fill="#8f8f8f" fontSize="11">text</text>
      <text x="60" y="16" fill="#f2f2f2" fontSize="13">The cat sat</text>
      <text x="0" y="56" fill="#8f8f8f" fontSize="11">tokens</text>
      <text x="0" y="96" fill="#8f8f8f" fontSize="11">numbers</text>
      {parts.map(([tok, id], i) => (
        <g key={tok} transform={`translate(${60 + i * 78} 0)`}>
          <rect y="38" width="70" height="26" rx="0" fill={i % 2 ? '#222222' : '#2e2e2e'} />
          <text x="35" y="56" textAnchor="middle" fill="#f2f2f2" fontSize="12">{tok}</text>
          <text x="35" y="96" textAnchor="middle" fill="#f2f2f2" fontSize="12">{id}</text>
        </g>
      ))}
    </svg>
  );
}

const learn = (
  <>
    <p>A model can't read letters. It works with numbers. A tokenizer cuts the text into pieces, called tokens, and gives each different piece a number.</p>
    <TokenDiagram />
    <p>
      <strong>Characters</strong> make every letter a token. The list of different tokens (the vocabulary) is tiny, but sentences become long,
      and the model must learn to spell every word.
    </p>
    <p>
      <strong>Word pieces (BPE)</strong> learn frequent pieces of words from your data, such as "the" or "ing". Sentences become shorter, so the
      model sees more text at once, but the vocabulary is larger, which makes the model bigger.
    </p>
  </>
);

export function TokenizerStep() {
  const [draft, setDraft] = useDraft();
  const goTo = useGoTo();
  const [kind, setKind] = useState<'char' | 'bpe'>(draft.tokenizer?.kind ?? 'char');
  const [vocab, setVocab] = useState<number>(draft.tokenizer?.vocabSize ?? 4096);
  const [text, setText] = useState(SAMPLE);
  const [result, setResult] = useState<PreviewResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!draft.data) return;
    let current = true;
    setBusy(true);
    const timer = setTimeout(() => {
      const body = { source: draft.data!.source, kind, vocab_size: kind === 'bpe' ? vocab : null, text, clean: draft.clean };
      void window.aiw.engineRequest<PreviewResult & { error?: string }>('POST', '/tokenizer/preview', body).then((r) => {
        if (!current) return;
        setBusy(false);
        if (r.status === 200) {
          setResult(r.data);
          setError(null);
        } else {
          setError(r.data?.error ?? 'The tokenizer could not be made.');
        }
      });
    }, 300);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [draft.data, draft.clean, kind, vocab, text]);

  return (
    <StepFrame title="Tokenizer" learn={learn}>
      <div className="card">
        <h3>How should the text be cut into tokens?</h3>
        <div className="checks" role="radiogroup" aria-label="Tokenizer">
          <label className="check">
            <input type="radio" name="kind" checked={kind === 'char'} onChange={() => setKind('char')} aria-label="Characters" />
            <span>
              Characters<span className="muted small">Every letter, digit and sign is one token.</span>
            </span>
          </label>
          <label className="check">
            <input type="radio" name="kind" checked={kind === 'bpe'} onChange={() => setKind('bpe')} aria-label="Word pieces (BPE)" />
            <span>
              Word pieces (BPE)<span className="muted small">Frequent pieces of words, learned from your data.</span>
            </span>
          </label>
        </div>
        {kind === 'bpe' && (
          <label className="field">
            <span>Vocabulary size</span>
            <select value={vocab} onChange={(e) => setVocab(Number(e.target.value))}>
              {VOCAB_SIZES.map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      <div className="card">
        <label className="field stacked">
          <span>Try it</span>
          <textarea rows={2} value={text} maxLength={2000} onChange={(e) => setText(e.target.value)} />
        </label>
        {error ? (
          <p className="error-text">{error}</p>
        ) : result ? (
          <>
            <p className="muted small" aria-live="polite">
              {busy && kind === 'bpe' ? 'Learning word pieces from your data…' : null}
            </p>
            <ol className="tokens" aria-label="Tokens">
              {result.tokens.map((t, i) => (
                <li key={i} className={i % 2 ? 'odd' : 'even'}>
                  <span className="tok">{visible(t)}</span>
                  <span className="id">{result.ids[i]}</span>
                </li>
              ))}
            </ol>
            <p>{`${[...text].length} characters → ${result.tokens.length} tokens`}</p>
            <p className="muted small">{`Vocabulary: ${result.vocab_size} tokens`}</p>
          </>
        ) : (
          <p className="muted small">{kind === 'bpe' ? 'Learning word pieces from your data…' : 'Cutting the text into tokens…'}</p>
        )}
      </div>

      <div className="row-actions">
        <button
          className="primary"
          disabled={!result || !!error || busy}
          onClick={() => {
            setDraft(withTokenizer(draft, { kind, vocabSize: kind === 'bpe' ? vocab : null, actualVocab: result!.vocab_size }));
            goTo('model');
          }}
        >
          Next: Model
        </button>
      </div>
    </StepFrame>
  );
}
