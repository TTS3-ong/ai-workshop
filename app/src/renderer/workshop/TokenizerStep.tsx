import { useEffect, useState } from 'react';
import { useEngine, useLast } from '../engine-cache';
import { useDraft, useGoTo } from './context';
import { sourceOf, withTokenizer } from './draft';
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
      <text x="0" y="18" fill="var(--muted)" fontSize="11">text</text>
      <text x="60" y="18" fill="var(--text)" fontSize="13">The cat sat</text>
      <text x="0" y="56" fill="var(--muted)" fontSize="11">tokens</text>
      <text x="0" y="96" fill="var(--muted)" fontSize="11">numbers</text>
      {parts.map(([tok, id], i) => (
        <g key={tok} transform={`translate(${60 + i * 78} 0)`}>
          <rect y="38" width="72" height="26" rx="2" fill={`var(--scrap-${i + 1})`} />
          <text x="36" y="56" textAnchor="middle" fill="var(--ink)" fontSize="12">{tok}</text>
          <text x="36" y="96" textAnchor="middle" fill="var(--text)" fontSize="12">{id}</text>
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

/** Waits this long after a key press, so a fast typist doesn't start one question per letter. */
const TYPING_PAUSE_MS = 150;

/** `text`, once the typing has paused. */
function useTyped(text: string): string {
  const [settled, setSettled] = useState(text);
  useEffect(() => {
    if (text === settled) return;
    const timer = setTimeout(() => setSettled(text), TYPING_PAUSE_MS);
    return () => clearTimeout(timer);
  }, [text, settled]);
  return settled;
}

export function TokenizerStep() {
  const [draft, setDraft] = useDraft();
  const goTo = useGoTo();
  const [kind, setKind] = useState<'char' | 'bpe'>(draft.tokenizer?.kind ?? 'char');
  const [vocab, setVocab] = useState<number>(draft.tokenizer?.vocabSize ?? 4096);
  const [text, setText] = useState(SAMPLE);
  const settled = useTyped(text);
  const { data: result, error } = useEngine<PreviewResult>(
    draft.data ? '/tokenizer/preview' : null,
    'The tokenizer could not be made.',
    draft.data ? { source: sourceOf(draft.data), kind, vocab_size: kind === 'bpe' ? vocab : null, text: settled, clean: draft.clean } : undefined,
  );
  const busy = settled !== text || (!result && !error);
  // The tokens cut before stay until the new ones are there.
  const shown = useLast(result ? { ...result, chars: [...settled].length } : null);

  const next = (
    <button
      className="primary"
      data-tour="next"
      disabled={!result || busy}
      onClick={() => {
        setDraft(withTokenizer(draft, { kind, vocabSize: kind === 'bpe' ? vocab : null, actualVocab: result!.vocab_size }));
        goTo('model');
      }}
    >
      Next: Model
    </button>
  );

  return (
    <StepFrame title="Tokenizer" learn={learn} next={next}>
      <section className="group">
        <h3>How should the text be cut into tokens?</h3>
        <div className="tiles" role="radiogroup" aria-label="Tokenizer">
          <label className="check tile">
            <input type="radio" name="kind" checked={kind === 'char'} onChange={() => setKind('char')} aria-label="Characters" />
            <span>
              Characters<span className="muted small">Every letter, digit and sign is one token.</span>
            </span>
          </label>
          <label className="check tile">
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
      </section>

      <section className="group">
        <label className="field stacked">
          <span>Try it</span>
          <textarea className="on-paper" rows={2} value={text} maxLength={2000} onChange={(e) => setText(e.target.value)} />
        </label>
        {error ? (
          <p className="error-text">{error}</p>
        ) : shown ? (
          <div className="cutting" aria-busy={busy}>
            <p className="muted small cutting-note" aria-live="polite">
              {busy && kind === 'bpe' ? 'Learning word pieces from your data…' : null}
            </p>
            <ol className="tokens" aria-label="Tokens">
              {shown.tokens.map((t, i) => (
                <li key={i}>
                  <span className="tok">{visible(t)}</span>
                  <span className="id">{shown.ids[i]}</span>
                </li>
              ))}
            </ol>
            <p className="tabular">{`${shown.chars} characters → ${shown.tokens.length} tokens`}</p>
            <p className="muted small tabular">{`Vocabulary: ${shown.vocab_size} tokens`}</p>
          </div>
        ) : (
          <p className="muted small">{kind === 'bpe' ? 'Learning word pieces from your data…' : 'Cutting the text into tokens…'}</p>
        )}
      </section>
    </StepFrame>
  );
}
