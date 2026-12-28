/** The choices made so far on the guided path, and which steps they open. */

export type StepKey = 'data' | 'tokenizer' | 'model' | 'training' | 'generate' | 'finetune' | 'chat' | 'practice' | 'runs';

export interface CleanChoice {
  lowercase: boolean;
  collapse_whitespace: boolean;
  ascii_only: boolean;
}

export type ModelChoice =
  | { kind: 'preset'; key: string; name: string; params: number; batchSize: number; blockSize: number; suggestedSteps: number }
  | {
      kind: 'custom';
      spec: { n_layer: number; n_head: number; n_embd: number; block_size: number };
      batchSize: number;
      params: number;
      suggestedSteps: number;
    };

/** A text to learn from: a built-in or downloaded one, or the user's own file or folder. */
export interface TextChoice {
  name: string;
  source: string;
}

/** What the engine calls the chosen texts: one text by itself, several as a list. */
export type TextSource = string | string[];
export const sourceOf = (texts: TextChoice[]): TextSource => (texts.length === 1 ? texts[0].source : texts.map((t) => t.source));

/** The names of several texts in a few words: "A", "A and B", "A and 2 more". */
export function textNames(names: string[]): string {
  if (names.length <= 2) return names.join(' and ');
  return `${names[0]} and ${names.length - 1} more`;
}

export interface Draft {
  /** One or more texts; null until they are chosen. */
  data: TextChoice[] | null;
  clean: CleanChoice;
  tokenizer: { kind: 'char' | 'bpe'; vocabSize: number | null; actualVocab: number } | null;
  model: ModelChoice | null;
  activeRunId: string | null;
  /** The fine-tuning run shown in step 6 (own or open model). */
  finetuneRunId: string | null;
  /** The reward learning run shown in step 8. */
  practiceRunId: string | null;
}

export const initialDraft: Draft = {
  data: null,
  clean: { lowercase: false, collapse_whitespace: false, ascii_only: false },
  tokenizer: null,
  model: null,
  activeRunId: null,
  finetuneRunId: null,
  practiceRunId: null,
};

type Status = { enabled: boolean; reason: string | null };
const open: Status = { enabled: true, reason: null };
const closed = (reason: string): Status => ({ enabled: false, reason });

export function stepStatus(d: Draft, hasTrainedRun: boolean): Record<StepKey, Status> {
  return {
    data: open,
    tokenizer: d.data ? open : closed('Choose your data first.'),
    model: d.tokenizer ? open : closed('Choose a tokenizer first.'),
    training: d.model || d.activeRunId ? open : closed('Choose a model size first.'),
    generate: hasTrainedRun ? open : closed('Train a model first.'),
    // Open to everyone: the open-model track needs no trained run.
    finetune: open,
    chat: hasTrainedRun ? open : closed('Train or fine-tune a model first.'),
    practice: hasTrainedRun ? open : closed('Train a model first.'),
    runs: open,
  };
}

const sameClean = (a: CleanChoice, b: CleanChoice) =>
  a.lowercase === b.lowercase && a.collapse_whitespace === b.collapse_whitespace && a.ascii_only === b.ascii_only;

/** New data (or other cleaning) makes the tokenizer and model choices stale. */
export function withData(d: Draft, data: Draft['data'], clean: CleanChoice): Draft {
  const sources = (texts: Draft['data']) => JSON.stringify(texts?.map((t) => t.source));
  const same = sources(d.data) === sources(data) && sameClean(d.clean, clean);
  return same ? { ...d, data, clean } : { ...d, data, clean, tokenizer: null, model: null };
}

/** Another vocabulary changes every model's parameter count, so the model choice is cleared. */
export function withTokenizer(d: Draft, t: NonNullable<Draft['tokenizer']>): Draft {
  const same = d.tokenizer?.kind === t.kind && d.tokenizer.actualVocab === t.actualVocab;
  return same ? { ...d, tokenizer: t } : { ...d, tokenizer: t, model: null };
}

/** A model size chosen on the Model step means a new run: Training shows its start form. */
export function withModel(d: Draft, model: ModelChoice): Draft {
  return { ...d, model, activeRunId: null };
}
