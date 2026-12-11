# Workshop UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Workshop window's guided path, steps 1–5 (Data, Tokenizer, Model, Training, Generate), each with a Learn and a Do part, plus a Runs view with Compare, all running real training on the user's machine.

**Architecture:** The renderer (React) holds a *draft* (the choices made so far) and talks to the engine only through `window.aiw.engineRequest` and `window.aiw.subscribeRun`. The main process proxies them with the token (plan 2). The engine gains a few endpoints: dataset listing and preview, text cleaning, size check for custom models, and ending a run early. Downloading a larger dataset happens in the main process, which writes into the engine's data folder. Pure logic (draft rules, live-training reducer, chart scaling, time left, code extraction) lives in plain `.ts` modules tested with Vitest. Playwright drives the whole path end to end with the real engine.

**Tech Stack:** Electron 45, React 19, TypeScript, Vitest, Playwright (`_electron`), Python engine (FastAPI, PyTorch) with pytest. Charts are hand-written SVG, with no chart library.

**Spec:** `docs/superpowers/specs/2026-12-11-ai-workshop-design.md` (sections 7.3 and 7.4, steps 1–5 and Runs). Builds on plan 1 (`2026-12-11-engine-core.md`, engine API) and plan 2 (`2026-12-11-desktop-launcher.md`, shell, `window.aiw`, test hooks).

**Deferred to later plans:** steps 6 and 7 (chat fine-tuning, chat) and the open-model track (plan 4; this plan shows them in the sidebar as "Arrives in the next version"); installers and updates (plan 5).

## Global Constraints

- **No black box.** Every step has a **Learn** part (a short explanation with a diagram) and a **Do** part (the action). Learn text is plain English, sentence case, 2–4 short paragraphs, and explains every technical word it uses.
- **Honest results.** Generated samples are shown exactly as the model wrote them. The UI says plainly that a small or young model writes nonsense, and that this is expected.
- **Never freeze the PC.** A model size whose fit is `too_big` cannot be chosen, and the UI shows its reason (for example "needs ~14.0 GB, you have 8.0 GB"). Custom sizes go through the same check.
- The renderer reaches the engine only through `window.aiw`. No network requests from the renderer (CSP stays `'self'`). Downloads run in the main process.
- Data stays on the machine. The only network access in this plan is a dataset download that the user starts.
- One training run at a time (engine rule). The engine's 409 messages are shown as they are.
- Platforms: Windows, macOS (Apple Silicon) and Linux. Paths use `path.join` and dialogs use Electron's native ones. Only Linux runs here.
- The visual system continues the launcher's look: ink-blue `#151b26` / panel `#1d2533` / line `#2b3546`, text `#e7eaf0`, muted `#8d97a8`, amber accent `#f0b54a`, IBM Plex Sans. Load `frontend-design:frontend-design` before Task 3 and `dataviz` before Task 7.
- E2e tests use the real engine at `engine/.venv` (`AIW_ENGINE_PYTHON`) under `xvfb-run -a`. A training run in a test uses the Tiny preset with at most 60 steps.

## Review Focus

1. **The engine crashes or restarts while the Workshop is open.** A banner says the engine is not running and offers to show the launcher. No control spins forever, and requests answering 503 show their message. (Task 3)
2. **The Workshop window is closed and reopened during training.** The Training step reattaches: it shows the run as running, rebuilds the chart from saved evaluation points, and continues live. (Task 8)
3. **A download is cut off** (network drop, Cancel, app closed). No partial file is listed as a dataset, and a new download starts cleanly. (Task 2)
4. **The user's own text is not UTF-8, is empty, or cleaning removes all of it.** A clear message appears in the Data step, and the user can't move on with that source. (Tasks 1 and 4)
5. **The user starts a second run while one is training, or changes the tokenizer after choosing a size.** The engine's "Another run is already training" message is shown. A tokenizer change clears the chosen size, so parameter counts are never stale. (Tasks 3 and 8)

---

## File Structure

```
engine/src/aiw_engine/data.py, runs.py, api.py                      # Task 1
engine/tests/test_data.py, test_api.py                               # Task 1
app/src/shared/catalog.ts            # downloadable datasets (Task 2)
app/src/shared/types.ts              # + DatasetEvent, AiwApi additions (Tasks 2, 3)
app/src/main/download.ts             # downloadFile (Task 2)
app/src/main/ipc.ts, index.ts        # dataset IPC, showLauncher, test hooks (Tasks 2, 3)
app/src/preload/index.ts             # new window.aiw functions (Tasks 2, 3)
app/src/renderer/workshop/
  Workshop.tsx        # layout, sidebar, draft context, routing between steps (Task 3)
  draft.ts            # Draft type and pure rules (Task 3)
  StepFrame.tsx       # Learn / Do layout (Task 3)
  EngineBanner.tsx    # engine-not-running banner (Task 3)
  DataStep.tsx        # Task 4
  TokenizerStep.tsx   # Task 5
  ModelStep.tsx, TransformerDiagram.tsx, code.ts   # Task 6
  LossChart.tsx, chart.ts, training.ts             # Task 7
  TrainingStep.tsx    # Task 8
  GenerateStep.tsx    # Task 9
  RunsView.tsx        # Task 10
app/tests/unit/download.test.ts, draft.test.ts, code.test.ts, chart.test.ts, training.test.ts
app/tests/e2e/workshop-*.spec.ts
```

---

### Task 1: Engine additions for the guided path

**Files:**
- Modify: `engine/src/aiw_engine/data.py`, `engine/src/aiw_engine/runs.py`, `engine/src/aiw_engine/api.py`
- Test: `engine/tests/test_data.py`, `engine/tests/test_api.py`

**Interfaces:**
- Produces (data.py):
  - `DATASET_NAMES = {"shakespeare": "Tiny Shakespeare"}`
  - `@dataclass(frozen=True) class CleanOptions: lowercase: bool = False; collapse_whitespace: bool = False; ascii_only: bool = False`
  - `clean_text(text: str, opts: CleanOptions) -> str`, applied in this order:
    1. `ascii_only`: NFKD-normalize, then drop non-ASCII (`é` → `e`).
    2. `lowercase`.
    3. `collapse_whitespace`: runs of spaces/tabs become one space, trailing spaces on each line are removed, and 3 or more newlines become 2.
    - If the result has no non-whitespace character, raise `DataError("Cleaning left no text. Turn off some cleaning options.")`.
  - `list_datasets(data_dir: Path) -> list[dict]`:
    - Built-in entries first: `{"key", "name", "source": key, "size_bytes", "builtin": True}`.
    - Then each `<data_dir>/datasets/*.txt`, sorted: `{"key": stem, "name": stem, "source": str(path), "size_bytes", "builtin": False}`. `*.part` files never match.
- Produces (runs.py): `Run.summary()` gains `"has_checkpoint": bool`.
- Produces (api.py):
  - **Text cleaning everywhere:**
    - `class CleanSpec(BaseModel)` has the three bools, each defaulting to `False`.
    - `CreateRunBody.clean: CleanSpec = CleanSpec()` is stored as `settings["clean"]`.
    - `start_run` cleans with `settings.get("clean", {})`.
    - `PreviewBody.clean: CleanSpec = CleanSpec()`.
  - **Datasets:**
    - `GET /datasets` → `list_datasets(data_dir)`.
    - `POST /datasets/preview {source: str, clean: CleanSpec}` → `{"chars", "lines", "distinct_chars", "size_bytes", "preview"}`. The counts are for the cleaned text; `size_bytes` is its UTF-8 size and `preview` its first 1000 characters. A `DataError` gives 400 with its message.
  - **Model sizes:**
    - `GET /presets` items gain `"suggested_steps"`, from `suggested_steps(cfg, batch_size)`.
    - `POST /models/assess {model: ModelSpec, vocab_size: int (2..65536), batch_size: int (1..4096)}` → `{"params", "fit", "suggested_steps"}`. It returns 400 `"The embedding size must be divisible by the number of heads."` when not divisible.
  - **Ending a run:** `POST /runs/{run_id}/finish` → the run summary with status `finished`.
    - 409 `"This run is training. Pause it first."` while it trains.
    - 400 `"This run has no trained model yet. Train it first."` without a checkpoint.
  - **Caching:** the last loaded text and the last trained tokenizer are cached (one entry each). The text key is source, clean options and the file's mtime; the tokenizer key is source, clean options, kind and vocab size. This way, live tokenizer previews don't retrain BPE on every keystroke.

- [ ] **Step 1: Write failing tests.**
  - In `test_data.py`:
    - `test_clean_all_options`: `clean_text("Héllo   World\n\n\n\nBye\t\tnow ", CleanOptions(True, True, True)) == "hello world\n\nbye now"`.
    - `test_clean_each_option_alone`: lowercase alone keeps `é`; ascii alone keeps case; collapse alone keeps `é` and case.
    - `test_clean_to_nothing_is_an_error`: `clean_text("ééé", CleanOptions(ascii_only=True))` raises `DataError` matching "Cleaning left no text".
    - `test_list_datasets_includes_downloads_not_parts`: `datasets/a.txt` is listed with `builtin: False` and its path as source; `datasets/b.txt.part` is not.
  - In `test_api.py`:
    - `test_datasets_lists_builtin_with_name`: it contains `{"key": "shakespeare", "name": "Tiny Shakespeare", "builtin": True}`.
    - `test_dataset_preview_cleaned`: shakespeare with lowercase → `preview` starts with `"first citizen"`, and `chars > 1_000_000`.
    - `test_dataset_preview_bad_utf8_is_400`: the message contains "UTF-8".
    - `test_tokenizer_preview_uses_clean`: char tokenizer with lowercase → `vocab_size` is smaller than without it.
    - `test_run_remembers_clean`: a run created with `clean.lowercase` has `settings["clean"]["lowercase"] is True`, and starting it trains (status reaches `running` or `finished`).
    - `test_presets_have_suggested_steps`.
    - `test_assess_custom_model`: `{n_layer: 2, n_head: 2, n_embd: 32, block_size: 32}` gives `params > 0`, and `fit.status` is one of the three statuses.
    - `test_assess_rejects_indivisible_heads`: n_embd 30, n_head 4 → 400.
    - `test_assess_huge_model_is_too_big`: `{96, 64, 8192, 8192}`, batch 64 → `too_big`.
    - `test_finish_without_checkpoint_is_400`.
    - `test_finish_after_training`: create with `max_steps: 100000, checkpoint_every: 5`, start, wait for `checkpoint.pt`, stop, and wait for `paused`. Finish → status `finished`, and `has_checkpoint` is true. Starting again gives 409.
    - `test_finish_while_training_is_409`.
- [ ] **Step 2:** Run `cd engine && uv run pytest -q`. Expected: the new tests fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `cd engine && uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(engine): datasets, cleaning, custom size check, finish runs`.

---

### Task 2: Dataset download and text-source picking (main process)

**Files:**
- Create: `app/src/shared/catalog.ts`, `app/src/main/download.ts`
- Modify: `app/src/shared/types.ts`, `app/src/main/ipc.ts`, `app/src/main/index.ts`, `app/src/preload/index.ts`
- Test: `app/tests/unit/download.test.ts`, `app/tests/unit/ipc.test.ts`

**Interfaces:**
- **The catalog (`catalog.ts`):**
  - `interface DownloadableDataset { key: string; name: string; url: string; approxBytes: number; blurb: string; license: string }`
  - `DOWNLOADABLE` holds one entry:
    - key: `tinystories`
    - name: `TinyStories (sample)`
    - url: `https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt`
    - approxBytes: `22_000_000`
    - blurb: `Short, simple stories written to train small language models.`
    - license: `CDLA-Sharing-1.0`
  - The URL, size and license are unverified from here (huggingface.co is blocked in this container): record a Ruling.
- **The downloader (`download.ts`):** `downloadFile(fetchFn: typeof fetch, url: string, dest: string, onProgress: (received: number, total: number | null) => void, signal: AbortSignal): Promise<void>`.
  - It streams into `dest + '.part'` and renames to `dest` only after the whole body has arrived.
  - On any failure or abort it deletes the `.part` file and rethrows.
  - A non-2xx answer throws `Error("The download failed (the server answered <status>).")`.
- **Events (`types.ts`):** `type DatasetEvent = { key: string; type: 'progress'; receivedBytes: number; totalBytes: number | null } | { key: string; type: 'done' } | { key: string; type: 'error'; message: string } | { key: string; type: 'cancelled' }`
- **The IPC handlers (`ipc.ts`):**
  - New `HandlerDeps`:
    - `fetch: typeof fetch` (index.ts passes `net.fetch`, so system proxies are respected)
    - `catalog: () => DownloadableDataset[]`
    - `chooseTextSource: (kind: 'file' | 'folder') => Promise<string | null>`
  - `downloadDataset(key: string): Promise<boolean>`:
    - It returns `false` for an unknown key or one already downloading.
    - Otherwise it downloads to `join(paths().workshopDataDir, 'datasets', key + '.txt')` and broadcasts `dataset-event`, with progress at most every 250 ms.
    - It resolves `true` on `done` and `false` on `error` or `cancelled`.
  - `cancelDownload(key: string): Promise<void>`.
  - `chooseTextSource(kind)`.
  - `shutdown()` also aborts running downloads.
- **`window.aiw` additions:** `downloadDataset`, `cancelDownload`, `chooseTextSource`, `onDatasetEvent(cb): () => void`.
- **Test hooks (`index.ts`):**
  - `__aiwTest.nextChosenPath: string | null` answers `chooseTextSource` once.
  - `__aiwTest.datasetUrls: Record<string, string>` overrides catalog URLs.
  - For text files the native dialog filters to `.txt`.

- [ ] **Step 1: Write failing tests.**
  - In `download.test.ts`, against a local `node:http` server:
    - `writes the file and reports growing progress up to the total`
    - `a 404 throws the message and leaves neither file nor .part`
    - `aborting mid-way leaves neither file nor .part`. The server sends half the body and then waits.
  - In `ipc.test.ts`:
    - `downloadDataset: unknown key is refused`
    - `downloadDataset: events end with done and the file is in the engine's datasets folder`
    - `cancelDownload ends with a cancelled event`
    - `chooseTextSource passes the kind through`
- [ ] **Step 2:** Run `cd app && npx vitest run tests/unit/download.test.ts tests/unit/ipc.test.ts`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `npm test && npm run typecheck`. Expected: pass.
- [ ] **Step 5:** Commit `feat(app): dataset download and text source picking`.

---

### Task 3: Workshop shell: sidebar, draft, Learn/Do frame, engine banner

**Files:**
- Create: `app/src/renderer/workshop/draft.ts`, `StepFrame.tsx`, `EngineBanner.tsx`
- Modify: `app/src/renderer/workshop/Workshop.tsx`, `app/src/renderer/styles.css`, `app/src/shared/types.ts`, `app/src/main/ipc.ts`, `app/src/main/index.ts`, `app/src/preload/index.ts`
- Test: `app/tests/unit/draft.test.ts`, `app/tests/e2e/workshop-shell.spec.ts`

**Interfaces:**
- **The draft (`draft.ts`):**
  ```ts
  export type StepKey = 'data' | 'tokenizer' | 'model' | 'training' | 'generate' | 'finetune' | 'chat' | 'runs';
  export interface CleanChoice { lowercase: boolean; collapse_whitespace: boolean; ascii_only: boolean }
  export type ModelChoice =
    | { kind: 'preset'; key: string; name: string; params: number; batchSize: number; blockSize: number; suggestedSteps: number }
    | { kind: 'custom'; spec: { n_layer: number; n_head: number; n_embd: number; block_size: number }; batchSize: number; params: number; suggestedSteps: number };
  export interface Draft {
    data: { name: string; source: string } | null;
    clean: CleanChoice;
    tokenizer: { kind: 'char' | 'bpe'; vocabSize: number | null; actualVocab: number } | null;
    model: ModelChoice | null;
    activeRunId: string | null;
  }
  export const initialDraft: Draft;
  export function stepStatus(d: Draft, hasTrainedRun: boolean): Record<StepKey, { enabled: boolean; reason: string | null }>;
  export function withData(d: Draft, data: Draft['data'], clean: CleanChoice): Draft;      // clears tokenizer and model when they change
  export function withTokenizer(d: Draft, t: NonNullable<Draft['tokenizer']>): Draft;     // clears model when kind or actualVocab change
  ```
  - `stepStatus` reasons, exact:
    - tokenizer: "Choose your data first."
    - model: "Choose a tokenizer first."
    - training: "Choose a model size first." (enabled when `model` or `activeRunId` is set)
    - generate: "Train a model first."
    - finetune and chat: always disabled, "Arrives in the next version."
    - data and runs: always enabled.
- **Workshop (`Workshop.tsx`):**
  - A left sidebar lists the steps as a numbered path: 1 Data, 2 Tokenizer, 3 Model, 4 Training, 5 Generate, 6 Chat fine-tuning, 7 Chat. "Runs" sits below them, unnumbered. A disabled item shows its reason as its description.
  - The draft lives in a React context with `useDraft(): [Draft, (d: Draft) => void]`.
  - The header still shows "Workshop" and "Connected to the engine (<device>)". The plan-2 e2e test keeps passing.
  - `hasTrainedRun` comes from `GET /runs` (any `has_checkpoint`). It is refreshed whenever the user switches steps.
- **`StepFrame`:** `StepFrame({ title, learn, children })` shows Learn beside Do, and Learn can be collapsed.
- **Engine banner:**
  - `EngineBanner` listens to `window.aiw.onLauncherState`. When `engine.status !== 'ready'`, it shows "The engine is not running." with the button "Show launcher".
  - The button calls the new `window.aiw.showLauncher(): Promise<void>`, which shows and focuses the launcher window.

- [ ] **Step 1: Write failing tests.**
  - `draft.test.ts`:
    - stepStatus on `initialDraft`: the exact reasons above.
    - Enabling chain: data → tokenizer → model → training, and generate with `hasTrainedRun`.
    - `withData` with a new source clears tokenizer and model.
    - `withTokenizer` with a different `actualVocab` clears model, and the same value keeps it.
  - `workshop-shell.spec.ts`:
    - The Workshop opens on "Data". The sidebar has the 7 numbered steps plus "Runs". "Tokenizer" is disabled with "Choose your data first.", and "Chat" with "Arrives in the next version."
    - Killing the engine (`__aiwTest.enginePid`) shows "The engine is not running." "Show launcher" makes the launcher visible.
- [ ] **Step 2:** Run `npx vitest run tests/unit/draft.test.ts` and `npm run build && xvfb-run -a npx playwright test workshop-shell`. Expected: FAIL.
- [ ] **Step 3:** Implement, using frontend-design for the layout.
- [ ] **Step 4:** Run `npm test && npm run typecheck && npm run build && xvfb-run -a npm run e2e`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(app): workshop shell with guided steps`.

---

### Task 4: Step 1, Data

**Files:**
- Create: `app/src/renderer/workshop/DataStep.tsx`
- Test: `app/tests/e2e/workshop-data.spec.ts`

**Interfaces:**
- Consumes: `GET /datasets`, `POST /datasets/preview` (Task 1); `downloadDataset`, `cancelDownload`, `chooseTextSource`, `onDatasetEvent`, `DOWNLOADABLE` (Task 2); `withData` (Task 3).
- **Do:**
  - **Built-in and downloaded sets:** a list of datasets from `GET /datasets`, each with its name and size. Downloaded files show their catalog name when the key matches.
  - **Downloads:** each catalog entry not yet downloaded has "Download (~22 MB)", then a progress bar with Cancel; errors are shown inline.
  - **Own text:** "Use your own text" has "Choose a text file…" and "Choose a folder…".
  - **Preview:** after a choice, it shows characters, lines, different characters and the first 1000 characters.
  - **Cleaning:** three checkboxes with exact labels:
    - "Lowercase everything"
    - "Collapse extra spaces and blank lines"
    - "Keep only ASCII characters (é becomes e)"
    - Each has a one-line note on what it changes for the model. The preview refreshes when they change.
  - **Errors:** a preview error replaces the preview and disables "Next: Tokenizer".
- **Learn:** what training data is; the model can only learn what is in it; a diagram of the 90 % / 10 % split into training and validation text, and why the validation part is never trained on.

- [ ] **Step 1: Write failing e2e tests** (`workshop-data.spec.ts`):
  - **Built-in set:** choose "Tiny Shakespeare". The preview contains "First Citizen". Tick "Lowercase everything" and the preview contains "first citizen". "Next: Tokenizer" enables the Tokenizer step.
  - **Own text file:**
    - Set `nextChosenPath` to a temp UTF-8 `.txt` file with known text and click "Choose a text file…": the preview shows that text.
    - Do the same with a Latin-1 file containing `é`: "not valid UTF-8" appears and Next is disabled.
    - An empty `.txt` file shows "is empty" and Next is disabled.
  - **Download:**
    - Serve a 2 MB text file from a local HTTP server and point `datasetUrls.tinystories` at it. Click "Download (~22 MB)": the progress bar appears, then "TinyStories (sample)" can be chosen and previewed.
    - A server that stalls mid-body followed by Cancel leaves no entry and no `.part` in the datasets folder.
- [ ] **Step 2:** Run `npm run build && xvfb-run -a npx playwright test workshop-data`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `xvfb-run -a npx playwright test workshop-data && npm run typecheck`. Expected: pass.
- [ ] **Step 5:** Commit `feat(app): data step`.

---

### Task 5: Step 2, Tokenizer

**Files:**
- Create: `app/src/renderer/workshop/TokenizerStep.tsx`
- Test: `app/tests/e2e/workshop-tokenizer.spec.ts`

**Interfaces:**
- Consumes: `POST /tokenizer/preview {source, kind, vocab_size, text, clean}` → `{tokens, ids, vocab_size}`; `withTokenizer` (Task 3).
- **Do:**
  - **Kind:** a choice between "Characters" and "Word pieces (BPE)". BPE offers a "Vocabulary size" select with 512, 1024, 2048, 4096 and 8192 (default 4096).
  - **Try it:** a text box labelled "Try it", prefilled with "To be, or not to be, that is the question." The preview is debounced by 300 ms. Each token shows as a chip with its id below it, and two alternating chip colours show where one token ends and the next starts.
  - **Counts:** "<n> characters → <m> tokens" and "Vocabulary: <vocab_size> tokens".
  - **Waiting:** while BPE learns from the data, it shows "Learning word pieces from your data…".
  - **Next:** "Next: Model" stores the tokenizer in the draft.
- **Learn:** models work with numbers, not letters; what a token is; characters give a small vocabulary but long sequences, word pieces the opposite; a diagram of text → tokens → ids.

- [ ] **Step 1: Write failing e2e tests:**
  - With Tiny Shakespeare and "Characters", the "Try it" text "hello" shows 5 chips and "5 characters → 5 tokens".
  - With "Word pieces (BPE)" at 512, the default sentence gives fewer tokens than characters.
  - "Next: Model" enables the Model step.
- [ ] **Step 2:** Run `npm run build && xvfb-run -a npx playwright test workshop-tokenizer`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `xvfb-run -a npx playwright test workshop-tokenizer && npm run typecheck`. Expected: pass.
- [ ] **Step 5:** Commit `feat(app): tokenizer step`.

---

### Task 6: Step 3, Model

**Files:**
- Create: `app/src/renderer/workshop/ModelStep.tsx`, `TransformerDiagram.tsx`, `code.ts`, `app/src/renderer/raw.d.ts`
- Modify: `app/electron.vite.config.ts` (`renderer.server.fs.allow` includes the repo root, so the dev server can read `engine/…/model.py`)
- Test: `app/tests/unit/code.test.ts`, `app/tests/e2e/workshop-model.spec.ts`

**Interfaces:**
- Consumes: `GET /presets?vocab_size=<actualVocab>` (with `suggested_steps`), `POST /presets/{key}/benchmark`, `POST /models/assess` (Task 1).
- **The real code (`code.ts`):** `extractPythonClass(source: string, name: string): string | null` returns the `class <name>…` block up to the next top-level statement, without the trailing blank lines. The model source comes from `import modelSource from '../../../../engine/src/aiw_engine/model.py?raw'`, and `raw.d.ts` declares `*?raw`.
- **Do:**
  - **Preset cards:** one card per preset with name, `formatParams(params)`, blurb, and layers, heads, embedding size and context length.
  - **Fit status:**
    - `fits`: "Fits your computer".
    - `tight`: "Tight: may be slow or run out of memory".
    - `too_big`: the card is disabled and shows `fit.reason`.
  - **Speed:** "Measure speed (about 30 s)" on fitting cards. It shows "About <duration> for a decent result (<steps> steps)" or the 409 message.
  - **Custom size:** an "Advanced: custom size" panel with the fields Layers, Heads, Embedding size, Context length and Batch size. It calls `/models/assess` and shows params and fit. "Use this size" is disabled for `too_big` and for 400 errors (the message is shown).
  - **Choosing:** selecting a size stores `ModelChoice` and enables "Next: Training".
- **Learn:**
  - `TransformerDiagram`, an SVG: tokens → embedding → [attention → feed-forward] × layers → probabilities for the next token. The current size's numbers are written on it.
  - What parameters are.
  - "The real code" (collapsed) shows `Block`, `CausalSelfAttention` and `MLP` from `model.py`.

- [ ] **Step 1: Write failing tests.**
  - `code.test.ts`:
    - `extractPythonClass` on a three-class sample returns exactly the middle class.
    - An unknown name gives `null`.
    - The real `model.py` (read with `fs`) yields a block that starts with `class Block(nn.Module):`.
  - `workshop-model.spec.ts`, after Data and Tokenizer:
    - Every card whose status text contains "needs ~" has a disabled choose button.
    - Choosing "Tiny" enables Training.
    - Custom with embedding 30 and heads 4 shows "divisible".
    - Custom with layers 96, heads 64, embedding 8192, context 8192, batch 64 shows "needs ~" and "Use this size" is disabled.
    - "The real code" contains `class CausalSelfAttention`.
    - After choosing Tiny, go back to Tokenizer, switch to "Word pieces (BPE)" and click "Next: Model". Training is disabled with "Choose a model size first."
- [ ] **Step 2:** Run `npx vitest run tests/unit/code.test.ts` and `npm run build && xvfb-run -a npx playwright test workshop-model`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `npm test && npm run typecheck && xvfb-run -a npx playwright test workshop-model`. Expected: pass.
- [ ] **Step 5:** Commit `feat(app): model step`.

---

### Task 7: Live-training logic and the loss chart

**Files:**
- Create: `app/src/renderer/workshop/training.ts`, `chart.ts`, `LossChart.tsx`
- Test: `app/tests/unit/training.test.ts`, `app/tests/unit/chart.test.ts`

**Interfaces:**
- **Live training (`training.ts`):**
  ```ts
  export interface Live {
    status: 'created' | 'running' | 'paused' | 'finished' | 'error';
    step: number; maxSteps: number;
    losses: { step: number; loss: number }[];                  // from 'step' events
    evals: { step: number; train: number; val: number }[];     // from 'eval' events and saved metrics
    samples: { step: number; text: string }[];
    tokensPerSec: number | null; memoryBytes: number | null;
    error: { message: string; suggestion: string } | null;
  }
  export function liveFromDetail(detail: { status: Live['status']; settings: { train: { max_steps: number } }; metrics: { step: number; train_loss: number; val_loss: number }[]; samples: { step: number; text: string }[] }): Live;
  export function reduceLive(s: Live, e: { type: string; [k: string]: unknown }): Live;
  export function timeLeftSeconds(s: Live, batchSize: number, blockSize: number): number | null; // (maxSteps-step)*batch*block/tokensPerSec; null without speed
  export function schedule(maxSteps: number): { eval_every: number; sample_every: number; checkpoint_every: number };
  export function formatDuration(seconds: number): string; // "45 s", "12 min", "1 h 05 min"
  ```
  - `reduceLive` events:
    - `step` and `checkpoint` set `status: 'running'`; `step` also updates step, losses, tokensPerSec and memoryBytes.
    - `eval` appends to evals; `sample` appends to samples.
    - `stopped` → `paused`; `finished` → `finished`.
    - `error` → `error` with message and suggestion.
    - Unknown types leave the state unchanged.
  - `schedule(maxSteps)`:
    - `eval_every = max(10, round(maxSteps / 50))`
    - `sample_every = max(10, round(maxSteps / 20))`
    - `checkpoint_every = max(50, round(maxSteps / 20))`
- **Chart scaling (`chart.ts`):** `scaleSeries(series: { points: { x: number; y: number }[] }[], width: number, height: number, pad: number): { paths: string[]; xTicks: number[]; yTicks: number[] }`.
  - It gives SVG path `d` strings sharing one x and one y domain, with 0 at the bottom of the y range.
  - Non-finite y values are skipped.
  - An empty series gives an empty path.
- **The chart (`LossChart.tsx`):**
  - `LossChart({ series: { name: string; color: string; points: {x,y}[] }[], height?: number })` draws an SVG with axes labelled "Step" and "Loss", a legend, and a `<title>` per series.
  - Colours follow the dataviz skill and stay readable on `#1d2533`.

- [ ] **Step 1: Write failing tests** with exact values from the Interfaces block:
  - `reduceLive` for each event type.
  - `liveFromDetail` rebuilds evals and samples.
  - `timeLeftSeconds`: (100-40)*4*32/1280 = 6. `null` without speed.
  - `schedule(60)` → `{10, 10, 50}`; `schedule(20000)` → `{400, 1000, 1000}`.
  - `formatDuration`: 45 → "45 s", 720 → "12 min", 3900 → "1 h 05 min".
  - `scaleSeries`: two series share a domain; a NaN point is skipped; an empty series gives `''`.
- [ ] **Step 2:** Run `npx vitest run tests/unit/training.test.ts tests/unit/chart.test.ts`. Expected: FAIL.
- [ ] **Step 3:** Implement, loading the dataviz skill first.
- [ ] **Step 4:** Run `npm test && npm run typecheck`. Expected: pass.
- [ ] **Step 5:** Commit `feat(app): live training state and loss chart`.

---

### Task 8: Step 4, Training

**Files:**
- Create: `app/src/renderer/workshop/TrainingStep.tsx`
- Test: `app/tests/e2e/workshop-training.spec.ts`

**Interfaces:**
- Consumes: the draft (Task 3); `POST /runs`, `POST /runs/{id}/start|stop|finish`, `GET /runs/{id}` (plan 1, Task 1); `subscribeRun`; `reduceLive`, `liveFromDetail`, `schedule`, `timeLeftSeconds`, `formatDuration`, `LossChart` (Task 7).
- **Before start:**
  - **Fields:** "Name" (default `<model name> on <data name>`) and "Training steps" (default `suggestedSteps`, 1–10,000,000). Under "Advanced": "Batch size" (from the model choice) and "Learning rate" (3e-4).
  - **"Start training":**
    - It creates the run with `{name, source, clean, tokenizer: {kind, vocab_size}, preset | model, train: {max_steps, batch_size, learning_rate, ...schedule(max_steps)}}` and starts it.
    - It sets `draft.activeRunId`.
    - Errors (400/409) are shown as text, for example "Another run is already training. Stop it first."
- **During and after:**
  - **Progress:**
    - A progress bar showing "Step <step> of <max>".
    - "About <formatDuration> left".
    - "<n> tokens per second".
    - "Memory in use: <formatGB>".
  - **Chart:** `LossChart` with "Training loss" (step losses), and "Validation loss" from evals.
  - **Samples:** a "Watch it learn" list of samples, newest first, each with "Step <n>".
  - **Buttons:** "Pause" (stop), "Resume" (start), and "End training".
    - End: if running, stop and wait for the `stopped` event; then `finish`.
  - **Errors:** an error event shows its message and suggestion.
- **Reattach:** opening the step with `activeRunId` loads `GET /runs/{id}` into `liveFromDetail`, then subscribes. The step unsubscribes on unmount.
- **Learn:** the training loop (predict the next token → measure the error, the loss → adjust the weights → repeat) as a looped diagram; what the two curves mean and why validation loss matters; early samples are nonsense, and that is expected.

- [ ] **Step 1: Write failing e2e tests:**
  - **Live run:** Tiny on Tiny Shakespeare with "Training steps" 60. Expect "Step 60 of 60" and the status "Finished" within 120 s; at least one sample; the chart's validation path is non-empty.
  - **Pause and resume:** with steps 100000, Pause shows "Paused", Resume shows running again, and "End training" ends in "Finished".
  - **Reattach:** start a 100000-step run, close the Workshop window, open it again, and go to Training. The step counter keeps increasing, and the validation curve has its earlier points. End the run.
  - **Second run:** while one run trains, a second "Start training" shows "Another run is already training".
- [ ] **Step 2:** Run `npm run build && xvfb-run -a npx playwright test workshop-training`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `xvfb-run -a npx playwright test workshop-training && npm run typecheck`. Expected: pass.
- [ ] **Step 5:** Commit `feat(app): training step`.

---

### Task 9: Step 5, Generate

**Files:**
- Create: `app/src/renderer/workshop/GenerateStep.tsx`
- Test: `app/tests/e2e/workshop-generate.spec.ts`

**Interfaces:**
- Consumes: `GET /runs` (with `has_checkpoint`), `POST /runs/{id}/generate {prompt, max_new_tokens, temperature, top_k}` → `{text}`.
- **Do:**
  - **Model:** "Model" selects runs with `has_checkpoint`. The default is `draft.activeRunId`.
  - **Input:** a "Prompt" text area and a "Length" field (max_new_tokens 1–2000, default 200).
  - **Temperature:** a slider from 0.1 to 2.0 (default 1.0).
  - **Top-k:** a checkbox "Only pick from the top k tokens" with k from 1 to 200 (default 40). When unchecked, `top_k` is `null`.
  - **"Write":** shows the result with the prompt part dimmed, or the error message.
- **Learn:**
  - The model writes one token at a time by sampling from its probabilities.
  - A diagram shows the same fixed example probabilities at temperature 0.5, 1 and 1.5, drawn as bars. Low temperature is safer and more repetitive; high is more surprising and more often wrong.
  - Top-k cuts off unlikely tokens.
  - A small model's text is often nonsense.

- [ ] **Step 1: Write failing e2e test:** train Tiny for 60 steps through the UI (or create it via `engineRequest` in the test), then open Generate. The run is preselected. "Write" with the prompt "ROMEO:" gives text that starts with "ROMEO:" and is longer than the prompt. Setting temperature to 0.1 and unticking top-k still writes.
- [ ] **Step 2:** Run `npm run build && xvfb-run -a npx playwright test workshop-generate`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `xvfb-run -a npx playwright test workshop-generate && npm run typecheck`. Expected: pass.
- [ ] **Step 5:** Commit `feat(app): generate step`.

---

### Task 10: Runs and Compare

**Files:**
- Create: `app/src/renderer/workshop/RunsView.tsx`
- Test: `app/tests/e2e/workshop-runs.spec.ts`

**Interfaces:**
- Consumes: `GET /runs`, `GET /runs/{id}`, `LossChart` (Task 7); sets `draft.activeRunId` to open a run in Training.
- **List:** one row per run, newest first: name, model size (preset name, or "Custom (<formatParams>)"), data name, tokenizer, status, and created date. Each row has a checkbox and an "Open" button. Open goes to Training with that run.
- **Compare:** "Compare selected" is enabled with 2 or more checked. It shows:
  - one `LossChart` with each run's validation loss, named by run;
  - a table with one column per run and the rows: model size, parameters, context length, batch size, steps, learning rate, data, cleaning, tokenizer, best validation loss, and status;
  - each run's newest sample.
- **Empty state:** "No runs yet. Train a model in step 4 to see it here."
- **Learn:** comparing runs is how to find out how far a computer can go: change one thing at a time.

- [ ] **Step 1: Write failing e2e test:**
  - Create and finish two tiny runs (30 steps each) via `engineRequest`, with different learning rates.
  - Runs lists both. Check both and click "Compare selected": the table shows both learning rates, and the chart has 2 series.
  - "Open" on one shows Training with "Finished".
  - A fresh user-data folder shows the empty-state text.
- [ ] **Step 2:** Run `npm run build && xvfb-run -a npx playwright test workshop-runs`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the whole suite: `cd engine && uv run pytest -q`, then `cd app && npm test && npm run typecheck && npm run build && xvfb-run -a npm run e2e`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(app): runs and compare`, then push.
