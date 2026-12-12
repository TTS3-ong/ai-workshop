# Chat Fine-tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Steps 6 and 7 of the Workshop: fine-tune a model on conversations so it answers in turns, then chat with it. There are two tracks, the user's own model from step 4 and a downloaded small open model, and both end in the same Chat step, where two bots can be compared side by side.

**Architecture:**
- **Engine, shared parts.**
  - One plain-text chat format ("User: …" / "Assistant: …", with a blank line ending each turn) is used by both tracks.
  - Training on a conversation counts only the assistant's words: the other positions get the label `-100`, which the loss ignores.
  - The existing `Trainer` is opened up so it accepts any model and any batch source. Pretraining, own-model fine-tuning and open-model fine-tuning then share one training loop, the same events and the same live Training view.
- **Engine, the two fine-tuning kinds.**
  - A fine-tuning run is a normal run with `settings.kind` set to `"chat"` (own model, starting from a parent run's checkpoint) or `"open"` (a downloaded open model).
  - Open models load with Hugging Face `transformers`, from local files only.
- **Main process.** It downloads the open model files and the larger conversation dataset, using the existing `downloadFile`.
- **Renderer.** It gains a Fine-tuning step and a Chat step. The Training step's live view becomes a shared component.

**Tech Stack:**
- Engine: Python, FastAPI, PyTorch, plus `transformers` and `safetensors`; tests with pytest.
- App: Electron 45, React 19, TypeScript; tests with Vitest and Playwright (`_electron`).

**Spec:** `docs/superpowers/specs/2026-12-11-ai-workshop-design.md`. This plan covers §7.4 steps 6 and 7, §10.1 (both chatbot tracks) and the §9 builder's call on which conversation dataset to use. It builds on plans 1–3 (`2026-12-11-engine-core.md`, `2026-12-11-desktop-launcher.md`, `2026-12-11-workshop-ui.md`).

**Deferred to later plans:** installers, app updates and bundling `uv` (plan 5). This plan adds only what is needed for an existing engine install to pick up the new dependencies: an engine version check.

**Builder's calls made here (open to correction):**
- **Built-in conversations.** A small set written for the app ships with it: `chat_basics.jsonl`, 150 conversations. It uses only characters that Tiny Shakespeare contains, so a character-level model knows every letter.
- **Larger conversation set.** Databricks Dolly 15k (CC BY-SA 3.0, one JSONL file of about 13 MB) is offered as a download.
- **Open models.** The catalog has SmolLM2 135M, SmolLM2 360M and Qwen2.5 0.5B, all Apache-2.0. These are the *base* models, which the user fine-tunes into a chatbot themselves.
- **Fine-tuning method.** Fine-tuning updates all of the model's weights, so it goes through the same memory check as pretraining. There is no LoRA.
- **Chat format.** Both tracks use the same template. For an open model this replaces its own chat template, so the two bots are trained and prompted the same way.

## Global Constraints

- **No black box.** Every step has a **Learn** part (a short explanation with a diagram) and a **Do** part (the action). Learn text is plain English, sentence case, 2–4 short paragraphs, and explains every technical word it uses.
- **Honest results.** Replies are shown exactly as the model wrote them. The Chat step says plainly that small models make things up and that a model that was not fine-tuned does not answer in turns.
- **Never freeze the PC.** An open model or a fine-tuning batch whose fit is `too_big` cannot be chosen, and the UI shows its reason (for example "needs ~9.4 GB, you have 7.1 GB"). The engine refuses it too, with a 400.
- **Data stays on the machine.** The only network access is a download the user starts: an open model's files or the Dolly dataset. The engine never reaches the network. It sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before importing `transformers`, and it loads models with `local_files_only=True`.
- The renderer reaches the engine only through `window.aiw` (CSP stays `'self'`). Downloads run in the main process.
- **One training run at a time** (engine rule). This includes fine-tuning. The engine's 409 messages are shown as they are.
- **Chat format.** These values are exact:
  - `USER = "User: "`, `ASSISTANT = "Assistant: "`, `END = "\n\n"`.
  - A turn is rendered as `USER + text + "\n"` or as `ASSISTANT + text + END`.
  - Message text is stripped, and runs of blank lines inside it are collapsed to one newline, so `END` only ever ends a turn.
- **Fine-tuning defaults:**
  - Learning rate: own model `1e-4`, open model `3e-5`.
  - Batch size: own model, its parent's batch size capped at 16; open model, 4.
  - Context: own model, its `block_size`; open model, 512.
  - Steps: `clamp(round(3 * conversations / batch), 100, 2000)`.
  - Warm-up steps: `min(100, max_steps // 10)`.
- Platforms: Windows, macOS (Apple Silicon) and Linux. Only Linux runs here.
- The visual system and Learn/Do layout continue plan 3: ink-blue `#151b26`, panel `#1d2533`, line `#2b3546`, text `#e7eaf0`, muted `#8d97a8`, amber `#f0b54a`, IBM Plex Sans. Load `frontend-design:frontend-design` before Task 6.
- **E2e tests:**
  - They use the real engine at `engine/.venv` (`AIW_ENGINE_PYTHON`) under `xvfb-run -a`.
  - Pretraining in a test uses Tiny with at most 60 steps; fine-tuning in a test uses at most 30 steps.
  - Open-model tests use a tiny randomly initialised model created locally (Task 4). They never download a real model.

## Review Focus

1. **The conversation text has characters the model's tokenizer doesn't know.** This happens with a character tokenizer trained on Shakespeare and Dolly's digits or accents. The preview says how many characters will be dropped. Training drops them and never crashes or learns the "unknown" token. (Tasks 1 and 3)
2. **An open-model download is cut off part-way through its files.** The model is not shown as downloaded until every file is complete. No `.part` file is ever loaded, and Download starts cleanly again. (Task 5)
3. **The open model is too big for the machine** (for example Qwen2.5 0.5B on a 8 GB laptop). Its card is greyed out with the reason, and the engine refuses to create the run (400). (Tasks 4 and 7)
4. **A chat outgrows the model's context, or the model never writes the end marker.** The oldest turns are dropped so a reply still comes, and a reply stops at the length limit. (Tasks 1 and 3)
5. **An existing install meets the new engine,** or a run saved before this plan is opened. The launcher reinstalls the engine because its version changed, instead of failing on `import transformers`. A run without `settings.kind` counts as pretraining everywhere: it can be listed, compared, chatted with and fine-tuned. (Tasks 3 and 5)

---

## File Structure

```
engine/src/aiw_engine/chat.py              # chat format, conversation data, masked batches, replies (Task 1)
engine/src/aiw_engine/assets/chat_basics.jsonl   # built-in conversations (Task 1)
engine/src/aiw_engine/model.py             # sample_next shared by GPT and open models (Task 2)
engine/src/aiw_engine/train.py             # Trainer takes any model + batch source (Task 2)
engine/src/aiw_engine/api.py               # fine-tune, chat, chat datasets, open models (Tasks 3, 4)
engine/src/aiw_engine/openmodels.py        # open-model catalog, fit, loading (Task 4)
engine/src/aiw_engine/sizing.py            # memory estimate by parameter count (Task 4)
engine/src/aiw_engine/__init__.py, engine/pyproject.toml   # version 0.2.0, new deps (Task 4)
engine/tests/test_chat.py, test_train.py, test_api.py, test_openmodels.py, test_sizing.py
engine/tests/tiny_open_model.py            # writes a tiny random open model to a folder (Task 4)
app/src/shared/catalog.ts, types.ts        # Dolly entry, folders, model events, REQUIRED_ENGINE_VERSION (Task 5)
app/src/main/installer.ts, ipc.ts, index.ts, app/src/preload/index.ts   # Task 5
app/src/renderer/workshop/
  LiveRun.tsx          # moved out of TrainingStep.tsx (Task 6)
  draft.ts, Workshop.tsx                # finetuneRunId, step rules, reattach by kind (Task 6)
  FinetuneStep.tsx, ChatFormatDiagram.tsx   # Tasks 6, 7
  ChatStep.tsx         # Task 8
  RunsView.tsx         # run types (Task 9)
app/tests/unit/draft.test.ts, installer.test.ts, download/ipc tests
app/tests/e2e/workshop-finetune.spec.ts, workshop-open-model.spec.ts, workshop-chat.spec.ts
```

---

### Task 1: Chat format and conversation data (engine)

**Files:**
- Create: `engine/src/aiw_engine/chat.py`, `engine/src/aiw_engine/assets/chat_basics.jsonl`
- Test: `engine/tests/test_chat.py`

**Interfaces:**
- Produces (`chat.py`):
  ```python
  USER = "User: "; ASSISTANT = "Assistant: "; END = "\n\n"
  CHAT_DATASET_NAMES = {"chat-basics": "Chat basics (built in)"}
  Message = dict  # {"role": "user" | "assistant", "content": str}
  def normalize(text: str) -> str
  def render(conversation: list[Message]) -> list[tuple[str, bool]]   # (text, trained) segments
  def load_conversations(source: str, data_dir: Path) -> list[list[Message]]
  def list_chat_datasets(data_dir: Path) -> list[dict]  # {key, name, source, conversations, builtin}
  def drop_unknown(text: str, tok: Tokenizer) -> tuple[str, int]  # char tokenizer only; others unchanged, 0
  class ChatExamples:  # Batches (Task 2)
      def __init__(self, conversations, tok, block_size: int, seed: int = 1337): ...
      dropped_chars: int; n_train: int; n_val: int
      def get(self, split: str, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]
  def chat_prompt(history: list[Message], message: str) -> str
  def cut_reply(text: str) -> str            # up to the first END, stripped
  def fit_prompt(ids: list[int], room: int) -> list[int]   # keep the newest `room` tokens
  ```
- **Formats `load_conversations` accepts:**
  - One JSON object per line, either `{"messages": [{"role", "content"}, …]}` or `{"instruction", "context", "response"}` (the Dolly format).
  - For a Dolly line, the user turn is `instruction`, or `instruction + "\n" + context` when there is a context.
- **What `load_conversations` returns, and its errors:**
  - Conversations with no assistant turn are skipped.
  - `source` is either a built-in key or a path to a `.jsonl` file under `<data_dir>/chat/`.
  - These cases raise `DataError` with the given message:
    - A line that is not JSON: "Line <n> of <file> is not valid JSON."
    - No conversations left: "This file has no conversations with an assistant reply."
- **`chat_basics.jsonl`:**
  - 150 conversations: 120 with one exchange and 30 with two.
  - Topics: greetings, the app and how models learn, everyday questions and small talk.
  - The assistant never claims to be a person.
  - Only these characters appear: letters, space, newline and `!$&',-.:;?` (the Tiny Shakespeare character set, without `3`).
  - Each assistant reply is at most 200 characters.
- **`ChatExamples`:**
  - The last 10% of conversations (at least 1) are validation.
  - Each conversation is encoded segment by segment. A segment that is not trained gets the label `-100`.
  - It is cut to `block_size + 1` tokens. Padding uses id 0 with label `-100`.
  - `get` returns `x = ids[:, :-1]` and `y = labels[:, 1:]`.
  - A conversation whose trained part falls entirely beyond the cut is skipped.

- [ ] **Step 1: Write failing tests** in `test_chat.py`:
  - `test_render_marks_only_assistant_text_as_trained`: for `[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]`, `render` gives `[("User: Hi\n", False), ("Assistant: ", False), ("Hello!\n\n", True)]`.
  - `test_normalize_collapses_blank_lines`: `normalize("  a\n\n\nb  ") == "a\nb"`.
  - `test_load_messages_and_dolly_formats` (tmp files): a Dolly line with a context becomes a user turn `"instr\nctx"`. A line with no assistant turn is skipped.
  - `test_load_bad_json_names_the_line`: the second line is broken, so the error matches "Line 2 of".
  - `test_builtin_set_fits_shakespeare_characters`: 150 conversations; every character is in `set(load_text("shakespeare")) - {"3"}`; every reply is at most 200 characters.
  - `test_examples_ignore_non_assistant_positions`: with a `CharTokenizer` trained on the built-in text, every `y` position that comes from user or padding text is `-100`, and positions from assistant text are not.
  - `test_unknown_characters_are_dropped_and_counted`: a char tokenizer trained on "abc " gets a conversation containing "abcé9". `dropped_chars == 2`, and no id 0 appears in `x`.
  - `test_chat_prompt_and_cut_reply`: `chat_prompt([], "Hi") == "User: Hi\nAssistant: "`, and `cut_reply("Sure.\n\nUser: x") == "Sure."`.
  - `test_fit_prompt_keeps_newest_tokens`: `fit_prompt(list(range(10)), 4) == [6, 7, 8, 9]`.
- [ ] **Step 2:** Run `cd engine && uv run pytest tests/test_chat.py -q`. Expected: FAIL (no module `chat`).
- [ ] **Step 3:** Write `chat_basics.jsonl`, then implement `chat.py`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(engine): chat format and conversation data`.

---

### Task 2: One training loop for any model and batch source (engine)

**Files:**
- Modify: `engine/src/aiw_engine/model.py`, `train.py`, `api.py` (the `start_run` call site)
- Test: `engine/tests/test_train.py`, `test_model.py`

**Interfaces:**
- Produces:
  ```python
  # model.py
  def sample_next(logits: torch.Tensor, temperature: float, top_k: int | None) -> torch.Tensor  # (B, 1) ids
  # train.py
  class Batches(Protocol):
      def get(self, split: str, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]: ...
  class TokenStream:  # pretraining batches
      def __init__(self, train_ids: np.ndarray, val_ids: np.ndarray, block_size: int): ...
  class Trainer:
      def __init__(self, run: Run, train_cfg: TrainConfig, tok: Tokenizer, model: nn.Module,
                   batches: Batches, device: str, *, ckpt_meta: dict,
                   sample_prompt: str = "\n", sample_stop: str | None = None): ...
  def pretrain_trainer(run, model_cfg, train_cfg, tok, train_ids, val_ids, device) -> Trainer
  ```
- **What the generalized `Trainer` does:**
  - The model is any module with `forward(idx, targets) -> (logits, loss)`, `generate(idx, n, temperature, top_k)` and a `block_size` attribute. `GPT` gains a `block_size` property.
  - Checkpoints store `{"model", "optimizer", "step", "train_cfg", **ckpt_meta}`.
  - `_sample` encodes `sample_prompt` and generates `sample_tokens` tokens. The sample text is `sample_prompt + new text`, cut at `sample_stop` when it is given.
  - Loss for evaluation and training comes from `batches.get`.
  - `pretrain_trainer` seeds torch and numpy, builds `GPT`, wraps the ids in `TokenStream`, and passes `ckpt_meta={"model_cfg": cfg.to_dict()}`.
  - `GPT.generate` uses `sample_next`.
  - `GPT.forward`'s `cross_entropy` uses `ignore_index=-100`. That is already PyTorch's default; a test pins it.

- [ ] **Step 1: Write failing tests:**
  - `test_sample_next_respects_top_k`: logits `[[0., 5., 1.]]` with `top_k=1` always give id 1.
  - `test_gpt_loss_ignores_minus_100`: targets that are all `-100` except one position give the same loss as computing it on that single position.
  - `test_trainer_runs_with_a_custom_batch_source`: a `Batches` stub returns fixed tensors. The `Trainer` trains 5 steps, and the checkpoint contains the given `ckpt_meta` keys.
  - Update the existing `test_train.py` helper to use `pretrain_trainer`. All existing trainer tests must still pass unchanged otherwise.
  - `test_sample_is_cut_at_the_stop_text`: a stub model that always writes "a" followed by END gives a sample ending right before END.
- [ ] **Step 2:** Run `uv run pytest tests/test_train.py tests/test_model.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Switch `api.start_run` to `pretrain_trainer`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass (no change in behaviour for pretraining).
- [ ] **Step 5:** Commit `refactor(engine): trainer takes any model and batch source`.

---

### Task 3: Fine-tuning your own model, and chatting, over the API (engine)

**Files:**
- Modify: `engine/src/aiw_engine/api.py`, `runs.py` (copying a tokenizer file)
- Test: `engine/tests/test_api.py`

**Interfaces:**
- Consumes: Task 1 `chat.*`, Task 2 `Trainer`, `TokenStream`, `pretrain_trainer`.
- **New and changed endpoints:**
  - `GET /chat-datasets` → `list_chat_datasets(data_dir)`.
  - `POST /chat-datasets/preview {source, run_id}` → `{conversations, examples: [[{text, trained}]] (first 3), dropped_chars, tokens}`. It uses the run's tokenizer and the run's block size.
  - `POST /runs/{id}/finetune {name, dataset, train: TrainSpec}` creates a child run.
    - Its settings are `{"kind": "chat", "parent": id, "dataset": dataset, "source": parent source, "preset": parent preset, "tokenizer", "model", "clean": parent clean, "train", "fit"}`. Its `tokenizer.json` is a copy of the parent's.
    - The parent must have a checkpoint, or it answers 400 "This run has no trained model yet. Train it first."
    - Defaults come from Global Constraints. The fit is checked with the chosen batch size: `too_big` answers 400.
  - `POST /runs/{id}/start` dispatches on `settings.get("kind", "pretrain")`.
    - `chat`: it builds `GPT` from `settings.model`, loads the parent checkpoint's weights (unless this run already has its own checkpoint, which `_resume` loads), and uses `ChatExamples(load_conversations(dataset))`.
    - It sets `sample_prompt = chat_prompt([], "Hello! Who are you?")` and `sample_stop = END`, with `ckpt_meta={"model_cfg": …}`.
  - `POST /runs/{id}/chat {messages: [Message], max_new_tokens=200 (1–1000), temperature=0.8, top_k=40|null}` → `{reply}`.
    - The last message must be a user message, otherwise 400 "The last message must be from the user."
    - The prompt is the rendered history plus `ASSISTANT`. Its ids go through `fit_prompt` with `room = block_size - max_new_tokens` (at least 1), and generation stops when the decoded new text contains `END`.
    - It works for every run with a checkpoint, pretraining included. It runs on the CPU while a training run is busy, like `/generate`.
  - `/generate` and `/chat` share `load_for_generation(run, device) -> (model, tok)` and the existing one-model cache.
  - `listed()` adds `"kind"` (default `"pretrain"`) and, for chat runs, `"parent_name"`.

- [ ] **Step 1: Write failing tests:**
  - `test_finetune_needs_a_trained_parent`: a parent without a checkpoint answers 400 with the message above.
  - `test_finetune_trains_and_chats` (a Tiny char parent trained 10 steps, then fine-tuned 10 steps on `chat-basics`):
    - The child reaches `finished`, its `kind` is `"chat"`, its `metrics` and `samples` are non-empty, and the sample starts with "User: Hello! Who are you?\nAssistant: ".
    - `POST /chat` answers 200 with a string `reply` that contains no "\n\n".
  - `test_chat_with_a_pretrained_run_and_long_history`: a 300-message history on the 10-step parent still answers 200.
  - `test_chat_last_message_must_be_user`: answers 400 with the message.
  - `test_chat_preview_counts_dropped_characters`:
    - The source is a tmp `<data>/chat/x.jsonl` containing "é".
    - With the char run, `dropped_chars` is at least 1.
    - The preview's examples mark the assistant segments `trained: true`.
  - `test_old_runs_count_as_pretraining`: a run whose `run.json` has its `kind` removed lists with `kind == "pretrain"` and can be fine-tuned.
  - `test_second_finetune_start_is_409`: while a pretraining run trains, starting a fine-tune run answers 409 "Another run is already training. Stop it first."
- [ ] **Step 2:** Run `uv run pytest tests/test_api.py -q -k "finetune or chat or old_runs"`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(engine): fine-tune your own model and chat with it`.

---

### Task 4: Open models (engine)

**Files:**
- Create: `engine/src/aiw_engine/openmodels.py`, `engine/tests/tiny_open_model.py`, `engine/tests/test_openmodels.py`
- Modify: `engine/pyproject.toml` (add `transformers>=4.45`, `safetensors`; version `0.2.0`), `engine/src/aiw_engine/__init__.py` (`__version__ = "0.2.0"`), `sizing.py`, `api.py`
- Test: `engine/tests/test_sizing.py`, `test_api.py`

**Interfaces:**
- Produces (`openmodels.py`):
  ```python
  @dataclass(frozen=True)
  class OpenModel:
      key: str; name: str; repo: str; params: int; n_layer: int; n_embd: int; n_head: int
      vocab_size: int; license: str; approx_bytes: int; blurb: str
      files: tuple[str, ...] = ("config.json", "model.safetensors", "tokenizer.json")
  OPEN_MODELS: dict[str, OpenModel]
  def file_url(m: OpenModel, file: str) -> str   # https://huggingface.co/<repo>/resolve/main/<file>
  def model_dir(data_dir: Path, key: str) -> Path   # <data_dir>/models/<key>
  def is_downloaded(data_dir: Path, key: str) -> bool  # every file present, no .part counted
  class OpenCausalLM(nn.Module):   # forward(idx, targets) -> (logits, loss); generate(...); block_size
      def __init__(self, hf_model, block_size: int): ...
  def load_open_model(data_dir: Path, key: str, block_size: int) -> tuple[OpenCausalLM, BPETokenizer]
  ```
- **Catalog values** (approximate; used for sizing and display only):

  | key | name | repo | params | layers | embd | heads | vocab | approx_bytes | blurb |
  |---|---|---|---|---|---|---|---|---|---|
  | `smollm2-135m` | SmolLM2 135M | `HuggingFaceTB/SmolLM2-135M` | 134_515_008 | 30 | 576 | 9 | 49_152 | 270_000_000 | "Small and quick; fine-tunes on a laptop" |
  | `smollm2-360m` | SmolLM2 360M | `HuggingFaceTB/SmolLM2-360M` | 361_821_120 | 32 | 960 | 15 | 49_152 | 724_000_000 | "Better answers; needs a good GPU or patience" |
  | `qwen2.5-0.5b` | Qwen2.5 0.5B | `Qwen/Qwen2.5-0.5B` | 494_032_768 | 24 | 896 | 14 | 151_936 | 988_000_000 | "The largest here; best with a gaming GPU" |

  All three use the licence "Apache-2.0".
- **Loading:**
  - `openmodels.py` sets `os.environ.setdefault("HF_HUB_OFFLINE", "1")` and `os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")` at import. It imports `transformers` only inside `load_open_model`, so engine start-up stays fast.
  - It loads with `AutoModelForCausalLM.from_pretrained(dir, torch_dtype=torch.float32, local_files_only=True)`.
  - The tokenizer is `BPETokenizer(HFTokenizer.from_file(dir/"tokenizer.json"))`. The block size is `min(512, config.max_position_embeddings)`.
- **Sizing changes (`sizing.py`):**
  - `estimate_memory(params, n_layer, n_embd, n_head, vocab_size, block_size, batch_size, device) -> int` takes over the body of `estimate_train_memory`, which now calls it.
  - `fit_for(needed: int, hw, memory_fraction) -> Fit` takes over the thresholds and reason of `assess`, which now calls it.
- **API:**
  - `GET /open-models?batch_size=4` returns, per model: `{key, name, repo, params, license, approx_bytes, blurb, downloaded, fit, files: [{name, url}]}`.
  - `POST /open-models/{key}/runs {name, dataset, train: TrainSpec}` creates a run with `{"kind": "open", "open_model": key, "dataset", "train", "fit", "tokenizer": {"kind": "bpe", "vocab_size"}}`. It answers 400 in each of these cases:
    - The model is not downloaded: "Download this model first."
    - The model is too big: "This model is too big for this machine: <reason>."
    - The key is unknown: "Unknown open model '<key>'."
  - The run's `tokenizer.json` is saved from the open model's tokenizer.
  - `start` with kind `open` loads the model, uses `ChatExamples` with block size 512, and passes `ckpt_meta={"open_model": key, "block_size": 512}`. Its sample settings are the same as Task 3's.
  - `load_for_generation` handles `"open_model"` checkpoints: it loads the base model, then the checkpoint's weights.
  - `listed()` shows the open model's name as `size_name` and its catalog `params` for kind `open`.
- **The tiny test model.** `tiny_open_model.py` has a `main(dir)` that writes a random `LlamaConfig` model with these settings: `hidden_size=32`, `intermediate_size=64`, `num_hidden_layers=2`, `num_attention_heads=2`, `num_key_value_heads=2`, `max_position_embeddings=128`, and `vocab_size` equal to the tokenizer's.
  - It saves the model with `save_pretrained(safe_serialization=True)`.
  - It writes a `tokenizer.json` from a byte-level BPE with vocabulary 300, trained on the built-in conversations.
  - It runs as `python tiny_open_model.py <dir>`.

- [ ] **Step 1:** Run `cd engine && uv add "transformers>=4.45" safetensors`. Expected: the lockfile updates and `uv run python -c "import transformers"` works.
- [ ] **Step 2: Write failing tests:**
  - `test_offline_flags_are_set_on_import`: after `import aiw_engine.openmodels`, both environment variables equal "1".
  - `test_is_downloaded_needs_every_file`: with config and tokenizer present and `model.safetensors.part` present, it gives False. After the rename, True.
  - `test_tiny_open_model_loads_trains_and_generates`: a fixture writes the tiny model to `<tmp>/models/smollm2-135m`. `load_open_model` returns a model with a finite loss on a `ChatExamples` batch, and `generate` adds tokens.
  - `test_estimate_memory_matches_the_old_formula`: for every preset, `estimate_train_memory` is unchanged. Compare with values recorded before the refactor.
  - `test_open_models_list_and_fit` (API): 3 entries. `downloaded` is true only for the fixture key, and a fake `HardwareInfo` with 1 GB makes Qwen `too_big`.
  - `test_open_model_run_trains_and_chats` (API, tiny fixture): create, start, wait for `finished` (10 steps), then `POST /chat` answers 200. `/generate` works too.
  - `test_open_model_run_refusals`: not downloaded, unknown key, and too big each answer 400 with the messages above.
- [ ] **Step 3:** Run `uv run pytest tests/test_openmodels.py tests/test_sizing.py -q`. Expected: FAIL.
- [ ] **Step 4:** Implement.
- [ ] **Step 5:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 6:** Commit `feat(engine): fine-tune a small open model`.

---

### Task 5: Downloads and engine version check (main process)

**Files:**
- Modify: `app/src/shared/catalog.ts`, `app/src/shared/types.ts`, `app/src/main/installer.ts`, `app/src/main/ipc.ts`, `app/src/main/index.ts`, `app/src/preload/index.ts`
- Test: `app/tests/unit/installer.test.ts`, `app/tests/unit/ipc.test.ts`

**Interfaces:**
- Consumes: `GET /open-models` (Task 4), `downloadFile` (plan 3).
- **Engine version check:**
  - `REQUIRED_ENGINE_VERSION = '0.2.0'` in `shared/types.ts`.
  - `needsInstall(marker)` is true when the marker is missing or `marker.engineVersion !== REQUIRED_ENGINE_VERSION`. Then the launcher runs its normal setup; the existing steps skip work that is already done.
- **Dolly in the catalog:**
  - `DOWNLOADABLE` entries gain `folder: 'datasets' | 'chat'` and `ext: '.txt' | '.jsonl'`. TinyStories is `datasets`/`.txt`.
  - New entry: `{key: 'dolly', name: 'Dolly 15k (instructions and answers)', url: 'https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl', approxBytes: 13_100_000, license: 'CC BY-SA 3.0', folder: 'chat', ext: '.jsonl'}`.
  - `downloadDataset(key)` saves to `<workshopDataDir>/<folder>/<key><ext>`.
- **Open-model download:**
  - `downloadOpenModel(key): Promise<boolean>`, `cancelModelDownload(key): Promise<void>`, `onModelEvent(cb)`. Events use the `DatasetEvent` shape on the channel `'model-event'`.
  - It reads the model's file list and URLs from the engine's `GET /open-models`. It downloads each file in turn into `<workshopDataDir>/models/<key>/<file>` with `downloadFile`, reporting progress summed over all files against the sum of the content lengths, throttled to 250 ms.
  - On error or cancel, the file in progress is removed (by `downloadFile`). Completed files stay, and the engine shows the model as not downloaded until all files exist.
  - A second call for the same key while one runs resolves `false`. Shutdown aborts all downloads.
  - Test hook (e2e builds only): `__aiwTest.openModelBaseUrl` replaces `https://huggingface.co` at the start of each URL.

- [ ] **Step 1: Write failing tests:**
  - `installer.test.ts`: `needsInstall(null)` is true; a marker with `engineVersion: '0.1.0'` gives true; one with `'0.2.0'` gives false.
  - `ipc.test.ts`:
    - `downloadDataset('dolly')` writes to `<data>/chat/dolly.jsonl`.
    - `downloadOpenModel` with a fake engine and a fake fetch writes all three files, emits growing progress and `done`.
    - When the second file fails, the first file stays, the second has no `.part`, and an `error` event is sent.
    - A second concurrent call resolves `false`.
- [ ] **Step 2:** Run `cd app && npx vitest run tests/unit/installer.test.ts tests/unit/ipc.test.ts`. Expected: FAIL.
- [ ] **Step 3:** Implement, including the preload functions and the `AiwApi` types.
- [ ] **Step 4:** Run `npm test && npm run typecheck`. Expected: pass.
- [ ] **Step 5:** Commit `feat(app): open-model and conversation downloads; engine version check`.

---

### Task 6: Step 6, Fine-tuning your own model

**Files:**
- Create: `app/src/renderer/workshop/LiveRun.tsx` (moved out of `TrainingStep.tsx`, unchanged in behaviour), `FinetuneStep.tsx`, `ChatFormatDiagram.tsx`
- Modify: `draft.ts`, `Workshop.tsx`, `TrainingStep.tsx`, `styles.css`
- Test: `app/tests/unit/draft.test.ts`, `app/tests/e2e/workshop-finetune.spec.ts`, `app/tests/e2e/workshop-shell.spec.ts`

**Interfaces:**
- Consumes: Task 3 endpoints, Task 5 `downloadDataset('dolly')`, plan 3 `LiveRun`.
- **Draft rules:**
  - `Draft` gains `finetuneRunId: string | null`.
  - `stepStatus(d, hasTrainedRun)`: `finetune` is always enabled, because the open-model track needs no trained run. `chat` is enabled when `hasTrainedRun`, otherwise "Train or fine-tune a model first."
- **Reattach:** the Workshop's on-open check routes a running run by its `kind`. `pretrain` goes to `activeRunId`; `chat` and `open` go to `finetuneRunId`.
- **The Fine-tuning step:**
  - **Track choice:** a radiogroup "Your own model" / "An open model". The open track arrives in Task 7; until then it shows nothing.
  - **Your own model:**
    - "Model" selects runs with `has_checkpoint` (any kind). The default is `draft.activeRunId` when it has a checkpoint.
    - If there is none: "Train a model in step 4 first, or choose an open model."
  - **Conversations:** a radiogroup of `GET /chat-datasets`, plus a Dolly download card ("Download (~13 MB)", progress, Cancel, licence line).
  - **Preview:**
    - It shows the first 2 examples from `/chat-datasets/preview`, with the trained segments highlighted in amber, and the line "Only the highlighted words are trained."
    - When `dropped_chars > 0`, it adds: "<n> characters in these conversations are not in your model's tokenizer and will be left out."
  - **Fields:**
    - "Name": `<base name> + " (chat)"`.
    - "Fine-tuning steps": the default from Global Constraints, computed from the conversation count and batch.
    - Under "Advanced": "Learning rate" (`1e-4`) and "Batch size".
  - **"Start fine-tuning"** creates and starts the run, then sets `draft.finetuneRunId`. Errors are shown as text.
  - **Live view:** with `finetuneRunId` set, the step shows `LiveRun`. Its "New run" clears `finetuneRunId`.
  - **Learn:**
    - Pretraining (reading lots of text, learning language) versus fine-tuning (a short extra training on examples of the wanted behaviour, here conversations, with a lower learning rate so it keeps what it knew).
    - `ChatFormatDiagram` shows one rendered conversation with the trained part highlighted.
    - Why only the assistant's words are trained.
    - That a tiny model learns the shape of a conversation long before it says anything sensible.

- [ ] **Step 1: Write failing tests:**
  - `draft.test.ts`: `finetune` is enabled on the initial draft; `chat` is disabled with the reason above until `hasTrainedRun`.
  - `workshop-shell.spec.ts`: update the expectations ("6 Chat fine-tuning" enabled, "7 Chat" disabled with the new reason).
  - `workshop-finetune.spec.ts`:
    - **Live run:** train Tiny (char) for 60 steps through the UI, open "6 Chat fine-tuning", keep "Chat basics", set steps to 30, and start. Expect "Finished" within 120 s, and a sample that starts with "User: Hello! Who are you?".
    - **Preview:** at least one highlighted segment; the text "Only the highlighted words are trained."
    - **Reattach:** start a 100000-step fine-tune, close and reopen the Workshop, and open step 6. It shows the live run; End training reaches "Finished".
- [ ] **Step 2:** Run `npm run build && xvfb-run -a npx playwright test workshop-finetune workshop-shell && npx vitest run tests/unit/draft.test.ts`. Expected: FAIL.
- [ ] **Step 3:** Implement (load `frontend-design:frontend-design` first).
- [ ] **Step 4:** Run `npm test && npm run typecheck && npm run build && xvfb-run -a npx playwright test workshop-finetune workshop-shell workshop-training`. Expected: pass.
- [ ] **Step 5:** Commit `feat(app): fine-tune your own model`.

---

### Task 7: Step 6, the open-model track

**Files:**
- Modify: `app/src/renderer/workshop/FinetuneStep.tsx`, `styles.css`
- Test: `app/tests/e2e/workshop-open-model.spec.ts`

**Interfaces:**
- Consumes: `GET /open-models`, `POST /open-models/{key}/runs` (Task 4); `downloadOpenModel`, `cancelModelDownload`, `onModelEvent` (Task 5); `__aiwTest.openModelBaseUrl`.
- **"An open model" track:**
  - **Cards:** one `<article aria-label=name>` card per model with its params (`formatParams`), blurb, licence and download size. Each has a FitLine (same copy as plan 3's Model step).
  - **Not downloaded:** "Download (~270 MB)" with progress and Cancel. A `too_big` model's button is disabled.
  - **Downloaded:** "Use <name>", disabled when `too_big`.
  - **After "Use":** the same Conversations, Preview, Fields and Start controls as Task 6. Defaults are learning rate `3e-5` and batch 4, and the name is `<model name> (chat)`. Start creates the run through `POST /open-models/{key}/runs`, then shows `LiveRun`.
  - **Learn (open-model part):**
    - An open model was pretrained by others on billions of words, which is far more than a home computer could do.
    - Fine-tuning it is quicker and gives better answers, but you didn't build what it knows.
    - Fine-tuning your own model instead shows every step.
    - Chat with both in step 7 to compare them.

- [ ] **Step 1: Write failing e2e test** `workshop-open-model.spec.ts`:
  - Before the app starts, the test makes a tiny open model with `ENGINE_PYTHON engine/tests/tiny_open_model.py <dir>/HuggingFaceTB/SmolLM2-135M/resolve/main`. It serves `<dir>` from a local HTTP server and sets `__aiwTest.openModelBaseUrl`.
  - Open step 6 and choose "An open model". The "SmolLM2 135M" card shows "Download". Click it; "Use SmolLM2 135M" appears.
  - Use it, set steps to 20, and start. Expect "Finished" within 120 s.
  - **Cut-off download:** a server that stalls after half of `model.safetensors`, plus Cancel. The card shows "Download" again, and `<data>/models/smollm2-135m` contains no `.part` file.
- [ ] **Step 2:** Run `npm run build && xvfb-run -a npx playwright test workshop-open-model`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `xvfb-run -a npx playwright test workshop-open-model workshop-finetune && npm run typecheck`. Expected: pass.
- [ ] **Step 5:** Commit `feat(app): fine-tune an open model`.

---

### Task 8: Step 7, Chat

**Files:**
- Create: `app/src/renderer/workshop/ChatStep.tsx`
- Modify: `Workshop.tsx`, `styles.css`
- Test: `app/tests/e2e/workshop-chat.spec.ts`

**Interfaces:**
- Consumes: `GET /runs` (`has_checkpoint`, `kind`, `size_name`), `POST /runs/{id}/chat` (Task 3).
- **Choosing the bots:**
  - "Bot" selects runs with `has_checkpoint`, labelled `<name> — <type>`. The type is one of "chat fine-tuned", "open model, chat fine-tuned" or "not fine-tuned".
  - The default is `draft.finetuneRunId`, otherwise the newest chat or open run, otherwise the newest run.
  - A checkbox "Compare with another bot" shows a second "Second bot" select. The Chat then shows two columns, and each message goes to both bots, each with its own history.
- **The conversation:**
  - It is a `<ol aria-label="Conversation">` per bot. User messages are on the right, and replies are on the left exactly as returned.
  - "Message" is a textarea; Enter sends and Shift+Enter makes a new line. "Send" is disabled while waiting, and each bot shows "Thinking…" until its reply arrives.
  - An empty reply shows "(no answer)" in muted text.
  - "New conversation" clears both histories.
  - **Settings** (`<details>`): "Temperature" (0.1–2.0, default 0.8), "Only pick from the top k tokens" (default on, k 40), and "Reply length" (1–1000, default 200).
  - Errors from `/chat` show under the column they belong to.
- **Learn:**
  - How a chat works: the whole conversation is sent each time, rendered in the training format, and the model continues after "Assistant: " until it writes a blank line.
  - That it remembers only what fits in its context.
  - That small models make things up.
  - Try a model that was not fine-tuned, to see that it does not answer in turns.

- [ ] **Step 1: Write failing e2e test** `workshop-chat.spec.ts`:
  - Create a Tiny pretraining run (30 steps) and a chat fine-tune of it (30 steps) through `engineRequest`, waiting for `finished`.
  - Open "7 Chat". The default bot is the chat run (its type is "chat fine-tuned").
  - Send "Hello". The conversation has the user message, and then a reply item (or "(no answer)") within 60 s.
  - Tick "Compare with another bot" and choose the pretraining run. Send "Who are you?": two conversations each get a reply.
  - "New conversation" empties both.
- [ ] **Step 2:** Run `npm run build && xvfb-run -a npx playwright test workshop-chat`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `xvfb-run -a npx playwright test workshop-chat && npm run typecheck`. Expected: pass.
- [ ] **Step 5:** Commit `feat(app): chat with your bots`.

---

### Task 9: Run types in Runs and Compare, then the whole suite

**Files:**
- Modify: `app/src/renderer/workshop/RunsView.tsx`
- Test: `app/tests/e2e/workshop-runs.spec.ts`

**Interfaces:**
- Consumes: `kind`, `parent_name`, `size_name`, `params` from `GET /runs` (Tasks 3 and 4).
- **Runs list:** gains a "Type" column with the values "Pretrained", "Chat fine-tune of <parent name>" and "Open model, chat fine-tune".
- **Data column:** for chat and open runs it shows the conversation set's name (from `GET /chat-datasets`, falling back to the file stem).
- **Compare table:** gains a "Type" row. For open runs, context length shows 512 and tokenizer shows "Open model's".

- [ ] **Step 1: Extend the failing e2e test:**
  - A chat fine-tune (made through `engineRequest`) is listed as "Chat fine-tune of <parent>".
  - Comparing it with its parent shows both types in the table.
- [ ] **Step 2:** Run `npm run build && xvfb-run -a npx playwright test workshop-runs`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the whole suite: `cd engine && uv run pytest -q`, then `cd app && npm test && npm run typecheck && npm run build && xvfb-run -a npm run e2e`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(app): run types in Runs and Compare`, then push.
