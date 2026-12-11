# Engine Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A headless Python engine that detects the hardware, says which model sizes fit, prepares data and tokenizers, trains a GPT-style model with live events, resumable checkpoints and clean out-of-memory handling, generates text, and serves all of it over a local HTTP/WebSocket API.

**Architecture:** One Python package `aiw_engine` in `engine/`, one module per responsibility. The API layer (`api.py`) only wires modules together. Training runs in a background thread and pushes events to a queue that the WebSocket reads. Everything binds to `127.0.0.1`.

**Tech Stack:** Python 3.11+, uv, PyTorch 2.x, `tokenizers` (Hugging Face), NumPy, psutil, FastAPI, uvicorn, pytest, httpx.

**Spec:** `docs/superpowers/specs/2026-12-11-ai-workshop-design.md` (sections 7.1, 7.3, 7.4 steps 1–5, runs). This is plan 1 of 5: engine → desktop shell + launcher → workshop UI → chatbot tracks → installers/updates.

**Deferred to later plans:** downloading larger datasets (e.g. TinyStories) and data cleaning options (plan 3, data step); GPU-memory/CPU caps and storage location settings (plan 2, launcher settings); chat fine-tuning and the open-model track (plan 4).

## Global Constraints

- The engine binds to `127.0.0.1` only, never `0.0.0.0`.
- Works on device kinds `cuda`, `mps` and `cpu`. Missing GPU drivers must never crash the probe.
- Model presets: Tiny ~1M, Small ~10M, Medium ~50M, Large ~125M, XL ~350M parameters.
- Fit status per preset: `fits` / `tight` / `too_big`, with a human-readable reason naming the needed and available memory.
- Out of memory during training: stop cleanly, emit an error event with a suggestion, keep the last checkpoint. Never crash the process.
- Runs survive an app close or crash: checkpoints are saved regularly and can be resumed.
- No data leaves the machine except downloads the user starts.
- All user-facing text is in English.
- Tests run on CPU only and finish in under 2 minutes in total.
- This dev container cannot reach `download.pytorch.org`, so `uv sync` here installs torch from PyPI. Choosing the matching PyTorch build per machine is plan 2's job.

## Review Focus

1. **Out of memory mid-run:** training stops with an `error` event of kind `oom` and a suggestion. The last checkpoint is still loadable, and the server keeps serving. (Task 7)
2. **User text too short, empty or not UTF-8:** a clear `DataError` message saying what's wrong, not a stack trace or an index error in batching. (Task 5)
3. **App closed mid-run:** starting the same run again continues from the last checkpoint step, not from 0. (Task 7)
4. **Disk full or crash during a checkpoint write:** the previous checkpoint stays intact, because writes go to a temp file followed by an atomic rename. (Task 6)
5. **No GPU / broken driver:** `probe()` returns `cpu` and real RAM numbers. It never raises. (Task 1)

---

## File Structure

```
engine/
  pyproject.toml
  src/aiw_engine/
    __init__.py
    __main__.py        # python -m aiw_engine --port N
    hardware.py        # HardwareInfo, probe(), available_memory()
    model.py           # ModelConfig, GPT (forward, num_params, generate)
    sizing.py          # PRESETS, estimate_train_memory(), assess()
    tokenizers.py      # CharTokenizer, BPETokenizer, load_tokenizer()
    data.py            # DataError, load_text(), prepare(), get_batch()
    runs.py            # RunStore, Run (config, metrics, samples, checkpoints)
    train.py           # TrainConfig, Trainer, events
    benchmark.py       # measure_step_time(), estimate_duration()
    api.py             # FastAPI app factory create_app(data_dir)
    assets/tinyshakespeare.txt
  tests/
    test_hardware.py test_model.py test_sizing.py test_tokenizers.py
    test_data.py test_runs.py test_train.py test_benchmark.py test_api.py
```

---

### Task 1: Package scaffold and hardware probe

**Files:**
- Create: `engine/pyproject.toml`, `engine/src/aiw_engine/__init__.py`, `engine/src/aiw_engine/hardware.py`, `.gitignore`
- Test: `engine/tests/test_hardware.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) HardwareInfo(device: Literal["cuda","mps","cpu"], gpu_name: str | None, vram_bytes: int | None, ram_bytes: int, cpu_cores: int, disk_free_bytes: int)` with `to_dict() -> dict`
  - `probe(data_dir: Path) -> HardwareInfo`
  - `available_memory(hw: HardwareInfo) -> int`: memory usable for training: `vram_bytes` for cuda, `int(0.6 * ram_bytes)` for mps (unified memory), `int(0.5 * ram_bytes)` for cpu.

- [ ] **Step 1:** Create `engine/pyproject.toml`: project `aiw-engine`, `requires-python = ">=3.11"`, src layout, dependencies `torch>=2.3`, `numpy`, `psutil`, `tokenizers>=0.19`, `fastapi`, `uvicorn[standard]`; dev group `pytest`, `httpx`. Add `.gitignore` with `.venv/`, `__pycache__/`, `*.pyc`, `node_modules/`, `engine/.pytest_cache/`. Run `cd engine && uv sync`. Expected: completes, `uv run python -c "import torch; print(torch.__version__)"` prints a version.
- [ ] **Step 2: Write failing tests**

```python
def test_probe_returns_sane_values(tmp_path):
    hw = probe(tmp_path)
    assert hw.device in ("cuda", "mps", "cpu")
    assert hw.ram_bytes > 0 and hw.cpu_cores >= 1 and hw.disk_free_bytes > 0
    if hw.device == "cpu":
        assert hw.vram_bytes is None

def test_probe_survives_broken_cuda(tmp_path, monkeypatch):
    def boom(): raise RuntimeError("driver broken")
    monkeypatch.setattr(torch.cuda, "is_available", boom)
    assert probe(tmp_path).device in ("mps", "cpu")

def test_available_memory_rules():
    base = dict(gpu_name=None, ram_bytes=16 * GB, cpu_cores=8, disk_free_bytes=GB)
    assert available_memory(HardwareInfo(device="cuda", vram_bytes=8 * GB, **base)) == 8 * GB
    assert available_memory(HardwareInfo(device="mps", vram_bytes=None, **base)) == int(0.6 * 16 * GB)
    assert available_memory(HardwareInfo(device="cpu", vram_bytes=None, **base)) == 8 * GB
```
(`GB = 1024**3`)

- [ ] **Step 3:** Run `cd engine && uv run pytest tests/test_hardware.py -v`. Expected: FAIL, import error.
- [ ] **Step 4:** Implement `hardware.py`. Wrap each CUDA/MPS check in `try/except Exception` and fall through to the next device kind. Get RAM from `psutil.virtual_memory().total`, cores from `psutil.cpu_count(logical=True)`, disk from `shutil.disk_usage(data_dir)`, and VRAM/name from `torch.cuda.get_device_properties(0)`.
- [ ] **Step 5:** Run the tests. Expected: 3 passed.
- [ ] **Step 6:** Commit: `git add .gitignore engine && git commit -m "feat(engine): scaffold package and hardware probe"`

---

### Task 2: GPT model

**Files:**
- Create: `engine/src/aiw_engine/model.py`
- Test: `engine/tests/test_model.py`

**Interfaces:**
- Produces:
  - `@dataclass ModelConfig(vocab_size: int, n_layer: int, n_head: int, n_embd: int, block_size: int, dropout: float = 0.0)` with `to_dict()` and `from_dict(d)`
  - `class GPT(nn.Module)`: `__init__(cfg: ModelConfig)`, `forward(idx: LongTensor[B,T], targets: LongTensor[B,T] | None = None) -> tuple[Tensor, Tensor | None]` (logits `[B,T,vocab]`, mean cross-entropy loss or None), `num_params() -> int` (all parameters, weight tying counted once), `@torch.no_grad() generate(idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None) -> LongTensor`

- [ ] **Step 1: Write failing tests**

```python
CFG = ModelConfig(vocab_size=50, n_layer=2, n_head=2, n_embd=32, block_size=16)

def test_forward_shapes_and_loss():
    m = GPT(CFG); x = torch.randint(0, 50, (3, 16))
    logits, loss = m(x, x)
    assert logits.shape == (3, 16, 50) and loss.ndim == 0
    assert abs(loss.item() - math.log(50)) < 1.0   # untrained ≈ uniform

def test_generate_extends_and_crops_context():
    m = GPT(CFG); out = m.generate(torch.zeros((1, 1), dtype=torch.long), 40, top_k=5)
    assert out.shape == (1, 41) and out.max() < 50   # longer than block_size works

def test_overfits_tiny_batch():
    torch.manual_seed(0); m = GPT(CFG); x = torch.randint(0, 50, (2, 16))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(150):
        _, loss = m(x, x); opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.5

def test_config_roundtrip():
    assert ModelConfig.from_dict(CFG.to_dict()) == CFG
```

- [ ] **Step 2:** Run `uv run pytest tests/test_model.py -v`. Expected: FAIL, import error.
- [ ] **Step 3:** Implement `model.py`: a pre-LayerNorm decoder-only Transformer with learned positional embeddings, causal self-attention through `F.scaled_dot_product_attention(is_causal=True)`, a GELU MLP at 4×, and the output head tied to the token embedding. `generate` crops the context to `block_size` and applies temperature, then top-k, before `torch.multinomial`. Keep the code readable and commented, because later "Learn" panels show it to the user.
- [ ] **Step 4:** Run the tests. Expected: 4 passed.
- [ ] **Step 5:** Commit: `git commit -am "feat(engine): GPT model"` (add new files first).

---

### Task 3: Size presets and fit assessment

**Files:**
- Create: `engine/src/aiw_engine/sizing.py`
- Test: `engine/tests/test_sizing.py`

**Interfaces:**
- Consumes: `ModelConfig`, `GPT.num_params()` (Task 2); `HardwareInfo`, `available_memory()` (Task 1)
- Produces:
  - `@dataclass(frozen=True) Preset(name: str, n_layer: int, n_head: int, n_embd: int, block_size: int, batch_size: int, blurb: str)` with `model_config(vocab_size: int) -> ModelConfig`
  - `PRESETS: dict[str, Preset]`, with keys exactly `"tiny","small","medium","large","xl"`:

    | key | n_layer | n_head | n_embd | block_size | batch_size | blurb |
    |---|---|---|---|---|---|---|
    | tiny | 4 | 4 | 128 | 128 | 32 | "Learns letters and words; runs on any laptop CPU" |
    | small | 6 | 6 | 384 | 256 | 32 | "Writes text in the style of its data" |
    | medium | 10 | 10 | 640 | 512 | 16 | "Coherent short sentences, simple stories" |
    | large | 12 | 12 | 768 | 1024 | 8 | "GPT-2-small class; basic chatbot after fine-tuning" |
    | xl | 24 | 16 | 1024 | 1024 | 4 | "Best a strong home GPU can do in reasonable time" |

  - `count_params(cfg: ModelConfig) -> int`: analytic, must equal `GPT(cfg).num_params()`
  - `estimate_train_memory(cfg: ModelConfig, batch_size: int) -> int`: bytes
  - `@dataclass(frozen=True) Fit(status: Literal["fits","tight","too_big"], needed_bytes: int, available_bytes: int, reason: str)`
  - `assess(cfg: ModelConfig, hw: HardwareInfo, batch_size: int) -> Fit`

Memory formula (fp32 training with AdamW):
```
params_bytes = count_params(cfg) * 16                       # weights 4 + grads 4 + Adam 8
act_bytes    = batch * block * n_layer * (16 * n_embd + 2 * n_head * block) * 4
logits_bytes = batch * block * vocab_size * 4 * 2
needed = int((params_bytes + act_bytes + logits_bytes) * 1.2) + 300 * MB   # margin + runtime overhead
fits if needed <= 0.8 * available; tight if <= 0.95 * available; else too_big
```
Reason strings: `"needs ~{needed_gb:.1f} GB, you have {avail_gb:.1f} GB"`, used for all three statuses.

- [ ] **Step 1: Write failing tests**

```python
def hw(vram_gb, device="cuda"):
    return HardwareInfo(device=device, gpu_name="x", vram_bytes=vram_gb * GB, ram_bytes=32 * GB, cpu_cores=8, disk_free_bytes=GB)

def test_count_params_matches_model():
    cfg = PRESETS["small"].model_config(vocab_size=65)
    assert count_params(cfg) == GPT(cfg).num_params()

@pytest.mark.parametrize("key,lo,hi", [("tiny", 0.5e6, 2e6), ("small", 8e6, 13e6), ("medium", 40e6, 60e6), ("large", 100e6, 140e6), ("xl", 300e6, 400e6)])
def test_preset_sizes_match_spec(key, lo, hi):
    assert lo <= count_params(PRESETS[key].model_config(vocab_size=8192)) <= hi

def test_assess_tiny_fits_xl_too_big_on_8gb():
    for key, want in [("tiny", "fits"), ("xl", "too_big")]:
        p = PRESETS[key]
        f = assess(p.model_config(8192), hw(8), p.batch_size)
        assert f.status == want and "GB" in f.reason

def test_assess_cpu_uses_half_ram():
    p = PRESETS["tiny"]
    f = assess(p.model_config(65), hw(0, device="cpu"), p.batch_size)
    assert f.available_bytes == 16 * GB
```
(For the CPU case, `hw(0, "cpu")` sets `vram_bytes=0`. `available_memory` ignores VRAM for cpu.)

- [ ] **Step 2:** Run `uv run pytest tests/test_sizing.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `sizing.py` with the table and formula above. `count_params` is analytic and must agree with the model's tied weights.
- [ ] **Step 4:** Run the tests. Expected: all pass. If a preset falls outside its range, adjust only `n_embd`/`n_layer` for that preset and keep the spec's ranges.
- [ ] **Step 5:** Commit: `git commit -m "feat(engine): model size presets and fit assessment"`

---

### Task 4: Tokenizers

**Files:**
- Create: `engine/src/aiw_engine/tokenizers.py`
- Test: `engine/tests/test_tokenizers.py`

**Interfaces:**
- Produces, through a common protocol `Tokenizer` with `kind: str`, `vocab_size: int`, `encode(text: str) -> list[int]`, `decode(ids: list[int]) -> str`, `save(path: Path) -> None`, `tokens(text: str) -> list[str]` (the text pieces, for showing the split in the UI):
  - `CharTokenizer.train(text: str) -> CharTokenizer` (classmethod), `kind = "char"`
  - `BPETokenizer.train(text: str, vocab_size: int) -> BPETokenizer` (classmethod), `kind = "bpe"`, byte-level BPE built with the `tokenizers` library
  - `load_tokenizer(path: Path) -> Tokenizer`: reads the `kind` field stored in the file

- [ ] **Step 1: Write failing tests**

```python
TEXT = "To be, or not to be, that is the question.\n" * 50

@pytest.mark.parametrize("make", [lambda: CharTokenizer.train(TEXT), lambda: BPETokenizer.train(TEXT, vocab_size=300)])
def test_roundtrip_and_save_load(make, tmp_path):
    tok = make()
    assert tok.decode(tok.encode(TEXT)) == TEXT
    tok.save(tmp_path / "tok.json")
    tok2 = load_tokenizer(tmp_path / "tok.json")
    assert tok2.kind == tok.kind and tok2.encode("to be") == tok.encode("to be")

def test_bpe_compresses_better_than_char():
    assert len(BPETokenizer.train(TEXT, 300).encode(TEXT)) < len(CharTokenizer.train(TEXT).encode(TEXT)) / 2

def test_char_unknown_character_does_not_crash():
    tok = CharTokenizer.train("abc")
    assert tok.decode(tok.encode("abz")).startswith("ab")

def test_tokens_shows_pieces():
    assert "".join(CharTokenizer.train(TEXT).tokens("to be")) == "to be"
```

- [ ] **Step 2:** Run `uv run pytest tests/test_tokenizers.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. For characters it hasn't seen, `CharTokenizer` maps them to a reserved id 0 (`"�"`). BPE uses `ByteLevel` pre-tokenizer and decoder, so any text round-trips.
- [ ] **Step 4:** Run the tests. Expected: all pass.
- [ ] **Step 5:** Commit: `git commit -m "feat(engine): char and BPE tokenizers"`

---

### Task 5: Data loading and batching

**Files:**
- Create: `engine/src/aiw_engine/data.py`, `engine/src/aiw_engine/assets/tinyshakespeare.txt`
- Test: `engine/tests/test_data.py`

**Interfaces:**
- Consumes: `Tokenizer` (Task 4)
- Produces:
  - `class DataError(Exception)`: its message is user-facing English
  - `BUILTIN_DATASETS: dict[str, Path]` = `{"shakespeare": <assets>/tinyshakespeare.txt}`
  - `load_text(source: str) -> str`: `source` is a builtin key or a path to a `.txt` file or a folder of `.txt` files
  - `prepare(text: str, tok: Tokenizer, block_size: int, val_fraction: float = 0.1) -> tuple[np.ndarray, np.ndarray]`: train and val token arrays, dtype `uint32`
  - `get_batch(ids: np.ndarray, block_size: int, batch_size: int, device: str) -> tuple[Tensor, Tensor]`: x and y = x shifted by one

- [ ] **Step 1:** Download the dataset: `curl -sSfL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o engine/src/aiw_engine/assets/tinyshakespeare.txt` (public domain, about 1.1 MB). Make sure the package data is included in `pyproject.toml`.
- [ ] **Step 2: Write failing tests**

```python
def test_builtin_shakespeare_loads():
    assert "ROMEO" in load_text("shakespeare")

def test_folder_of_txt_files_is_joined(tmp_path):
    (tmp_path / "a.txt").write_text("hello "); (tmp_path / "b.txt").write_text("world")
    assert "hello" in load_text(str(tmp_path)) and "world" in load_text(str(tmp_path))

@pytest.mark.parametrize("content,needle", [(b"", "empty"), (b"\xff\xfe\x00bad", "UTF-8")])
def test_bad_files_give_clear_error(tmp_path, content, needle):
    p = tmp_path / "x.txt"; p.write_bytes(content)
    with pytest.raises(DataError, match=needle): load_text(str(p))

def test_missing_source_gives_clear_error():
    with pytest.raises(DataError, match="not found"): load_text("/nope/missing.txt")

def test_text_too_short_for_block_size():
    tok = CharTokenizer.train("abc")
    with pytest.raises(DataError, match="too short"): prepare("abc" * 10, tok, block_size=128)

def test_prepare_and_batch_shapes():
    text = load_text("shakespeare"); tok = CharTokenizer.train(text)
    train, val = prepare(text, tok, block_size=64)
    assert len(val) == pytest.approx(0.1 * (len(train) + len(val)), rel=0.01)
    x, y = get_batch(train, 64, 4, "cpu")
    assert x.shape == (4, 64) and torch.equal(x[:, 1:], y[:, :-1])
```

- [ ] **Step 3:** Run `uv run pytest tests/test_data.py -v`. Expected: FAIL.
- [ ] **Step 4:** Implement. The error messages must contain the words the tests match ("empty", "UTF-8", "not found", "too short") and say what to do. The "too short" check requires both the train and the val split to have more than `block_size + 1` tokens.
- [ ] **Step 5:** Run the tests. Expected: all pass.
- [ ] **Step 6:** Commit: `git commit -m "feat(engine): data loading, validation and batching"`

---

### Task 6: Run store

**Files:**
- Create: `engine/src/aiw_engine/runs.py`
- Test: `engine/tests/test_runs.py`

**Interfaces:**
- Produces:
  - `class RunStore(root: Path)`: `create(name: str, settings: dict) -> Run`, `get(run_id: str) -> Run` (raises `KeyError`), `list() -> list[Run]` (newest first)
  - `class Run`: attributes `id: str`, `dir: Path`, `name: str`, `settings: dict`, `created_at: str` (ISO). Methods:
    - `append_metric(rec: dict) -> None`, `metrics() -> list[dict]` (JSON lines in `metrics.jsonl`)
    - `append_sample(rec: dict) -> None`, `samples() -> list[dict]` (`samples.jsonl`)
    - `save_checkpoint(state: dict) -> None`, which writes `checkpoint.pt.tmp` with `torch.save`, then `os.replace` to `checkpoint.pt`
    - `load_checkpoint() -> dict | None`
    - `set_status(status: str) -> None` / `status -> str`, stored in `run.json`. Values: `"created","running","paused","finished","error"`
  - On-disk layout per run: `<root>/<id>/run.json`, `metrics.jsonl`, `samples.jsonl`, `checkpoint.pt`, `tokenizer.json`

- [ ] **Step 1: Write failing tests**

```python
def test_create_get_list(tmp_path):
    s = RunStore(tmp_path); a = s.create("a", {"preset": "tiny"}); b = s.create("b", {})
    assert s.get(a.id).settings == {"preset": "tiny"} and [r.id for r in s.list()] == [b.id, a.id]

def test_metrics_and_samples_persist(tmp_path):
    r = RunStore(tmp_path).create("a", {}); r.append_metric({"step": 1, "loss": 2.0})
    assert RunStore(tmp_path).get(r.id).metrics() == [{"step": 1, "loss": 2.0}]

def test_failed_checkpoint_write_keeps_previous(tmp_path, monkeypatch):
    r = RunStore(tmp_path).create("a", {}); r.save_checkpoint({"step": 1})
    def boom(*a, **k): raise OSError("No space left on device")
    monkeypatch.setattr(torch, "save", boom)
    with pytest.raises(OSError): r.save_checkpoint({"step": 2})
    assert r.load_checkpoint()["step"] == 1

def test_status_roundtrip(tmp_path):
    r = RunStore(tmp_path).create("a", {}); r.set_status("paused")
    assert RunStore(tmp_path).get(r.id).status == "paused"
```

- [ ] **Step 2:** Run `uv run pytest tests/test_runs.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. The id is `YYYYMMDD-HHMMSS-<6 hex chars>`, so ids sort by time. Remove a leftover `.tmp` file when a write fails. `load_checkpoint` uses `torch.load(..., weights_only=False)`, because only the app's own files are loaded.
- [ ] **Step 4:** Run the tests. Expected: all pass.
- [ ] **Step 5:** Commit: `git commit -m "feat(engine): run store with atomic checkpoints"`

---

### Task 7: Trainer

**Files:**
- Create: `engine/src/aiw_engine/train.py`
- Test: `engine/tests/test_train.py`

**Interfaces:**
- Consumes: `GPT`, `ModelConfig` (2); `Tokenizer`, `load_tokenizer` (4); `get_batch` (5); `Run` (6)
- Produces:
  - `@dataclass TrainConfig(max_steps: int, batch_size: int, learning_rate: float = 3e-4, eval_every: int = 100, eval_batches: int = 10, sample_every: int = 200, sample_tokens: int = 200, checkpoint_every: int = 200, warmup_steps: int = 100, seed: int = 1337)` with `to_dict()`/`from_dict()`
  - `class Trainer(run: Run, model_cfg: ModelConfig, train_cfg: TrainConfig, tok: Tokenizer, train_ids: np.ndarray, val_ids: np.ndarray, device: str)`:
    - `run_loop(emit: Callable[[dict], None], should_stop: Callable[[], bool]) -> None`: blocking. Resumes from `run.load_checkpoint()` when one exists. Saves a checkpoint when stopped and when finished.
  - Events passed to `emit` (exact `type` values):
    - `{"type":"step","step":int,"loss":float,"lr":float,"tokens_per_sec":float,"memory_bytes":int|None}` every 10 steps
    - `{"type":"eval","step":int,"train_loss":float,"val_loss":float}`, also appended with `run.append_metric`
    - `{"type":"sample","step":int,"text":str}`, also appended with `run.append_sample`
    - `{"type":"checkpoint","step":int}`
    - `{"type":"stopped","step":int}` → status `paused`; `{"type":"finished","step":int}` → status `finished`
    - `{"type":"error","kind":"oom"|"other","message":str,"suggestion":str}` → status `error`
  - Checkpoint dict keys: `"model"`, `"optimizer"`, `"step"`, `"model_cfg"`, `"train_cfg"`

LR schedule: linear warmup to `learning_rate` over `warmup_steps`, then cosine decay to `0.1 × learning_rate` at `max_steps`. Use AdamW (`betas=(0.9, 0.95)`, `weight_decay=0.1`) and gradient clipping at 1.0. On cuda, autocast with bf16 if supported, otherwise fp16 with GradScaler.

- [ ] **Step 1: Write failing tests** (shared fixture: tiny `ModelConfig(vocab, 2, 2, 32, 32)`, char tokenizer, the first 50k characters of Shakespeare, `device="cpu"`)

```python
def test_loss_goes_down_and_events_emitted(setup):
    events = []; t = make_trainer(setup, TrainConfig(max_steps=200, batch_size=16, learning_rate=3e-3, eval_every=100, sample_every=100, checkpoint_every=100, warmup_steps=10))
    t.run_loop(events.append, lambda: False)
    evals = [e for e in events if e["type"] == "eval"]
    assert evals[-1]["val_loss"] < evals[0]["val_loss"] - 0.3
    assert {"step", "eval", "sample", "checkpoint", "finished"} <= {e["type"] for e in events}
    assert setup.run.status == "finished"

def test_stop_then_resume_continues_from_checkpoint(setup):
    cfg = TrainConfig(max_steps=100, batch_size=8, checkpoint_every=1000, eval_every=1000, sample_every=1000)
    ev1 = []; make_trainer(setup, cfg).run_loop(ev1.append, lambda: len([e for e in ev1 if e["type"] == "step"]) >= 3)
    stopped = next(e for e in ev1 if e["type"] == "stopped")
    assert setup.run.status == "paused" and stopped["step"] >= 30
    ev2 = []; make_trainer(setup, cfg).run_loop(ev2.append, lambda: False)
    assert next(e for e in ev2 if e["type"] == "step")["step"] > stopped["step"]

def test_oom_is_reported_cleanly(setup, monkeypatch):
    t = make_trainer(setup, TrainConfig(max_steps=50, batch_size=8))
    t.run.save_checkpoint({"step": 0, "marker": True})
    def oom(*a, **k): raise torch.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(t.model, "forward", oom)
    events = []; t.run_loop(events.append, lambda: False)   # must not raise
    err = events[-1]
    assert err["type"] == "error" and err["kind"] == "oom" and "smaller" in err["suggestion"]
    assert setup.run.status == "error" and setup.run.load_checkpoint() is not None
```

- [ ] **Step 2:** Run `uv run pytest tests/test_train.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `Trainer`. Catch `torch.OutOfMemoryError` and emit the `oom` event with suggestion `"Try a smaller batch size or a smaller model size."`. Free the CUDA cache, and don't overwrite the last good checkpoint. Any other exception emits `kind:"other"` with `str(exc)`. Check `should_stop()` once per step.
- [ ] **Step 4:** Run the tests. Expected: all pass, in under 60 seconds.
- [ ] **Step 5:** Commit: `git commit -m "feat(engine): trainer with events, resume and OOM handling"`

---

### Task 8: Speed benchmark and time estimate

**Files:**
- Create: `engine/src/aiw_engine/benchmark.py`
- Test: `engine/tests/test_benchmark.py`

**Interfaces:**
- Consumes: `GPT`, `ModelConfig`; `HardwareInfo`; `assess` / `Fit`
- Produces:
  - `measure_step_time(cfg: ModelConfig, batch_size: int, device: str, steps: int = 3) -> float`: seconds per training step, measured on random tokens after 1 warmup step. Raises nothing for OOM: returns `math.inf`.
  - `suggested_steps(cfg: ModelConfig, batch_size: int) -> int`: steps for "a decent result" = `clamp(20 * count_params(cfg) // (batch_size * cfg.block_size), 500, 20000)`. The spec says "decent result", so this "20 tokens per parameter" rule is the builder's call, recorded here.
  - `estimate_duration(cfg: ModelConfig, batch_size: int, device: str) -> dict` → `{"seconds_per_step": float, "steps": int, "total_seconds": float}`, where `steps = suggested_steps(cfg, batch_size)`

- [ ] **Step 1: Write failing tests**

```python
def test_measure_step_time_positive_and_finite():
    t = measure_step_time(ModelConfig(65, 2, 2, 32, 32), batch_size=4, device="cpu")
    assert 0 < t < 5

def test_oom_returns_inf(monkeypatch):
    monkeypatch.setattr(GPT, "forward", lambda *a, **k: (_ for _ in ()).throw(torch.OutOfMemoryError("oom")))
    assert measure_step_time(ModelConfig(65, 2, 2, 32, 32), 4, "cpu") == math.inf

def test_estimate_duration_combines():
    d = estimate_duration(ModelConfig(65, 2, 2, 32, 32), 4, "cpu")
    assert d["total_seconds"] == pytest.approx(d["seconds_per_step"] * d["steps"])
    assert 500 <= d["steps"] <= 20000
```

- [ ] **Step 2:** Run `uv run pytest tests/test_benchmark.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Call `torch.cuda.synchronize()` / `torch.mps.synchronize()` before reading the timer on GPU devices.
- [ ] **Step 4:** Run the tests. Expected: all pass.
- [ ] **Step 5:** Commit: `git commit -m "feat(engine): speed benchmark and duration estimate"`

---

### Task 9: Local API server

**Files:**
- Create: `engine/src/aiw_engine/api.py`, `engine/src/aiw_engine/__main__.py`
- Test: `engine/tests/test_api.py`

**Interfaces:**
- Consumes: everything above.
- Produces `create_app(data_dir: Path) -> FastAPI` with these routes (JSON in, JSON out):

| Method & path | Body | Response |
|---|---|---|
| `GET /health` | – | `{"status":"ok","version":str}` |
| `GET /hardware` | – | `HardwareInfo.to_dict()` |
| `GET /presets?vocab_size=int` | – | `[{"key","params","blurb","fit":{"status","needed_bytes","available_bytes","reason"}}]` |
| `POST /presets/{key}/benchmark?vocab_size=int` | – | `estimate_duration(...)` |
| `GET /datasets` | – | `[{"key","size_bytes"}]` for the builtins |
| `POST /tokenizer/preview` | `{"source","kind":"char"\|"bpe","vocab_size"?:int,"text":str}` | `{"tokens":[str],"ids":[int],"vocab_size":int}` |
| `POST /runs` | `{"name","source","tokenizer":{"kind","vocab_size"?},"preset"?:str,"model"?:{n_layer,n_head,n_embd,block_size},"train":{TrainConfig fields}}` | run summary `{"id","name","status","settings","created_at"}` |
| `GET /runs` | – | `[run summary]` |
| `GET /runs/{id}` | – | run summary + `"metrics"`, `"samples"` |
| `POST /runs/{id}/start` | – | `{"status":"running"}`; 409 if a run is already training |
| `POST /runs/{id}/stop` | – | `{"status":"stopping"}` |
| `POST /runs/{id}/generate` | `{"prompt":str,"max_new_tokens":int,"temperature":float,"top_k":int\|null}` | `{"text":str}`, from the last checkpoint |
| `WS /runs/{id}/events` | – | streams trainer event dicts as JSON |

  - Errors: `DataError` → 400 `{"error": message}`; unknown run → 404; `POST /runs` with a preset whose fit is `too_big` → 400 whose message contains the fit reason.
  - `POST /runs` loads the text, trains the tokenizer, saves it to `run.dir/tokenizer.json`, runs `prepare` (so data errors appear at creation, not at start), and stores the settings.
  - Only one training run at a time (one background thread). Events go from a thread-safe queue to the WebSocket subscribers.
  - `__main__.py`: `python -m aiw_engine --port 8765 --data-dir <path>` runs uvicorn on host `127.0.0.1`. Default data dir: `platformdirs`-style user data dir; add `platformdirs` to the dependencies.

- [ ] **Step 1: Write failing tests** (FastAPI `TestClient`, `tmp_path` data dir)

```python
def test_health_hardware_presets(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/hardware").json()["device"] in ("cuda", "mps", "cpu")
    keys = [p["key"] for p in client.get("/presets?vocab_size=65").json()]
    assert keys == ["tiny", "small", "medium", "large", "xl"]

def test_tokenizer_preview(client):
    r = client.post("/tokenizer/preview", json={"source": "shakespeare", "kind": "char", "text": "to be"}).json()
    assert "".join(r["tokens"]) == "to be"

def test_create_with_bad_source_is_400(client):
    r = client.post("/runs", json=run_body(source="/nope.txt"))
    assert r.status_code == 400 and "not found" in r.json()["error"]

def test_train_stream_and_generate(client):
    rid = client.post("/runs", json=run_body(model={"n_layer": 2, "n_head": 2, "n_embd": 32, "block_size": 32}, train={"max_steps": 40, "batch_size": 8, "eval_every": 20, "sample_every": 20, "checkpoint_every": 20})).json()["id"]
    with client.websocket_connect(f"/runs/{rid}/events") as ws:
        assert client.post(f"/runs/{rid}/start").status_code == 200
        types = []
        while "finished" not in types: types.append(ws.receive_json()["type"])
    out = client.post(f"/runs/{rid}/generate", json={"prompt": "ROMEO:", "max_new_tokens": 20, "temperature": 1.0, "top_k": 10}).json()
    assert out["text"].startswith("ROMEO:") and len(out["text"]) > len("ROMEO:")

def test_second_concurrent_start_is_409(client): ...
    # two runs with max_steps=5000; start the first, starting the second returns 409; stop the first.

def test_server_binds_localhost_only():
    assert main.build_uvicorn_config(port=1, data_dir=Path(".")).host == "127.0.0.1"
```
(`run_body(**overrides)` is a test helper with defaults `name="t"`, `source="shakespeare"`, `tokenizer={"kind":"char"}`, `preset="tiny"`, `train={"max_steps": 10, "batch_size": 4}`. `main.build_uvicorn_config(port, data_dir) -> uvicorn.Config` lives in `__main__.py`.)

- [ ] **Step 2:** Run `uv run pytest tests/test_api.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `api.py` and `__main__.py` according to the table.
- [ ] **Step 4:** Run the whole suite: `uv run pytest -v`. Expected: all pass, in under 2 minutes in total.
- [ ] **Step 5:** Smoke test: `uv run python -m aiw_engine --port 8765 --data-dir /tmp/aiw &` then `curl -s 127.0.0.1:8765/health`. Expected: `{"status":"ok",...}`. Stop the server.
- [ ] **Step 6:** Commit: `git commit -m "feat(engine): local HTTP/WebSocket API"` and push.
