# AI Workshop: Design

Date: 2026-12-11
Status: approved 2026-12-11

## 1. Intent and why

A desktop application that teaches someone how an AI language model is made by letting them build one, step by step, on their own computer.

The user's own reasons, in their words:
- **Mainly for learning.** Building an LLM "seems really complicated". The app should take that away by guiding through the process.
- **Out of interest, how far they can take it.** They want to push model size and training as far as their hardware allows.
- **To make their own small chatbot.**

The app has to **know its environment by itself**: detect the hardware and work out which model sizes it can realistically train.

The user asked for a **desktop application with a proper launcher**, not a script or a browser tab.

## 2. Goals

1. A guided path that goes from raw text to a chatbot you can talk to. Each step explains what happens and why, in plain language.
2. Real training: models are actually trained on the user's machine, not simulated.
3. Hardware awareness: the app detects GPU type, VRAM, RAM, CPU and disk, then shows for each model size whether it fits and an estimated training time.
4. Experimentation: knobs are exposed (size, context length, training time, data), runs are saved, and runs can be compared side by side.
5. The final product of the path is a chatbot the user trained, which they can chat with inside the app.
6. A proper launcher: install, first-run setup, hardware check, updates and start, like a game launcher.

## 3. Non-goals

- Competing with ChatGPT/Claude. Small home-trained models are limited, and the app says so honestly.
- Cloud training, accounts, or any online service of our own.
- Image, audio or other model types. Text language models only.
- Multi-GPU or multi-machine training.

## 4. Anti-goals (would be a failure even if it technically works)

- **A black box.** A "make AI" button that does everything without the user understanding the steps. Every step must show and explain what it does.
- **Crashing or freezing the PC.** Offering a size that runs out of memory, or a training run that makes the machine unusable without warning.
- **Lying about results.** Hiding that a small model produces nonsense at first. Seeing that is part of the learning.
- **Hidden costs or data leaving the machine** without the user knowing.

## 5. Constraints

- Platforms: Windows, macOS (Apple Silicon) and Linux, all treated equally.
- Hardware ranges from a laptop CPU to an NVIDIA gaming GPU. The app must be useful at both ends.
- PyTorch with GPU support is several GB. Bundling every variant into one installer is not practical.
- Building and signing macOS installers requires a Mac. Windows installers are best built on Windows (or in CI).

## 6. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| 1 | Local Python app with a browser UI | Easiest to build, runs anywhere incl. Colab; but not a real desktop app, and needs Python installed |
| 2 | Python app with Gradio UI | Fastest to build; looks like a form/demo, poor fit for a guided course |
| **3** | **Installable desktop app with launcher** | **Feels like real software, no Python setup for the user; more packaging work and large download** |

**The user picked 3.** It feels like real software, needs no setup knowledge, and the launcher is a natural home for the "know your environment" feature.

## 7. Design

### 7.1 Architecture (builder's call, see section 9)

```
┌──────────────────────────────────────────────┐
│ Desktop shell (Electron + React + TypeScript) │
│  ├─ Launcher window                          │
│  └─ Workshop window (guided path, charts)    │
└───────────────┬──────────────────────────────┘
                │ local HTTP + WebSocket (127.0.0.1 only)
┌───────────────▼──────────────────────────────┐
│ Engine (Python, FastAPI, PyTorch)            │
│  hardware probe · data · tokenizer · model · │
│  training · generation · fine-tuning · runs  │
└──────────────────────────────────────────────┘
```

- The **shell** is small and installs normally (`.exe` / `.dmg` / `.AppImage`).
- The **engine** runs as a separate local process. The launcher sets up its Python environment on first start, using `uv` (a fast Python installer that is shipped with the app). It downloads **only the PyTorch build that matches the detected hardware**: CUDA for NVIDIA, MPS for Apple Silicon, CPU otherwise. This is how the large download problem is solved, and the app "knows its environment" from the very first start.
- The engine talks only to `127.0.0.1`. Nothing is reachable from outside.

### 7.2 The launcher

What the user sees when opening the app:

```
┌─ AI Workshop ───────────────────────────────┐
│                                             │
│   Your machine                              │
│   GPU:  NVIDIA RTX 3060 · 12 GB VRAM   ✔    │
│   RAM:  32 GB      CPU: 12 cores            │
│   Disk: 180 GB free                         │
│                                             │
│   You can train up to:  ~350M parameters    │
│   Engine: ready (PyTorch 2.x, CUDA)         │
│                                             │
│   [ ▶  Start Workshop ]                     │
│                                             │
│   Updates · Settings · Re-check hardware    │
└─────────────────────────────────────────────┘
```

Responsibilities:
1. **First-run setup:** detect hardware → explain what was found → download and install the matching engine with a progress bar. If it fails, show a clear error with a retry button.
2. **Hardware check** on every start (fast), plus a manual "re-check" after a GPU or driver change.
3. **Capability summary:** "you can train up to X".
4. **Updates:** check for new versions of the app and the engine, and install them when the user agrees.
5. **Settings:** where models and datasets are stored (they can be many GB), and a cap on how much GPU memory and CPU the app may use.
6. **Start:** launch the engine, wait until it is healthy, open the Workshop window.

### 7.3 Hardware awareness ("what size can I train?")

Two layers:
1. **Estimate (instant):** from the VRAM (or RAM for CPU/Apple), compute the memory needed per model size: weights + gradients + optimizer state + activations for the chosen context length and batch size, with a safety margin. Result per size: *fits / tight / too big*.
2. **Measurement (about 30 seconds, optional):** run a few real training steps of each candidate size to measure speed on this machine. That gives an honest time estimate ("about 25 min for a decent result").

Model size presets (exact numbers are the builder's call):

| Preset | ~Parameters | What to expect |
|---|---|---|
| Tiny | ~1M | Learns letters and words; runs on any laptop CPU |
| Small | ~10M | Writes text in the style of its data (e.g. Shakespeare) |
| Medium | ~50M | Coherent short sentences, simple stories |
| Large | ~125M | GPT-2-small class; readable paragraphs; basic chatbot after fine-tuning |
| XL | ~350M | Best a strong home GPU can do in a reasonable time |

Presets that don't fit are shown greyed out with the reason ("needs ~14 GB VRAM, you have 8 GB"). Custom sizes are allowed in an "advanced" panel and go through the same check.

During training, the app watches memory. On an out-of-memory error it stops cleanly, explains why, and suggests a smaller batch or model. It never just crashes.

### 7.4 The guided path (Workshop window)

A left sidebar with the steps; each step has **Learn** (short explanation with a diagram) and **Do** (the actual action):

1. **Data:** pick a built-in dataset (a small public-domain set ships with the app, e.g. Shakespeare), download a larger one (e.g. TinyStories), or use your own text files. Shows size, a preview, and cleaning options.
2. **Tokenizer:** character-level (simple, explains the idea) or BPE trained on your data (shows how text gets split into tokens, live).
3. **Model:** choose a size preset (with the hardware check from 7.3); shows layers, heads, embedding size and parameter count, with a diagram of a Transformer block.
4. **Training:** start, pause, resume and stop. Live loss chart, sample text generated every N steps ("watch it learn"), time remaining, GPU/memory usage. Checkpoints are saved regularly, so a run survives a closed app or a crash.
5. **Generate:** prompt the model; temperature and top-k sliders, with an explanation of what they do.
6. **Chat fine-tuning:** fine-tune the trained model on a conversation dataset so it answers in turns. Explains the difference between pretraining and fine-tuning.
7. **Chat:** a chat window with your own model.

**Runs:** every training run is saved with its settings, loss curve and sample outputs. A **Compare** view puts two or more runs side by side, which is the "how far can I take this" tool.

## 8. Decisions made with the user

- Purpose: learning first, then exploring limits, then your own small chatbot.
- Desktop application with a proper launcher (approach 3).
- The app detects its own environment and decides which sizes it can train.

## 9. Builder's calls (proposed, open to correction)

- Electron + React + TypeScript for the shell (Tauri would be smaller, but the PyTorch download dwarfs the shell anyway, and Electron is simpler to build and debug).
- Python engine: FastAPI + WebSocket for live updates, PyTorch for training, a GPT-style decoder-only Transformer written in the app (readable, so the "Learn" panels can show the real code).
- `uv` for managing the engine's Python environment.
- Storage: one app data folder (changeable in settings) holding the engine, datasets, models and runs.
- Installers via `electron-builder`, built for each OS in GitHub Actions.
- Exact preset sizes, default hyperparameters and which conversation dataset is used for chat fine-tuning.

- App interface language: English.
- Updates are distributed via GitHub Releases.

## 10. Answered by the user

1. **Both chatbot tracks.** Main path: build and train a model from scratch (section 7.4). Second track: download a small open model (~135M–500M, sized by the hardware check) and fine-tune it into a chatbot, with an explanation of how this differs from building it yourself. Both end in the same Chat step, so the two bots can be compared.
2. **All operating systems equally:** Windows, macOS and Linux are all first-class targets. Installers for all three are built in GitHub Actions. This session can only run and test on Linux, so Windows and macOS builds get tested by the user.
3. **The code lives in a new GitHub repository**, `ai-workshop`.

## 11. Later (asked for by the user, not yet planned)

1. **A new look in the style of OpenCode's website** (opencode.ai), which the user likes. It replaces the current ink-blue and amber palette and IBM Plex Sans in both windows. What the style means here:
   - a near-black background with white and grey text;
   - a monospaced font for headings and navigation;
   - navigation written as `[1] Docs`, and as `[ ]` / `[-]` checkbox marks for the current item;
   - small grey section labels;
   - square white buttons with black text, no rounded corners;
   - flat dark cards with little decoration.

   Only the style is taken: not OpenCode's logo, name or artwork. This comes after plan 5 (installers and updates).
