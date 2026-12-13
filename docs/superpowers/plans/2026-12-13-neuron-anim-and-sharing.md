# Neuron animation and sharing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Decorative neuron animation while training; export/import `.aiw` files; export to a Hugging Face folder.
**Spec:** docs/superpowers/specs/2026-12-13-neuron-anim-and-sharing-design.md

## Global Constraints
- Error copy exactly as in the spec. Imported checkpoints are loaded with `weights_only=True` and re-saved by the engine.
- Never `extractall`: only the six known names are read from an `.aiw` zip.
- Exported model.pt has no "optimizer" key.

## Review Focus
- A crafted `.aiw` whose model.pt holds a pickle payload → refused, nothing written.
- Importing the same file twice → two separate runs.
- Export while the run trains → 409; run without checkpoint → 400.
- HF export into a folder that is not empty → refused, nothing overwritten.
- HF export of a chat (fine-tuned own) model and of a char-tokenizer model → loads in transformers with matching logits/encoding.

### Task 1: Engine — `.aiw` export and import
**Files:** Create `engine/src/aiw_engine/share.py`; Modify `api.py`; Test `engine/tests/test_share.py`
- Produces: `export_aiw(run: Run, path: Path) -> None`, `import_aiw(store: RunStore, path: Path) -> Run`, `ShareError(message)`; endpoints `POST /runs/{id}/export {path}` and `POST /runs/import {path}` → run summary plus `needs_model: {key, name} | null`.
- Tests: round trip (name, settings, metrics, samples, generate works, status finished, no optimizer key); bad zip → ShareError text; newer version → text; pickle payload refused; double import → two ids; export while training → 409.

### Task 2: Engine — Hugging Face export
**Files:** Create `engine/src/aiw_engine/hf_export.py`; Modify `api.py`; Test `engine/tests/test_hf_export.py`
- Produces: `export_hf(run: Run, folder: Path, data_dir: Path) -> None`; endpoint `POST /runs/{id}/export-hf {path}`.
- Tests: GPT + BPE and GPT + char → `AutoModelForCausalLM`/`AutoTokenizer` from the folder give logits within 1e-4 of ours and the same token ids; open fine-tune (tiny open model fixture) → loads and matches; non-empty folder refused.

### Task 3: App — share buttons
**Files:** Modify `src/main/index.ts`, `src/main/*handlers*`, `src/preload/index.ts`, shared types, `RunsView.tsx`; Test e2e `tests/e2e/share.spec.ts`
- IPC `chooseSavePath(defaultName)`, `chooseModelFile()`, reuse `chooseFolder` for HF; test hooks for paths.
- Runs view: Export / Export for Hugging Face per eligible row; Import at the top; messages for success, errors and `needs_model`.
- e2e: train tiny → export → import → list has two runs, imported one generates text; HF export writes config.json.

### Task 4: App — neuron animation
**Files:** Create `src/renderer/workshop/NeuronAnim.tsx`; Modify `LiveRun.tsx`, `styles.css`; Test `tests/unit/neuron.test.ts`, e2e check in training spec.
- `NeuronAnim({ state: 'running' | 'paused' | 'finished', fast: boolean })`; `isLearning(evals) -> boolean` (newest val < previous).
- Tests: aria-hidden, classes per state, faster duration when fast, isLearning cases; e2e: visible while training, paused class after Pause.
