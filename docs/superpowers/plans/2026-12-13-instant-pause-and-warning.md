# Instant pause and warning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Pause acts at once (drops unfinished work), GPU memory is released after a job, and a close-other-programs warning shows before training.
**Spec:** docs/superpowers/specs/2026-12-13-instant-pause-and-warning-design.md

## Global Constraints
- Warning copy exactly as in the spec. Big model threshold: params >= 100_000_000.
- Resume after pause must continue from the last finished step.

## Review Focus
- Pause pressed during the very first loss check (step 0) → paused at step 0, resumable.
- Pause during a sample on an open model (generate is called one token at a time).
- Model left in eval mode after an aborted loss check/sample.
- Errors (OOM/diverged) still reported, not swallowed by the pause path.
- Fine-tuning form for a run whose params are unknown (null) → normal warning.

### Task 1: Engine — immediate pause
**Files:** Modify `engine/src/aiw_engine/train.py`; Test `engine/tests/test_train.py`
- [ ] Tests: `test_pause_mid_step_drops_the_unfinished_step` (stop set during the 3rd training forward → stopped step == 2, checkpoint step == 2); `test_pause_during_loss_check_stops_it_at_once` (eval_batches=50, stop after 3 batch fetches → < 10 fetches, no eval event, stopped step 0, status paused); `test_pause_during_sample_stops_it_at_once` (sample_tokens=500, stop after 3 generate calls → no sample event, status paused).
- [ ] Implement: private `_Paused` exception raised by `self._check_stop()`; run_loop catches it → checkpoint, "paused", `stopped` event. `_sample` generates one token per `generate(idx, 1, ...)` call. Model is put back in train mode via try/finally.
- [ ] `cd engine && uv run pytest -q` → all pass. Commit.

### Task 2: Engine — release GPU memory after a job
**Files:** Modify `engine/src/aiw_engine/api.py`; Test `engine/tests/test_api.py`
- [ ] Test `test_manager_lets_go_of_the_trainer_and_frees_memory_after_a_job`: fake trainer, weakref dead after join, `release_device_memory` called once.
- [ ] Implement `release_device_memory()` (gc.collect + cuda/mps empty_cache) and the manager's work() dropping its trainer reference. Suite green. Commit.

### Task 3: App — warning
**Files:** Create `app/src/renderer/workshop/CloseAppsWarning.tsx`; Modify `TrainingStep.tsx`, `FinetuneStep.tsx`; Test `app/tests/unit/warning.test.ts`
- [ ] Tests: normal text for 10M and null params; big text + `error-text` class for 100M; `isBigModel` boundary 99_999_999/100_000_000.
- [ ] Implement `isBigModel(params: number | null): boolean` and `CloseAppsWarning({ params })`; render above the actions in StartForm (params = model.params) and FinetuneForm (new prop `params: number | null`; own track: run row `params`, open track: `chosen.params`). Unit + typecheck green. Commit.
