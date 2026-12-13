# Instant pause and close-other-programs warning

## Intent
Users train models on their own graphics card. They asked for (1) a warning to close other
programs before training, especially for big models, and (2) a Pause that acts at once,
"almost like a kill switch".

## Approaches
- Pause: (a) check the stop flag inside every phase (step parts, each loss-check batch, each
  sample token), drop unfinished work, save the last finished step, then pause — chosen;
  (b) same but skip the checkpoint save: fully instant but loses progress since the last
  automatic save — rejected; (c) kill the trainer thread/process: unsafe, can corrupt files — rejected.
- Warning: one note above the start buttons, stronger for big models — chosen by the user.

## Design
- Engine `Trainer.run_loop`: the stop flag is checked before the forward pass, before the
  backward pass, before the optimizer update, after every loss-check batch and after every
  sample token. When set, the unfinished step/loss check/sample is dropped (no event for it),
  the last finished step is checkpointed, status becomes "paused", a `stopped` event is sent.
  Resume works as before.
- Engine `TrainingManager`: after a job ends, it drops its reference to the trainer and gives
  cached GPU memory back (`torch.cuda.empty_cache`, or MPS's equivalent).
- App: above "Start training" and "Start fine-tuning", this note:
  "Close other programs before you start, especially games, video apps and browsers with many
  tabs. Training keeps your graphics card and memory fully busy. Other programs slow it down and
  can make it run out of memory."
  For models with 100M parameters or more it shows in the error colour and starts with
  "This is a big model: close everything else before you start."

## Non-goals
No change to the buttons, statuses or resume flow; no claim that hardware can be damaged.
