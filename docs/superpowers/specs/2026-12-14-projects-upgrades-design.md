# Projects and upgrades — design

## Intent
A learner trains a small model, e.g. "S GPT" (Tiny), and later upgrades it to a bigger one, "S GPT 2" (Medium or a
custom size). The bigger model grows out of the smaller one, so it starts with what the smaller one learned.

## Approaches (decided)
- A) Upgrade = train a bigger model from zero on the same text. Simple, but nothing is reused.
- **B) Upgrade = grow the old model's weights into the bigger shape, then keep training. Chosen by the user.**

## What the user sees
- **Naming makes a project.** The name given when training starts is the project's name; that model is version 1.
- **Projects page** (the sidebar's "Runs" link becomes "Projects"): one card per project with its versions in order,
  e.g. `S GPT · Tiny · 0.8M` → `S GPT 2 · Medium · 50M`, each with its last validation loss. Below the cards, the
  existing table of all runs (Compare, Export, Delete) stays.
- **Upgrade button** on a project's newest version, once it has a checkpoint and is not training. It opens a dialog:
  bigger preset sizes (sizes that are not bigger, or too big for this computer, can't be chosen), a custom size
  (layers, heads, embedding size, context), the name prefilled "<project> <next version>", training steps.
  "Upgrade and train" creates the version, starts it and opens Training.
- **Training shows the previous version's loss curve** next to the new one.
- Generate, Chat, fine-tuning and export list versions by their names, as runs today.

## Rules
- Same text, cleaning and tokenizer as the version it grows from (a model only knows its own tokens).
- The new shape must not be smaller anywhere: layers, heads, embedding size and context each ≥ the old one, and more
  parameters in total. Otherwise the engine refuses with a plain message.
- The fit check applies as for any run.
- Old runs without project data are each their own project, version 1. Chat and open-model fine-tunes are not
  project versions.

## How the growing works (engine)
Old weights are copied into the "corner" of the bigger ones; the new parts are set so the model at first computes
nearly what the old one did:
- Embeddings: old values copied; new embedding dimensions start at 0; new positions random (as a fresh model).
- Attention: old head h becomes new head h; its extra dimensions get zero queries, so scores are unchanged; queries
  are scaled for the longer head size. New heads, new MLP units and new input columns start random, but every weight
  that writes into the old part of the residual stream from something new starts at 0.
- New layers are appended and start as pass-through (their output projections are 0).
- LayerNorm scales are adjusted for the wider vector.
Depth-only growth reproduces the old model exactly; wider models only approximately (LayerNorm statistics change).
The new version then trains with a fresh optimizer.

## Left to the builder
Layout details of the project cards and the dialog; the exact LayerNorm correction.
