# Neuron animation and sharing models

## Intent
The user wants (1) purely decorative motion while a model trains, e.g. a neuron animation, and
(2) a way to export trained AIs to share them with friends, both as a file friends open in
AI Workshop and in a form that can be uploaded to Hugging Face.

## Approaches
- Sharing: (a) one `.aiw` file for AI Workshop plus a separate "Export for Hugging Face" folder
  — chosen (user asked for both); (b) Hugging Face format only — loses curves/samples and does
  not round-trip into the app; (c) direct upload to Hugging Face from the app — needs the
  user's access token; not asked for.
- Animation: one small SVG network with CSS-animated pulses — chosen; canvas/WebGL is heavier
  for a decoration.

## Design
### Neuron animation
- Shown in the live run card next to the training progress while a run trains.
- A few layers of dots joined by lines; light pulses travel along the lines from layer to
  layer, in the app's greys with a white glow. Faster while the newest validation loss is
  lower than the one before.
- Paused: the motion stops at once (animation-play-state). Finished: it fades out.
- `aria-hidden`, no text; still for "reduce motion" (the global rule already does this).

### AI Workshop file (`.aiw`)
- Runs view: each run with a trained model, not training right now, gets "Export"; the top of
  the view gets "Import". Export asks where to save (default name `<run name>.aiw`).
- The file is a zip: `manifest.json` (`{"format": "aiw-model", "version": 1}`), `run.json`
  (name, settings), `tokenizer.json`, `model.pt` (weights and model description, no
  optimizer state), `metrics.jsonl`, `samples.jsonl`.
- Import adds it as a new run with status "finished", usable for Generate, Chat and
  fine-tuning. The model file is loaded with `weights_only=True` and written again by the
  engine, so a crafted file cannot run code.
- A fine-tuned open model needs its base model on the friend's machine: the import tells them
  which model to download first if it is missing.
- Errors: not a zip / no manifest → "This file is not an AI Workshop model."; version above 1 →
  "This model was made with a newer version of AI Workshop. Update the app to open it."

### Hugging Face export
- Runs view: "Export for Hugging Face" asks for an empty folder and writes a standard
  transformers model there (config.json, model.safetensors, tokenizer files), ready to upload
  to huggingface.co and to load with `AutoModelForCausalLM` / `AutoTokenizer`.
- Own models map to GPT-2's architecture (exact GELU); character tokenizers become a
  word-level tokenizer over single characters. Fine-tuned open models are saved with their
  own architecture.
- No upload from the app (no access tokens are stored).

## Non-goals
No upload to Hugging Face from the app; no model cards; no export of runs that have no
trained model yet.
