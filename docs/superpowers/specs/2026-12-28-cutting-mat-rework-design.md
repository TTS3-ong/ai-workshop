# A full rework of the look and the speed — design

Asked for by the user on 2026-12-28: "execute a full rework of the app and
visuals. make it more efficient and faster while upgrading the apps feel".
Replaces the look in `2026-12-13-opencode-look-design.md` and the motion in
`2026-12-13-logo-and-motion-design.md`.

## Intent

The app should look like itself, answer at once, and leave the computer to the
training.

## Goals

- A look that comes from what the app does: it cuts text into pieces.
- What you do and what comes out of it are on screen together.
- The app is usable sooner after it starts, and a step you saw before shows
  its content at once.
- Models write faster, and drawing a run costs little while it trains.

## Non-goals

- No new features, no removed features, no changed texts.
- No light mode.
- No change to what a model learns: training steps compute the same as before.

## Approaches

1. **Keep the black terminal look and polish it.** Least work, but not the
   full rework that was asked for.
2. **Rework the look, leave the way the app asks and draws.** New clothes; the
   waiting stays.
3. **Rework both (chosen).** Look and layout, how the app asks the engine and
   draws, and how the engine writes text.

## The look: a cutting mat

- **Text is paper, tools lie on the mat.** Everything a model reads or writes
  is dark ink on paper. Buttons, lists and settings lie on the green mat.
- **Yellow means "you are here".** The pointer in the path, the picked choice,
  the edge of a progress bar, the handle of a slider. Nothing else.
- **Tokens are scraps** in four paper colours, so neighbours are easy to tell
  apart. The app's name in the launcher is cut the same way, once.
- **The ruler** is the one recurring shape: progress bars, sliders, and the
  path at the left edge, which fills up to where you have come.
- **Type.** Spline Sans for the app, Spline Sans Mono for text that belongs to
  a model. Both are bundled as one variable file per alphabet.
- **Layout.** Tools on the left, the text or chart on the right; one column in
  a narrow window. The heading and the Next button stay in place while the
  step between them scrolls. The explanation opens beside the step.
- **Motion** is short and answers something: a step fades in for 120 ms. What
  moves during a training run moves only with `transform` and `opacity`.
  Reduced motion switches all of it off.

## The speed

- **Start.** The engine starts at once, not after the graphics card was found.
  The Workshop opens while the engine still starts; its requests wait for it.
- **Answers are kept** (`engine-cache.ts`). A step shows the last answer and
  replaces it when a newer one differs. The same question is never on its way
  twice. After a change the engine is asked again.
- **Runs are drawn at most ten times a second**, however fast the steps come,
  and only the parts that changed. The x axis grows in a few jumps instead of
  at every step.
- **Writing remembers.** The engine keeps each layer's keys and values, so a
  new token costs one position instead of the whole text again. Once the text
  is longer than the model's context the window slides, and it computes the
  window in full as before.
- **First training run.** The part of PyTorch it needs is loaded in the
  background a few seconds after the start.

The engine's version rises to 0.4.5, because the app only replaces an installed
engine when the version differs.
