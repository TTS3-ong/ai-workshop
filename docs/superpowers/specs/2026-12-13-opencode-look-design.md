# A new look in the style of OpenCode's website — design

Approved by the user on 2026-12-13 ("Do that"). Expands section 11.1 of
`2026-12-11-ai-workshop-design.md`.

## Intent

The user likes the look of OpenCode's website (opencode.ai) and wants the app
to have that look. Both windows — the launcher and the workshop — change.
Only the style is taken: not OpenCode's logo, name or artwork.

## Goals

- Near-black background, white and grey text.
- A monospaced font for headings, navigation, buttons, labels and numbers.
- Navigation as a plain list with checkbox marks: `[x]` done, `[-]` current,
  `[ ]` still to come.
- Small grey section labels.
- Square white main buttons with black text; no rounded corners anywhere.
- Flat dark cards with a thin grey border and no shadow.

## Non-goals

- No change to what the app does, its texts or its layout beyond the look
  (the one text change is the workshop sidebar heading, `ai workshop`, as in
  the sketch).
- No light mode.
- No OpenCode logo, name or artwork.

## Anti-goals

- The amber accent staying around in odd corners: the look is black, white
  and grey.
- Long explanation texts becoming hard to read in a monospaced font.

## Approaches

1. **Fully monochrome, colour only where it carries meaning (chosen).**
   Amber goes. The current step is shown by `[-]` and white text. Colour is
   kept only for the training graph's lines (they tell runs apart) and red for
   errors. This is what makes the style.
2. **Keep amber as one small accent.** Closer to today's app, further from the
   look the user asked for.
3. **Monospaced font everywhere, including long texts.** Closest to a terminal
   feel, but the "Learn" texts are long and get harder to read.

## The design

- **Colours.** Near-black background; panels and cards a step lighter; a thin
  grey line colour for borders; white text and grey for secondary text. Red
  stays for errors. Amber is removed everywhere, including the four
  explanation pictures that have it built in (data split, tokenizer, model
  diagram, next-word bars), which are redrawn in grey and white.
- **Fonts.** IBM Plex Mono (bundled with the app, like IBM Plex Sans today) for
  headings, navigation, buttons, labels, numbers and code. Long explanation
  texts and other running text stay in IBM Plex Sans.
- **Workshop path.** The numbered circles joined by a line become a plain
  list:

  ```
  ai workshop

  [x] 1  Your text
  [-] 2  Tokenizer        ← current step, white
  [ ] 3  Model
  [ ] 4  Training         ← not unlocked yet, dim grey
  ```

  The link to the runs list follows the same style.
- **Buttons.** The main button is a white square with black text. Other
  buttons are near-black with a thin grey border. No rounded corners.
- **Cards and panels.** Flat, a step lighter than the background, thin grey
  border, no shadow, no rounded corners.
- **Section labels.** Small, grey, in the monospaced font; sentence case.
- **Keyboard focus.** A white outline.
- **Training graph.** Keeps coloured lines; the colours are checked again
  against the new panel colour (colour-blind separation and contrast) and
  replaced where they fail.

## Left to the builder

- The exact hex values of the greys and the near-black.
- Spacing details, as long as the layout stays as it is.
