import type { Draft, StepKey } from './draft';

/** What a pop-up of the beginner tutorial says. */
export interface TourText {
  title: string;
  text: string;
}

/** The beginner tutorial: one pop-up per stage of the first model, from the data to writing. */
export const TOUR: TourText[] = [
  {
    title: 'Pick the text',
    text: 'A model learns from text. Pick Tiny Shakespeare: about a million letters of plays. Then press Next: Tokenizer at the bottom.',
  },
  {
    title: 'Cut the text into tokens',
    text: 'The model works with numbers, so the text is cut into pieces called tokens. Keep Characters: every letter becomes one token. Press Next: Model.',
  },
  {
    title: 'Choose a size',
    text: 'Bigger models can learn more, but train longer. Start small: press Use Tiny, then Next: Training.',
  },
  {
    title: 'Start training',
    text: 'The model now reads the text again and again and learns to guess the next letter. Press Start training.',
  },
  {
    title: 'Watch the loss',
    text: 'The line is the loss: how wrong the guesses are. It falls while the model learns. Once the first checkpoint is saved, step 5 Generate opens. Open it, even while training continues.',
  },
  {
    title: 'Let it write',
    text: 'Type the start of a sentence and press Write. The model continues it, one letter at a time. Train longer and it writes better.',
  },
];

/** Which pop-up shows, and the element (data-tour attribute) it points at. Null: this step is off the tutorial's path. */
export function tourStage(d: Draft, current: StepKey): { index: number; target: string } | null {
  switch (current) {
    case 'data':
      return { index: 0, target: 'shakespeare' };
    case 'tokenizer':
      return { index: 1, target: 'next' };
    case 'model':
      return { index: 2, target: d.model ? 'next' : 'use-tiny' };
    case 'training':
      return d.activeRunId ? { index: 4, target: 'loss' } : { index: 3, target: 'start-training' };
    case 'generate':
      return { index: 5, target: 'write' };
    default:
      return null;
  }
}
