import { createContext, useContext, type Dispatch, type SetStateAction } from 'react';
import { initialDraft, type Draft, type StepKey } from './draft';

export const DraftContext = createContext<[Draft, Dispatch<SetStateAction<Draft>>]>([initialDraft, () => {}]);
/** The choices made so far, shared by all steps. */
export const useDraft = () => useContext(DraftContext);

export const NavContext = createContext<(step: StepKey) => void>(() => {});
/** Move to another step (e.g. a "Next" button). */
export const useGoTo = () => useContext(NavContext);

export const RunsChangedContext = createContext<() => void>(() => {});
/** Tell the Workshop that a run changed (e.g. saved a checkpoint), so steps that need a trained model open. */
export const useRunsChanged = () => useContext(RunsChangedContext);
