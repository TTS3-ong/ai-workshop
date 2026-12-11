import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import { EngineBanner } from './EngineBanner';
import { initialDraft, stepStatus, type Draft, type StepKey } from './draft';
import { StepFrame } from './StepFrame';

const DraftContext = createContext<[Draft, (d: Draft) => void]>([initialDraft, () => {}]);
export const useDraft = () => useContext(DraftContext);

const NavContext = createContext<(step: StepKey) => void>(() => {});
/** Move to another step (e.g. a "Next" button). */
export const useGoTo = () => useContext(NavContext);

const PATH: { key: StepKey; title: string }[] = [
  { key: 'data', title: 'Data' },
  { key: 'tokenizer', title: 'Tokenizer' },
  { key: 'model', title: 'Model' },
  { key: 'training', title: 'Training' },
  { key: 'generate', title: 'Generate' },
  { key: 'finetune', title: 'Chat fine-tuning' },
  { key: 'chat', title: 'Chat' },
];

/** What the sidebar says under a step that is open: the choice made there. */
function choiceOf(key: StepKey, d: Draft): string | null {
  switch (key) {
    case 'data':
      return d.data?.name ?? null;
    case 'tokenizer':
      return d.tokenizer ? (d.tokenizer.kind === 'char' ? 'Characters' : `Word pieces, ${d.tokenizer.actualVocab}`) : null;
    case 'model':
      return d.model ? (d.model.kind === 'preset' ? d.model.name : 'Custom size') : null;
    default:
      return null;
  }
}

function stepView(key: StepKey): ReactNode {
  const title = key === 'runs' ? 'Runs' : PATH.find((p) => p.key === key)!.title;
  return <StepFrame title={title} learn={null}>{null}</StepFrame>;
}

export function Workshop() {
  const [draft, setDraft] = useState<Draft>(initialDraft);
  const [current, setCurrent] = useState<StepKey>('data');
  const [device, setDevice] = useState<string | null>(null);
  const [hasTrainedRun, setHasTrainedRun] = useState(false);

  useEffect(() => {
    void window.aiw.engineRequest<{ device: string }>('GET', '/hardware').then((r) => {
      if (r.status === 200) setDevice(r.data.device);
    });
  }, []);
  useEffect(() => {
    void window.aiw.engineRequest<{ has_checkpoint: boolean }[]>('GET', '/runs').then((r) => {
      if (r.status === 200 && Array.isArray(r.data)) setHasTrainedRun(r.data.some((x) => x.has_checkpoint));
    });
  }, [current]);

  const status = stepStatus(draft, hasTrainedRun);
  const goTo = (step: StepKey) => setCurrent(step);

  return (
    <DraftContext.Provider value={[draft, setDraft]}>
      <NavContext.Provider value={goTo}>
        <div className="workshop">
          <nav className="path" aria-label="Steps">
            <header>
              <h1>Workshop</h1>
              {device && <p className="muted small">Connected to the engine ({device})</p>}
            </header>
            <ol>
              {PATH.map((p, i) => {
                const s = status[p.key];
                const choice = choiceOf(p.key, draft);
                const cls = [p.key === current ? 'current' : '', choice ? 'done' : '', s.enabled ? '' : 'locked'].join(' ');
                return (
                  <li key={p.key} className={cls}>
                    <button disabled={!s.enabled} aria-current={p.key === current ? 'step' : undefined} onClick={() => goTo(p.key)}>
                      <span className="num">{i + 1}</span>{' '}
                      <span className="title">{p.title}</span>{' '}
                      <span className="note">{s.reason ?? choice ?? ''}</span>
                    </button>
                  </li>
                );
              })}
            </ol>
            <button className={`runs-link ${current === 'runs' ? 'current' : ''}`} onClick={() => goTo('runs')}>
              Runs <span className="note">Saved training runs and Compare</span>
            </button>
          </nav>
          <main className="stage">
            <EngineBanner />
            {stepView(current)}
          </main>
        </div>
      </NavContext.Provider>
    </DraftContext.Provider>
  );
}
