import { useCallback, useEffect, useState, type ReactNode } from 'react';
import { DraftContext, NavContext, RunsChangedContext } from './context';
import { ChatStep } from './ChatStep';
import { DataStep } from './DataStep';
import { EngineBanner } from './EngineBanner';
import { FinetuneStep } from './FinetuneStep';
import { GenerateStep } from './GenerateStep';
import { ModelStep } from './ModelStep';
import { PracticeStep } from './PracticeStep';
import { initialDraft, stepStatus, type Draft, type StepKey } from './draft';
import { RunsView } from './RunsView';
import { StepFrame } from './StepFrame';
import { TokenizerStep } from './TokenizerStep';
import { TrainingStep } from './TrainingStep';
import { pathMark } from './path-mark';
import { Logo } from '../Logo';
import { SettingsPanel } from '../launcher/SettingsPanel';
import { UpdateBanner, UpdateResult, useUpdates } from '../launcher/UpdatePanel';
import type { LauncherModel } from '../launcher/useLauncher';
import { AppMenu } from './AppMenu';
import { ComputerPanel } from './ComputerPanel';
import { Tour } from './Tour';
import { tourStage } from './tour-stops';

const PATH: { key: StepKey; title: string }[] = [
  { key: 'data', title: 'Data' },
  { key: 'tokenizer', title: 'Tokenizer' },
  { key: 'model', title: 'Model' },
  { key: 'training', title: 'Training' },
  { key: 'generate', title: 'Generate' },
  { key: 'finetune', title: 'Chat fine-tuning' },
  { key: 'chat', title: 'Chat' },
  { key: 'practice', title: 'Reward learning' },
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
  if (key === 'data') return <DataStep />;
  if (key === 'tokenizer') return <TokenizerStep />;
  if (key === 'model') return <ModelStep />;
  if (key === 'training') return <TrainingStep />;
  if (key === 'generate') return <GenerateStep />;
  if (key === 'finetune') return <FinetuneStep />;
  if (key === 'chat') return <ChatStep />;
  if (key === 'practice') return <PracticeStep />;
  if (key === 'runs') return <RunsView />;
  const title = PATH.find((p) => p.key === key)!.title;
  return <StepFrame title={title} learn={null}>{null}</StepFrame>;
}

export function Workshop({ launcher }: { launcher: LauncherModel }) {
  const [draft, setDraft] = useState<Draft>(initialDraft);
  const [panel, setPanel] = useState<'computer' | 'settings' | null>(null);
  const updates = useUpdates();
  const [touring, setTouring] = useState(false);
  const [current, setCurrent] = useState<StepKey>('data');
  const [device, setDevice] = useState<string | null>(null);
  const [hasTrainedRun, setHasTrainedRun] = useState(false);
  const [runsVersion, setRunsVersion] = useState(0);

  useEffect(() => {
    void window.aiw.engineRequest<{ device: string }>('GET', '/hardware').then((r) => {
      if (r.status === 200) setDevice(r.data.device);
    });
  }, []);
  useEffect(() => {
    void window.aiw.engineRequest<{ has_checkpoint: boolean }[]>('GET', '/runs').then((r) => {
      if (r.status === 200 && Array.isArray(r.data)) setHasTrainedRun(r.data.some((x) => x.has_checkpoint));
    });
  }, [current, runsVersion]);
  // A run that is training when the Workshop opens (e.g. after its window was closed) is shown
  // in Training, in Chat fine-tuning when it is a fine-tune, or in Reward learning.
  useEffect(() => {
    void window.aiw.engineRequest<{ id: string; status: string; kind?: string }[]>('GET', '/runs').then((r) => {
      const running = r.status === 200 && Array.isArray(r.data) ? r.data.find((x) => x.status === 'running') : undefined;
      if (!running) return;
      if (running.kind === 'chat' || running.kind === 'open') {
        setDraft((d) => (d.finetuneRunId ? d : { ...d, finetuneRunId: running.id }));
      } else if (running.kind === 'practice') {
        setDraft((d) => (d.practiceRunId ? d : { ...d, practiceRunId: running.id }));
      } else {
        setDraft((d) => (d.activeRunId ? d : { ...d, activeRunId: running.id }));
      }
    });
  }, []);

  // The beginner tutorial opens by itself once, the first time the Workshop is shown.
  useEffect(() => {
    void window.aiw.getSettings().then((s) => {
      if (s.tutorialSeen) return;
      setTouring(true);
      void window.aiw.markTutorialSeen();
    });
  }, []);

  const status = stepStatus(draft, hasTrainedRun);
  const stage = touring ? tourStage(draft, current) : null;
  const goTo = (step: StepKey) => setCurrent(step);
  const runsChanged = useCallback(() => setRunsVersion((v) => v + 1), []);

  return (
    <DraftContext.Provider value={[draft, setDraft]}>
      <NavContext.Provider value={goTo}>
        <RunsChangedContext.Provider value={runsChanged}>
        <div className="workshop">
          <nav className="path" aria-label="Steps">
            <header>
              <h1>
                <Logo size={24} /> ai workshop
              </h1>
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
                      <span className="mark" aria-hidden="true">
                        {pathMark(p.key === current, !!choice)}
                      </span>
                      <span className="num">{i + 1}</span>{' '}
                      <span className="title">{p.title}</span>{' '}
                      <span className="note">{s.reason ?? choice ?? ''}</span>
                    </button>
                  </li>
                );
              })}
            </ol>
            <button className={`runs-link ${current === 'runs' ? 'current' : ''}`} onClick={() => goTo('runs')}>
              <span className="mark" aria-hidden="true">
                {pathMark(current === 'runs', false)}
              </span>
              <span className="title">Projects</span> <span className="note">Your models, upgrades and Compare</span>
            </button>
          </nav>
          <div className="main-col">
            <div className="topbar">
              <AppMenu
                items={[
                  { label: 'Your computer', onSelect: () => setPanel('computer') },
                  { label: 'Settings', onSelect: () => setPanel('settings') },
                  { label: 'Check for updates', onSelect: () => void updates.check() },
                  {
                    label: 'Start the tutorial',
                    onSelect: () => {
                      setTouring(true);
                      setCurrent('data');
                    },
                  },
                  { label: 'Quit AI Workshop', onSelect: () => void window.aiw.quitApp() },
                ]}
              />
            </div>
            <main className="stage">
              <EngineBanner launcher={launcher} />
              <UpdateBanner updates={updates} />
              <UpdateResult updates={updates} />
              <div key={current} className="step-enter">
                {stepView(current)}
              </div>
            </main>
          </div>
        </div>
        {stage && <Tour key={stage.index} index={stage.index} target={stage.target} onSkip={() => setTouring(false)} onFinish={() => setTouring(false)} />}
        {panel === 'computer' && <ComputerPanel launcher={launcher} onClose={() => setPanel(null)} />}
        {panel === 'settings' && launcher.state && (
          <SettingsPanel cpuCores={launcher.state.system.cpuCores} onClose={() => setPanel(null)} />
        )}
        </RunsChangedContext.Provider>
      </NavContext.Provider>
    </DraftContext.Provider>
  );
}
