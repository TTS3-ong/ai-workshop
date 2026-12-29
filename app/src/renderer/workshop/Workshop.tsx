import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { DraftContext, NavContext, RunsChangedContext } from './context';
import { ChatStep } from './ChatStep';
import { DataStep } from './DataStep';
import { EngineBanner } from './EngineBanner';
import { FinetuneStep } from './FinetuneStep';
import { GenerateStep } from './GenerateStep';
import { ModelStep } from './ModelStep';
import { PracticeStep } from './PracticeStep';
import { initialDraft, stepsDone, stepStatus, textNames, type Draft, type StepKey } from './draft';
import { RunsView } from './RunsView';
import { StepFrame } from './StepFrame';
import { TokenizerStep } from './TokenizerStep';
import { TrainingStep } from './TrainingStep';
import { look, reload, reloadShown, useEngine } from '../engine-cache';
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
      return d.data && textNames(d.data.map((t) => t.name));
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

/** The engine's state, for the line under the app's name. */
function EngineLine({ launcher }: { launcher: LauncherModel }) {
  const engine = launcher.state?.engine.status;
  if (engine === 'starting') {
    return (
      <p className="engine-state" role="status">
        Starting the engine…
        <span className="busy" aria-hidden="true" />
      </p>
    );
  }
  const device = (launcher.state?.hardware as { device?: string } | null)?.device;
  return <p className="engine-state">{engine === 'ready' && device ? `Connected to the engine (${device})` : ''}</p>;
}

type RunState = { id: string; status: string; kind?: string; has_checkpoint: boolean };

export function Workshop({ launcher }: { launcher: LauncherModel }) {
  const [draft, setDraft] = useState<Draft>(initialDraft);
  const [panel, setPanel] = useState<'computer' | 'settings' | null>(null);
  const updates = useUpdates();
  const [touring, setTouring] = useState(false);
  const [current, setCurrent] = useState<StepKey>('data');
  const runs = useEngine<RunState[]>('/runs', '').data;
  const hasTrainedRun = Array.isArray(runs) && runs.some((x) => x.has_checkpoint);

  // Moving to another step looks at the runs again.
  useEffect(() => {
    look('/runs');
  }, [current]);
  // Once the engine is back after a stop, everything on screen is asked for again.
  const engine = launcher.state?.engine.status;
  const wasDown = useRef(false);
  useEffect(() => {
    if (engine === 'crashed' || engine === 'stopped') wasDown.current = true;
    else if (engine === 'ready' && wasDown.current) {
      wasDown.current = false;
      reloadShown();
    }
  }, [engine]);

  // A run that is training when the Workshop opens (e.g. after its window was closed) is shown
  // in Training, in Chat fine-tuning when it is a fine-tune, or in Reward learning.
  const looked = useRef(false);
  useEffect(() => {
    if (!Array.isArray(runs) || looked.current) return;
    looked.current = true;
    const running = runs.find((x) => x.status === 'running');
    if (!running) return;
    if (running.kind === 'chat' || running.kind === 'open') {
      setDraft((d) => (d.finetuneRunId ? d : { ...d, finetuneRunId: running.id }));
    } else if (running.kind === 'practice') {
      setDraft((d) => (d.practiceRunId ? d : { ...d, practiceRunId: running.id }));
    } else {
      setDraft((d) => (d.activeRunId ? d : { ...d, activeRunId: running.id }));
    }
  }, [runs]);

  // The beginner tutorial opens by itself once, the first time the Workshop is shown.
  useEffect(() => {
    if (engine !== 'ready') return;
    void window.aiw.getSettings().then((s) => {
      if (s.tutorialSeen) return;
      setTouring(true);
      void window.aiw.markTutorialSeen();
    });
  }, [engine]);

  const status = stepStatus(draft, hasTrainedRun);
  const done = stepsDone(draft, Array.isArray(runs) ? runs : []);
  const stage = touring ? tourStage(draft, current) : null;
  const goTo = useCallback((step: StepKey) => setCurrent(step), []);
  const runsChanged = useCallback(() => void reload('/runs'), []);
  // The phone app changed a run: show it here too, and let go of a run that is gone.
  useEffect(() => {
    return window.aiw.onRunsChanged(({ runId, action }) => {
      runsChanged();
      if (action !== 'delete') return;
      const kept = (id: string | null) => (id === runId ? null : id);
      setDraft((d) => ({ ...d, activeRunId: kept(d.activeRunId), finetuneRunId: kept(d.finetuneRunId), practiceRunId: kept(d.practiceRunId) }));
    });
  }, [runsChanged]);
  const draftValue = useMemo<[Draft, typeof setDraft]>(() => [draft, setDraft], [draft]);
  // The step is only drawn again when it changes, not when the sidebar, a panel or the engine's state does.
  const step = useMemo(() => stepView(current), [current]);

  return (
    <DraftContext.Provider value={draftValue}>
      <NavContext.Provider value={goTo}>
        <RunsChangedContext.Provider value={runsChanged}>
          <div className="workshop">
            <nav className="path" aria-label="Steps">
              <header>
                <h1>
                  <Logo size={32} /> ai workshop
                </h1>
                <EngineLine launcher={launcher} />
              </header>
              <ol>
                {PATH.map((p, i) => {
                  const s = status[p.key];
                  const choice = choiceOf(p.key, draft);
                  const cls = [p.key === current ? 'current' : '', done[p.key] ? 'done' : '', s.enabled ? '' : 'locked'].join(' ');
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
                <span className="title">Projects</span> <span className="note">Your models, upgrades and Compare</span>
              </button>
            </nav>
            <div className="main-col">
              <EngineBanner launcher={launcher} />
              <UpdateBanner updates={updates} />
              <UpdateResult updates={updates} />
              <main className="stage">
                <div key={current} className="step-enter">
                  {step}
                </div>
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
              </main>
            </div>
          </div>
          {stage && (
            <Tour
              key={stage.index}
              index={stage.index}
              target={stage.target}
              onSkip={() => setTouring(false)}
              onFinish={() => setTouring(false)}
            />
          )}
          {panel === 'computer' && <ComputerPanel launcher={launcher} onClose={() => setPanel(null)} />}
          {panel === 'settings' && launcher.state && (
            <SettingsPanel cpuCores={launcher.state.system.cpuCores} onClose={() => setPanel(null)} />
          )}
        </RunsChangedContext.Provider>
      </NavContext.Provider>
    </DraftContext.Provider>
  );
}
