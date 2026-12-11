import { useState, type ReactNode } from 'react';

/** One step of the guided path: the explanation (Learn) beside the action (Do). */
export function StepFrame({ title, learn, children }: { title: string; learn: ReactNode; children: ReactNode }) {
  const [showLearn, setShowLearn] = useState(true);
  return (
    <section className={`step ${showLearn ? '' : 'learn-hidden'}`} aria-label={title}>
      <div className="step-head">
        <h2>{title}</h2>
        <button className="link" onClick={() => setShowLearn((v) => !v)} aria-expanded={showLearn}>
          {showLearn ? 'Hide the explanation' : 'Show the explanation'}
        </button>
      </div>
      <div className="step-body">
        {showLearn && (
          <aside className="learn" aria-label="Learn">
            <h3>Learn</h3>
            {learn}
          </aside>
        )}
        <div className="do" aria-label="Do">
          {children}
        </div>
      </div>
    </section>
  );
}
