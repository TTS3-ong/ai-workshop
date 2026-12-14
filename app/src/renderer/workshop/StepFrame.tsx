import { useState, type ReactNode } from 'react';

/**
 * One step of the guided path: what to do, with the explanation (Learn) behind a button,
 * and the way on (`next`) in a bar at the bottom.
 */
export function StepFrame({ title, learn, next, children }: { title: string; learn: ReactNode; next?: ReactNode; children: ReactNode }) {
  const [showLearn, setShowLearn] = useState(false);
  return (
    <section className={`step ${showLearn ? '' : 'learn-hidden'}`} aria-label={title}>
      <div className="step-head">
        <h2>{title}</h2>
        {learn && (
          <button className="link" onClick={() => setShowLearn((v) => !v)} aria-expanded={showLearn}>
            {showLearn ? 'Hide the explanation' : "What's happening here?"}
          </button>
        )}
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
      {next && <div className="next-bar">{next}</div>}
    </section>
  );
}
