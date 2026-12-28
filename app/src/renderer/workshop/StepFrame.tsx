import { useState, type ReactNode } from 'react';

/**
 * One step of the guided path: what to do, with the explanation (Learn) behind a button,
 * and the way on (`next`) in a bar at the bottom. Only the part between title and bar scrolls.
 */
export function StepFrame({ title, learn, next, children }: { title: string; learn: ReactNode; next?: ReactNode; children: ReactNode }) {
  const [showLearn, setShowLearn] = useState(false);
  return (
    <section className={`step ${showLearn ? 'learning' : ''}`} aria-label={title}>
      <div className="step-head">
        <h2>{title}</h2>
        {learn && (
          <button className="link" onClick={() => setShowLearn((v) => !v)} aria-expanded={showLearn}>
            {showLearn ? 'Hide the explanation' : "What's happening here?"}
          </button>
        )}
      </div>
      <div className="step-body">
        <div className="do" aria-label="Do">
          {children}
        </div>
        {showLearn && (
          <aside className="learn" aria-label="Learn">
            <h3>Learn</h3>
            {learn}
          </aside>
        )}
      </div>
      {next && <div className="next-bar">{next}</div>}
    </section>
  );
}
