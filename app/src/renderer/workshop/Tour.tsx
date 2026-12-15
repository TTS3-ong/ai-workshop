import { useEffect, useState } from 'react';
import { TOUR } from './tour-stops';

interface Box {
  top: number;
  left: number;
  width: number;
  height: number;
}

const WIDTH = 330;
const GAP = 12;

/** Where the element marked data-tour={target} is on screen, kept up to date while the page changes. */
function useTargetBox(target: string): Box | null {
  const [box, setBox] = useState<Box | null>(null);
  useEffect(() => {
    const measure = () => {
      const el = document.querySelector(`[data-tour="${target}"]`);
      const r = el?.getBoundingClientRect();
      const next = r && r.width > 0 ? { top: r.top, left: r.left, width: r.width, height: r.height } : null;
      setBox((cur) =>
        cur && next && cur.top === next.top && cur.left === next.left && cur.width === next.width && cur.height === next.height
          ? cur
          : next,
      );
    };
    measure();
    const id = window.setInterval(measure, 200);
    window.addEventListener('resize', measure);
    return () => {
      window.clearInterval(id);
      window.removeEventListener('resize', measure);
    };
  }, [target]);
  return box;
}

/** One pop-up of the beginner tutorial, next to the button to press. */
export function Tour({ index, target, onSkip, onFinish }: { index: number; target: string; onSkip: () => void; onFinish: () => void }) {
  const box = useTargetBox(target);
  const step = TOUR[index];
  const last = index === TOUR.length - 1;

  let style: React.CSSProperties = { right: 24, bottom: 96, width: WIDTH };
  if (box && box.height > 200) {
    // A large target (the loss chart): inside its top right corner, so the buttons around it stay free.
    const top = Math.min(Math.max(12, box.top + GAP), window.innerHeight - 260);
    style = { top, left: Math.max(12, box.left + box.width - WIDTH - GAP), width: WIDTH };
  } else if (box && box.left + box.width + GAP + WIDTH + 12 < window.innerWidth) {
    // Beside the target when there is room: what the button brings up below it stays visible.
    const top = Math.min(Math.max(12, box.top - 8), window.innerHeight - 260);
    style = { top, left: box.left + box.width + GAP, width: WIDTH };
  } else if (box) {
    const left = Math.min(Math.max(12, box.left), window.innerWidth - WIDTH - 12);
    const below = box.top + box.height + GAP;
    // Below the target when there is room, otherwise above it.
    style =
      below + 200 < window.innerHeight
        ? { top: below, left, width: WIDTH }
        : { bottom: window.innerHeight - box.top + GAP, left, width: WIDTH };
  }

  return (
    <>
      {box && (
        <div
          className="tour-ring"
          aria-hidden="true"
          style={{ top: box.top - 4, left: box.left - 4, width: box.width + 8, height: box.height + 8 }}
        />
      )}
      <div className="tour" role="dialog" aria-label="Tutorial" style={style}>
        <p className="tour-count">
          Step {index + 1} of {TOUR.length}
        </p>
        <h3>{step.title}</h3>
        <p>{step.text}</p>
        <div className="tour-actions">
          {last ? (
            <button className="primary" onClick={onFinish}>
              Finish
            </button>
          ) : (
            <button className="link" onClick={onSkip}>
              Skip the tutorial
            </button>
          )}
        </div>
      </div>
    </>
  );
}
