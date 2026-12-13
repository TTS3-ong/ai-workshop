import { useEffect, useState } from 'react';
import { prefersReducedMotion, typedText } from '../motion';

/** The name typed out once, with a block cursor after it. Screen readers get the full name at once. */
export function TypedName({ text }: { text: string }) {
  const [shown, setShown] = useState(() => (prefersReducedMotion() ? text : ''));
  useEffect(() => {
    if (prefersReducedMotion()) {
      setShown(text);
      return;
    }
    const start = performance.now();
    let frame = 0;
    const tick = (now: number) => {
      const next = typedText(text, now - start);
      setShown(next);
      if (next.length < text.length) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [text]);
  return (
    <span className="typed-name">
      <span className="visually-hidden">{text}</span>
      <span aria-hidden="true" className="typed">
        {shown}
      </span>
      <span aria-hidden="true" className="cursor" />
    </span>
  );
}
