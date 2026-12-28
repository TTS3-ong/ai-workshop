/** The app's name the way a tokenizer would cut it. */
const PIECES = ['AI', ' Work', 'shop'];

/** The name as a strip of paper that is cut into tokens once. Screen readers get the plain name. */
export function CutName() {
  return (
    <span className="cut-name">
      <span className="visually-hidden">{PIECES.join('')}</span>
      {PIECES.map((p) => (
        <span key={p} aria-hidden="true" className="piece">
          {p.trim()}
        </span>
      ))}
    </span>
  );
}
