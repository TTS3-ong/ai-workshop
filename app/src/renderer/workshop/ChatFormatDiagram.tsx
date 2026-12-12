/** One conversation written out the way the model reads it, with the trained part highlighted. */
export function ChatFormatDiagram() {
  return (
    <figure className="chat-format" aria-label="How a conversation is written for the model">
      <pre>
        <span className="turn">User: What is a token?{'\n'}</span>
        <span className="turn">Assistant: </span>
        <mark>
          A small piece of text, like a letter or part of a word.
          <span className="end-marker">blank line</span>
        </mark>
      </pre>
      <figcaption>
        The model reads all of it, but it is only scored on the highlighted part: the answer, and the blank line that ends it.
      </figcaption>
    </figure>
  );
}
