import { useEffect, useRef, useState } from 'react';
import { reload, useEngine } from '../engine-cache';
import { nextSkill, SKILL_NAMES, totalOf, type BotScore } from './bot-test';
import { errorOf } from './LiveRun';

const testPath = (runId: string) => `/runs/${runId}/bot-test`;
const FAILED = 'The test could not be loaded.';

/** How many small questions a bot gets right, skill by skill; next to the second bot's score while two are compared. */
export function BotTest({ first, second }: { first: string; second: string | null }) {
  const a = useEngine<BotScore>(testPath(first), FAILED);
  const b = useEngine<BotScore>(second === null ? null : testPath(second), FAILED);
  /** What is being asked right now. */
  const [asking, setAsking] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const shown = useRef(true);
  useEffect(() => {
    shown.current = true;
    return () => {
      shown.current = false; // no more questions for a bot that is no longer shown
    };
  }, []);

  const loaded = a.data !== null && (second === null || b.data !== null);
  const bots = [
    { id: first, score: a.data },
    { id: second, score: b.data },
  ].flatMap(({ id, score }) => (id !== null && score ? [{ id, score }] : []));
  const testable = bots.filter((x) => x.score.skills.length > 0);
  const skills = Object.keys(SKILL_NAMES).filter((s) => testable.some((x) => x.score.skills.includes(s)));
  const begun = (x: { score: BotScore }) => Object.keys(x.score.right).length > 0;
  const started = testable.some(begun);
  const left = testable.filter((x) => nextSkill(x.score) !== null);
  const action = left.some(begun) ? 'Finish the test' : left.length > 1 ? 'Test both bots' : testable.length > 1 ? 'Test the other bot' : 'Test this bot';

  async function start() {
    setProblem(null);
    for (const { id, score } of testable) {
      let now = score;
      for (let skill = nextSkill(now); skill !== null; skill = nextSkill(now)) {
        setAsking(skill);
        const r = await window.aiw.engineRequest<BotScore>('POST', testPath(id), { skill });
        if (!shown.current) return;
        if (r.status !== 200) {
          setProblem(errorOf(r, 'The bot could not be tested.'));
          setAsking(null);
          return;
        }
        now = r.data;
        await reload(testPath(id));
        if (!shown.current) return;
      }
    }
    setAsking(null);
  }

  const cell = (score: BotScore, right: number | undefined, of: number) =>
    right === undefined ? <span className="muted">–</span> : bots.length > 1 ? right : `${right} of ${of}`;

  return (
    <section className="group bot-test" aria-label="Test">
      <h3>Test</h3>
      {loaded && testable.length === 0 && (
        <p className="muted small">
          The test is for bots that you fine-tune on <strong>Everyday chat and instructions</strong>.
        </p>
      )}
      {loaded && testable.length > 0 && !started && asking === null && (
        <p className="muted small">
          Asks {testable[0].score.questions} questions for each skill and counts the right answers. The questions are always the same, so
          you can compare bots.
        </p>
      )}
      {(started || asking !== null) && (
        <table aria-label="Right answers">
          {bots.length > 1 && (
            <thead>
              <tr>
                <th scope="col">Right of {testable[0].score.questions}</th>
                <th scope="col">Bot</th>
                <th scope="col">Second bot</th>
              </tr>
            </thead>
          )}
          <tbody>
            {skills.map((s) => (
              <tr key={s} aria-busy={asking === s}>
                <th scope="row">{SKILL_NAMES[s]}</th>
                {bots.map(({ id, score }) => (
                  <td key={id}>{cell(score, score.right[s], score.questions)}</td>
                ))}
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <th scope="row">All together</th>
              {bots.map(({ id, score }) => {
                const total = totalOf(score);
                return <td key={id}>{total ? `${total.right} of ${total.of}` : <span className="muted">–</span>}</td>;
              })}
            </tr>
          </tfoot>
        </table>
      )}
      {asking !== null && (
        <p className="muted small" role="status">
          Asking questions: {SKILL_NAMES[asking] ?? asking}…
        </p>
      )}
      {loaded && left.length > 0 && asking === null && (
        <div className="row-actions">
          <button onClick={() => void start()}>{action}</button>
        </div>
      )}
      {(problem ?? a.error ?? b.error) && (
        <p className="error-text small" role="alert">
          {problem ?? a.error ?? b.error}
        </p>
      )}
    </section>
  );
}
