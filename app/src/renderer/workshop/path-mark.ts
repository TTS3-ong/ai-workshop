/** The checkbox mark in front of a step in the workshop path: current, finished, or still to come. */
export function pathMark(current: boolean, done: boolean): '[-]' | '[x]' | '[ ]' {
  if (current) return '[-]';
  return done ? '[x]' : '[ ]';
}
