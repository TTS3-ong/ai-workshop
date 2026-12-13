/** The part of `full` typed out after `elapsedMs`, one character every `msPerChar`. */
export function typedText(full: string, elapsedMs: number, msPerChar = 70): string {
  return full.slice(0, Math.min(full.length, Math.floor(elapsedMs / msPerChar)));
}

/** True when the system asks for less motion. */
export function prefersReducedMotion(): boolean {
  return typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
}
