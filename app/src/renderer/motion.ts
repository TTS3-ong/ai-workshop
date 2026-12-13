/** The part of `full` typed out after `elapsedMs`, one character every `msPerChar`. */
export function typedText(full: string, elapsedMs: number, msPerChar = 70): string {
  return full.slice(0, Math.min(full.length, Math.max(0, Math.floor(elapsedMs / msPerChar))));
}

/** True when the system asks for less motion. */
export function prefersReducedMotion(): boolean {
  return typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/** The dash offset a path starts at so only its part beyond `prevLength` draws in (0 = show it whole). */
export function drawFrom(prevLength: number, length: number): number {
  return Number.isFinite(prevLength) && prevLength >= 0 && prevLength < length ? length - prevLength : 0;
}
