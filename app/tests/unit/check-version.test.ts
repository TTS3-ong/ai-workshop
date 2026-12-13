import { describe, expect, it } from 'vitest';
// @ts-expect-error: a plain .mjs build script without type declarations
import { tagMatches } from '../../scripts/check-version.mjs';

describe('tagMatches', () => {
  it('accepts only v plus the app version', () => {
    expect(tagMatches('v0.2.0', '0.2.0')).toBe(true);
    expect(tagMatches('0.2.0', '0.2.0')).toBe(false);
    expect(tagMatches('v0.2.1', '0.2.0')).toBe(false);
  });
});
