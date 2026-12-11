import { describe, expect, test } from 'vitest';
import { formatDuration } from '../../src/renderer/workshop/training';

describe('formatDuration', () => {
  test('seconds, minutes, hours', () => {
    expect(formatDuration(45)).toBe('45 s');
    expect(formatDuration(720)).toBe('12 min');
    expect(formatDuration(3900)).toBe('1 h 05 min');
  });
});
