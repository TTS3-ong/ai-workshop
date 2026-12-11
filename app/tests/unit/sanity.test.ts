import { expect, test } from 'vitest';
import { APP_NAME } from '../../src/shared/types';

test('app name', () => {
  expect(APP_NAME).toBe('AI Workshop');
});
