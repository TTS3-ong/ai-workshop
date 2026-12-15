import { describe, expect, it } from 'vitest';
import { engineReady } from '../../src/renderer/launcher/ready';
import type { LauncherState } from '../../src/shared/types';

const state = (over: Partial<LauncherState>): LauncherState =>
  ({ needsInstall: false, engine: { status: 'ready', port: 1, version: '0' }, ...over }) as LauncherState;

describe('engineReady', () => {
  it('is false while the computer is still being checked', () => {
    expect(engineReady({ state: null, install: null })).toBe(false);
  });
  it('is true once the engine runs', () => {
    expect(engineReady({ state: state({}), install: null })).toBe(true);
  });
  it('is false while the engine starts or after it crashed', () => {
    expect(engineReady({ state: state({ engine: { status: 'starting' } }), install: null })).toBe(false);
    expect(engineReady({ state: state({ engine: { status: 'crashed', message: '', logTail: [] } }), install: null })).toBe(false);
  });
  it('is false when the engine must be installed, or is being installed', () => {
    expect(engineReady({ state: state({ needsInstall: true }), install: null })).toBe(false);
    expect(engineReady({ state: state({}), install: { phase: 'running', index: 1, label: 'x', log: [] } })).toBe(false);
  });
});
