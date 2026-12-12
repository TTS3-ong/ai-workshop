import { describe, expect, test } from 'vitest';
import {
  formatDuration,
  MAX_LOSS_POINTS,
  liveFromDetail,
  reduceLive,
  schedule,
  timeLeftSeconds,
  type Live,
} from '../../src/renderer/workshop/training';

const base: Live = {
  status: 'created',
  step: 0,
  maxSteps: 100,
  losses: [],
  evals: [],
  samples: [],
  tokensPerSec: null,
  memoryBytes: null,
  error: null,
};

describe('formatDuration', () => {
  test('seconds, minutes, hours', () => {
    expect(formatDuration(45)).toBe('45 s');
    expect(formatDuration(720)).toBe('12 min');
    expect(formatDuration(3900)).toBe('1 h 05 min');
  });
});

describe('reduceLive', () => {
  test('step updates progress, loss, speed and memory and sets running', () => {
    const s = reduceLive(base, {
      type: 'step',
      step: 5,
      loss: 3.2,
      tokens_per_sec: 1280,
      memory_bytes: 1000,
    });
    expect(s.status).toBe('running');
    expect(s.step).toBe(5);
    expect(s.losses).toEqual([{ step: 5, loss: 3.2 }]);
    expect(s.tokensPerSec).toBe(1280);
    expect(s.memoryBytes).toBe(1000);
  });

  test('checkpoint sets running', () => {
    const s = reduceLive({ ...base, status: 'paused' }, { type: 'checkpoint', step: 50 });
    expect(s.status).toBe('running');
  });

  test('eval appends to evals', () => {
    const s = reduceLive(base, { type: 'eval', step: 10, train_loss: 2.5, val_loss: 2.7 });
    expect(s.evals).toEqual([{ step: 10, train: 2.5, val: 2.7 }]);
  });

  test('sample appends to samples', () => {
    const s = reduceLive(base, { type: 'sample', step: 10, text: 'To be' });
    expect(s.samples).toEqual([{ step: 10, text: 'To be' }]);
  });

  test('stopped pauses, finished finishes', () => {
    expect(reduceLive(base, { type: 'stopped' }).status).toBe('paused');
    expect(reduceLive(base, { type: 'finished' }).status).toBe('finished');
  });

  test('stopped and finished carry the step they ended on', () => {
    expect(reduceLive(base, { type: 'stopped', step: 1234 }).step).toBe(1234);
    expect(reduceLive(base, { type: 'finished', step: 60 }).step).toBe(60);
    expect(reduceLive({ ...base, step: 7 }, { type: 'finished' }).step).toBe(7);
  });

  test('error carries message and suggestion', () => {
    const s = reduceLive(base, { type: 'error', message: 'Out of memory.', suggestion: 'Use a smaller model.' });
    expect(s.status).toBe('error');
    expect(s.error).toEqual({ message: 'Out of memory.', suggestion: 'Use a smaller model.' });
  });

  test('a very long run keeps a bounded loss series that spans the whole run', () => {
    let s: Live = { ...base, maxSteps: 1_000_000 };
    for (let i = 1; i <= 20_000; i++) s = reduceLive(s, { type: 'step', step: i * 10, loss: 1 });
    expect(s.losses.length).toBeLessThanOrEqual(MAX_LOSS_POINTS);
    expect(s.losses.length).toBeGreaterThan(MAX_LOSS_POINTS / 4);
    expect(s.losses[0].step).toBe(10);
    expect(s.losses.at(-1)!.step).toBe(200_000);
  });

  test('unknown events leave the state unchanged', () => {
    expect(reduceLive(base, { type: 'mystery' })).toBe(base);
  });
});

describe('liveFromDetail', () => {
  test('rebuilds evals and samples from a saved run', () => {
    const s = liveFromDetail({
      status: 'paused',
      settings: { train: { max_steps: 200 } },
      metrics: [
        { step: 10, train_loss: 3, val_loss: 3.1 },
        { step: 20, train_loss: 2.5, val_loss: 2.6 },
      ],
      samples: [{ step: 20, text: 'hello' }],
    });
    expect(s.status).toBe('paused');
    expect(s.maxSteps).toBe(200);
    expect(s.step).toBe(20);
    expect(s.evals).toEqual([
      { step: 10, train: 3, val: 3.1 },
      { step: 20, train: 2.5, val: 2.6 },
    ]);
    expect(s.samples).toEqual([{ step: 20, text: 'hello' }]);
    expect(s.losses).toEqual([]);
    expect(s.error).toBeNull();
  });
});

describe('timeLeftSeconds', () => {
  test('remaining tokens divided by speed', () => {
    expect(timeLeftSeconds({ ...base, step: 40, tokensPerSec: 1280 }, 4, 32)).toBe(6);
  });
  test('null without speed', () => {
    expect(timeLeftSeconds({ ...base, step: 40 }, 4, 32)).toBeNull();
  });
});

describe('schedule', () => {
  test('short and long runs', () => {
    expect(schedule(60)).toEqual({ eval_every: 10, sample_every: 10, checkpoint_every: 50 });
    expect(schedule(20000)).toEqual({ eval_every: 400, sample_every: 1000, checkpoint_every: 1000 });
  });
});

describe('finetuneSteps', () => {
  test('three passes over the conversations, kept between 100 and 2000', async () => {
    const { finetuneSteps } = await import('../../src/renderer/workshop/training');
    expect(finetuneSteps(150, 4)).toBe(113); // round(112.5)
    expect(finetuneSteps(10, 4)).toBe(100);
    expect(finetuneSteps(15000, 4)).toBe(2000);
  });
});
