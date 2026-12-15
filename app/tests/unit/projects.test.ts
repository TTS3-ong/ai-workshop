import { describe, expect, test } from 'vitest';
import { canUpgrade, groupProjects, upgradeName, type VersionRow } from '../../src/renderer/workshop/project-list';

const run = (over: Partial<VersionRow>): VersionRow => ({
  id: 'x', name: 'x', status: 'finished', created_at: '2026-12-01T10:00:00', has_checkpoint: true,
  kind: 'pretrain', project: 'x', version: 1, grown_from: null, ...over,
});

describe('groupProjects', () => {
  test('versions of one project are listed in order, under the first version\'s name', () => {
    const runs = [
      run({ id: 'b', name: 'S GPT 2', project: 'a', version: 2, grown_from: 'a', created_at: '2026-12-02T10:00:00' }),
      run({ id: 'a', name: 'S GPT', project: 'a', version: 1 }),
    ];
    const [p] = groupProjects(runs);
    expect(p.name).toBe('S GPT');
    expect(p.versions.map((v) => v.id)).toEqual(['a', 'b']);
  });

  test('the project worked on last comes first', () => {
    const runs = [
      run({ id: 'a', project: 'a', created_at: '2026-12-01T10:00:00' }),
      run({ id: 'c', project: 'c', created_at: '2026-12-03T10:00:00' }),
      run({ id: 'b', project: 'a', version: 2, created_at: '2026-12-04T10:00:00' }),
    ];
    expect(groupProjects(runs).map((p) => p.id)).toEqual(['a', 'c']);
  });

  test('fine-tunes are not project versions', () => {
    expect(groupProjects([run({ id: 'f', kind: 'chat', project: null, version: null })])).toEqual([]);
  });

  test('when the first version was deleted, the oldest one left names the project', () => {
    const [p] = groupProjects([run({ id: 'b', name: 'S GPT 2', project: 'a', version: 2 })]);
    expect(p.name).toBe('S GPT 2');
  });
});

describe('upgrades', () => {
  test('the next version is named after the project', () => {
    const [p] = groupProjects([run({ id: 'a', name: 'S GPT', project: 'a' }), run({ id: 'b', project: 'a', version: 2 })]);
    expect(upgradeName(p)).toBe('S GPT 3');
  });

  test('only a trained version that is not training can be upgraded', () => {
    expect(canUpgrade(run({}))).toBe(true);
    expect(canUpgrade(run({ has_checkpoint: false }))).toBe(false);
    expect(canUpgrade(run({ status: 'running' }))).toBe(false);
  });
});
