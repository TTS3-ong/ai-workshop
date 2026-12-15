/** Projects: a model trained on text and the bigger versions grown out of it. */

export interface VersionRow {
  id: string;
  name: string;
  status: 'created' | 'running' | 'paused' | 'finished' | 'error';
  created_at: string;
  has_checkpoint: boolean;
  kind?: 'pretrain' | 'chat' | 'practice' | 'open';
  project?: string | null;
  version?: number | null;
  grown_from?: string | null;
}

export interface Project<T extends VersionRow = VersionRow> {
  id: string;
  /** The name of its oldest version, e.g. "S GPT". */
  name: string;
  /** Oldest first. */
  versions: T[];
}

export function groupProjects<T extends VersionRow>(runs: T[]): Project<T>[] {
  const byId = new Map<string, T[]>();
  for (const r of runs) {
    if (!r.project || r.version == null) continue; // fine-tunes are not project versions
    byId.set(r.project, [...(byId.get(r.project) ?? []), r]);
  }
  const latest = (p: Project<T>) => p.versions.reduce((m, v) => (v.created_at > m ? v.created_at : m), '');
  return [...byId.entries()]
    .map(([id, vs]) => {
      const versions = [...vs].sort((a, b) => (a.version ?? 0) - (b.version ?? 0));
      return { id, name: versions[0].name, versions };
    })
    .sort((a, b) => latest(b).localeCompare(latest(a)));
}

/** The name the next version gets: the project's name and its number, e.g. "S GPT 2". */
export function upgradeName(p: Project): string {
  const last = Math.max(...p.versions.map((v) => v.version ?? 1));
  return `${p.name} ${last + 1}`;
}

/** A version can grow into a bigger one once it has a trained model and is not training. */
export function canUpgrade(v: VersionRow): boolean {
  return v.has_checkpoint && v.status !== 'running';
}
