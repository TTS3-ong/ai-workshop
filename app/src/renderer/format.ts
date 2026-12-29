const GB = 1024 ** 3;

export function formatGB(bytes: number | null | undefined): string {
  if (!bytes) return 'unknown';
  const gb = bytes / GB;
  return `${gb >= 100 ? Math.round(gb) : gb.toFixed(1)} GB`;
}

/** 11_000_000 -> "11M", 1_860_000 -> "1.9M", 1_200_000_000 -> "1.2B" */
export function formatParams(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  const m = n / 1e6;
  return `${m < 10 ? m.toFixed(1) : Math.round(m)}M`;
}

/** 1_100_000 -> "1.1 MB", 2_048 -> "2 KB" (decimal units, like file managers on macOS and Linux). */
export function formatBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(n / 1e3))} KB`;
}

/** "Dec 30, 2026, 12:21 AM" */
export function shortDate(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('en', { dateStyle: 'medium', timeStyle: 'short' });
}
