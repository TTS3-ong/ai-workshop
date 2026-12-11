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
