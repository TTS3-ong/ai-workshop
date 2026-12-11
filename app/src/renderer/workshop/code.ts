/** The source of one top-level Python class, so the Learn panel can show the engine's real code. */
export function extractPythonClass(source: string, name: string): string | null {
  const lines = source.split('\n');
  const start = lines.findIndex((l) => new RegExp(`^class ${name}\\b[(:]`).test(l));
  if (start < 0) return null;
  let end = start + 1;
  while (end < lines.length && (lines[end].trim() === '' || /^\s/.test(lines[end]))) end++;
  while (end > start + 1 && lines[end - 1].trim() === '') end--;
  return lines.slice(start, end).join('\n');
}
