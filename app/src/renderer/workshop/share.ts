/** The file name suggested when a run is exported: its name, safe for every operating system. */
export function exportFileName(runName: string, extension: '.aiw' | '.gguf'): string {
  const safe = runName.replace(/[/\\:*?"<>|]/g, '-').trim();
  return `${safe || 'model'}${extension}`;
}

/** What the Runs view says after a successful import. */
export function importedMessage(r: { name: string; needs_model: { key: string; name: string } | null }): string {
  const base = `Imported ${r.name}. It is in the list below.`;
  return r.needs_model ? `${base} To use it, first download ${r.needs_model.name} in the fine-tuning step.` : base;
}
