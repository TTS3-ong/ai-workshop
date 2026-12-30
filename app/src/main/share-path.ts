/** The save dialog adds no extension on Linux: a file without one is hidden by the import dialog's filter. */
export function withExtension(path: string, extension: '.aiw' | '.gguf'): string {
  return path.toLowerCase().endsWith(extension) ? path : `${path}${extension}`;
}
