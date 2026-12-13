/** The save dialog adds no extension on Linux: a file without one is hidden by the import dialog's filter. */
export function withAiwExtension(path: string): string {
  return /\.aiw$/i.test(path) ? path : `${path}.aiw`;
}
