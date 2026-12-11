import { createWriteStream, renameSync, rmSync } from 'node:fs';
import { once } from 'node:events';

/**
 * Downloads `url` to `dest`. The data goes to `dest.part` first and is renamed
 * only when complete, so a cut-off download never looks like a finished file.
 */
export async function downloadFile(
  fetchFn: typeof fetch,
  url: string,
  dest: string,
  onProgress: (received: number, total: number | null) => void,
  signal: AbortSignal,
): Promise<void> {
  const part = `${dest}.part`;
  let out: ReturnType<typeof createWriteStream> | null = null;
  try {
    const res = await fetchFn(url, { signal });
    if (!res.ok || !res.body) throw new Error(`The download failed (the server answered ${res.status}).`);
    const length = Number(res.headers.get('content-length'));
    const total = Number.isFinite(length) && length > 0 ? length : null;
    out = createWriteStream(part);
    let received = 0;
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      received += value.byteLength;
      if (!out.write(value)) await once(out, 'drain');
      onProgress(received, total);
    }
    out.end();
    await once(out, 'finish');
    out = null;
    renameSync(part, dest);
  } catch (err) {
    if (out) {
      out.destroy();
      await once(out, 'close').catch(() => {});
    }
    rmSync(part, { force: true });
    throw err;
  }
}
