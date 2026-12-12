import { createWriteStream, renameSync, rmSync } from 'node:fs';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import type { ReadableStream as WebReadableStream } from 'node:stream/web';

/**
 * Downloads `url` to `dest`. The data goes to `dest.part` first and is renamed
 * only when complete, so a cut-off download never looks like a finished file.
 * Any failure (network, abort, a write error such as a full disk) rejects and removes the `.part`.
 */
export async function downloadFile(
  fetchFn: typeof fetch,
  url: string,
  dest: string,
  onProgress: (received: number, total: number | null) => void,
  signal: AbortSignal,
): Promise<void> {
  const part = `${dest}.part`;
  try {
    const res = await fetchFn(url, { signal });
    if (!res.ok || !res.body) throw new Error(`The download failed (the server answered ${res.status}).`);
    const length = Number(res.headers.get('content-length'));
    const total = Number.isFinite(length) && length > 0 ? length : null;
    let received = 0;
    const progress = new Transform({
      transform(chunk: Buffer, _enc, done) {
        received += chunk.byteLength;
        onProgress(received, total);
        done(null, chunk);
      },
    });
    await pipeline(Readable.fromWeb(res.body as WebReadableStream<Uint8Array>), progress, createWriteStream(part), { signal });
    renameSync(part, dest);
  } catch (err) {
    rmSync(part, { force: true });
    throw err;
  }
}
