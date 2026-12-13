import { describe, expect, it } from 'vitest';
// @ts-expect-error: a plain ES module script without type declarations
import { checkSha256, UV_VERSION, uvAsset } from '../../scripts/fetch-uv.mjs';

describe('fetch-uv', () => {
  it('pins uv 0.11.32', () => {
    expect(UV_VERSION).toBe('0.11.32');
  });

  it('knows the uv build for each target', () => {
    expect(uvAsset('win32', 'x64')).toEqual({
      file: 'uv-x86_64-pc-windows-msvc.zip',
      binary: 'uv.exe',
      sha256: 'acfde570451cfdb8689fa159a138ee805ba4e241c466432750302c86254b0984',
    });
    expect(uvAsset('darwin', 'arm64')).toEqual({
      file: 'uv-aarch64-apple-darwin.tar.gz',
      binary: 'uv',
      sha256: 'ed336d0ba49db8ef89b2b41fffa372ce63bd032f22a56f001c265891aec32829',
    });
    expect(uvAsset('linux', 'x64')).toEqual({
      file: 'uv-x86_64-unknown-linux-gnu.tar.gz',
      binary: 'uv',
      sha256: 'aab924fd522efd06f1c5f3b93a243864fc453132c94b2dc49f1371b528a4b967',
    });
  });

  it('refuses a target without a uv build', () => {
    expect(() => uvAsset('darwin', 'x64')).toThrow('No uv build for darwin/x64.');
  });

  it('checks the download against its checksum', () => {
    expect(() => checkSha256(Buffer.from('abc'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')).not.toThrow();
    expect(() => checkSha256(Buffer.from('abd'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')).toThrow(
      'The uv download does not match its checksum.',
    );
  });
});
