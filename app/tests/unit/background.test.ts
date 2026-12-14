import { EventEmitter } from 'node:events';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { hideOnClose, trayIconPath, trayMenu } from '../../src/main/background';

function fakeWindow() {
  const w = Object.assign(new EventEmitter(), { hide: vi.fn() });
  const close = () => {
    const e = { preventDefault: vi.fn() };
    w.emit('close', e);
    return e;
  };
  return { w, close };
}

describe('hideOnClose', () => {
  it('hides the window instead of closing it', () => {
    const { w, close } = fakeWindow();
    hideOnClose(w, () => false);
    const e = close();
    expect(e.preventDefault).toHaveBeenCalled();
    expect(w.hide).toHaveBeenCalled();
  });

  it('lets the window close while the app quits', () => {
    const { w, close } = fakeWindow();
    hideOnClose(w, () => true);
    const e = close();
    expect(e.preventDefault).not.toHaveBeenCalled();
    expect(w.hide).not.toHaveBeenCalled();
  });
});

describe('trayMenu', () => {
  it('offers opening and quitting the app', () => {
    const open = vi.fn();
    const quit = vi.fn();
    const items = trayMenu({ open, quit });
    expect(items.map((i) => i.label)).toEqual(['Open AI Workshop', 'Quit AI Workshop']);
    (items[0].click as () => void)();
    expect(open).toHaveBeenCalled();
    (items[1].click as () => void)();
    expect(quit).toHaveBeenCalled();
  });
});

describe('trayIconPath', () => {
  it('uses the icon shipped with the installed app', () => {
    expect(trayIconPath(true, '/res', '/app')).toBe(join('/res', 'icon.png'));
  });

  it('uses the build icon in development', () => {
    expect(trayIconPath(false, '/res', '/app')).toBe(join('/app', 'build', 'icon.png'));
  });
});
