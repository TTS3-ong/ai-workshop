# Logo and animations — design

Approved by the user on 2026-12-13 ("sounds right, run with it").

## Intent

The app has no logo of its own (installers, taskbar, Dock and shortcut show
Electron's default icon) and nothing on screen moves. The user wants a logo
and some animations. The black, white and grey look from v0.3.0 stays.

## Goals

- **A logo of the app's own:** a square `[ai]` mark, white on black, in the
  monospaced terminal style. Used as the app icon on Windows (installer,
  taskbar, shortcut), macOS (Dock) and Linux, and shown next to the name in the
  launcher header and the workshop sidebar.
- **A few animations, each with a purpose:**
  1. When the launcher opens, the name "AI Workshop" types itself out once,
     with a blinking block cursor after it.
  2. Changing steps in the workshop fades the new step in (about 0.15 s).
  3. While the engine is set up, the current step line shows a small moving
     bar.
  4. During training, the loss line draws itself as new values arrive.
  5. Main buttons briefly invert (black with white text) when clicked.
- Everything that moves stays still when the system asks for less motion
  (`prefers-reduced-motion`).

## Non-goals

- No change to colours, fonts or layout beyond the logo.
- No other animations than the five above.

## Anti-goals

- Anything that looks like OpenCode's logo, name or artwork.
- Animations that slow the user down or hide content while they run: screen
  readers and tests always get the full name at once.

## Approaches

1. **CSS animations plus a small typing effect in React, logo as SVG
   (chosen).** One SVG drawn once, used inline in the app and rendered to a
   PNG for the app icon; the build tool makes the Windows and macOS icon files
   from that PNG.
2. **An animation library.** More than five small effects need; adds a
   dependency.
3. **Hand-drawn icon files per system.** Three files to keep in step instead
   of one source.

## Left to the builder

- The exact shape of the `[ai]` mark within the rules above.
- Exact timings, as long as they are short (well under a second, apart from
  the cursor blink and the moving setup bar).
