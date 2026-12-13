# Logo and Animations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the app its own `[ai]` logo (app icon on all three systems, and next to the name in both windows) and five small animations that stay still when the system asks for less motion.

**Architecture:** One SVG source (`app/src/renderer/assets/logo.svg`) is shown inline through a `Logo` component and rendered to `app/build/icon.png` (1024×1024) by a script; electron-builder makes the Windows and macOS icon files from that PNG. The animations are CSS keyframes/transitions plus two small pure helpers (typing and line drawing) used by React components. The existing `@media (prefers-reduced-motion: reduce)` rule switches all CSS motion off; the typing helper checks the same media query.

**Tech Stack:** React 19, CSS, Playwright's Chromium (already installed, used by the icon script), electron-builder, Vitest (node; React components rendered with `react-dom/server`), Playwright `_electron`.

**Spec:** `docs/superpowers/specs/2026-12-13-logo-and-motion-design.md`

## Global Constraints

- Colours, fonts and layout stay as they are; only the logo is added.
- Logo: a square `[ai]` mark, white (`#f2f2f2`) on near-black (`#0a0a0a`), drawn with shapes (no font needed), nothing resembling OpenCode's logo.
- Exactly five animations: (1) the launcher name types out once with a blinking block cursor after it; (2) changing workshop steps fades the new step in over 0.15 s; (3) a small moving bar on the setup step line while the engine installs; (4) the loss line draws itself as new values arrive; (5) main buttons invert to black with white text while pressed.
- Timings: typing 70 ms per character ("AI Workshop" ≈ 0.8 s); fade 150 ms; button invert 120 ms; line drawing 300 ms; cursor blink 1 s steps; setup bar a 1.2 s loop.
- Under `prefers-reduced-motion: reduce` nothing moves: the full name shows at once, the cursor does not blink, and every CSS animation/transition is off (the existing global rule).
- Screen readers and tests always get the full name "AI Workshop" at once (the typed copy is `aria-hidden`).
- Commit messages end with the session's attribution lines.

## Review Focus

1. With reduced motion on, the loss line must still end fully drawn (no dash offset left behind when transitions are off).
2. When the loss chart rescales (more steps arrive, or a run is replaced by another), the line must never stay partly hidden.
3. Reopening the launcher window, or the launcher re-rendering on state updates, must not restart the typing halfway or leave the name cut off.
4. The icon must look right at small sizes (16–32 px taskbar/tray) — the mark must stay legible, not a grey blur.
5. The fade on step change must not hide content for screen readers or delay focus.

---

### Task 1: The logo and app icon

**Files:**
- Create: `app/src/renderer/assets/logo.svg`, `app/src/renderer/Logo.tsx`, `app/scripts/make-icon.mjs`, `app/build/icon.png` (generated, committed)
- Modify: `app/electron-builder.json`, `app/src/renderer/launcher/Launcher.tsx`, `app/src/renderer/workshop/Workshop.tsx`, `app/src/renderer/styles.css`, `app/package.json` (script `"icon": "node scripts/make-icon.mjs"`)
- Test: `app/tests/unit/logo.test.ts`

**Interfaces:**
- Produces: `export function Logo({ size }: { size: number }): JSX.Element` — an `aria-hidden` `<span className="logo">` holding the SVG at `size`×`size` px.

- [ ] **Step 1: Write the failing tests** in `app/tests/unit/logo.test.ts`:

```ts
test('the logo is one square SVG, white on near-black, with no text element', () => {
  const svg = readFileSync('src/renderer/assets/logo.svg', 'utf8');
  expect(svg).toMatch(/viewBox="0 0 (\d+) \1"/);
  expect(svg).toContain('#0a0a0a');
  expect(svg).toContain('#f2f2f2');
  expect(svg).not.toMatch(/<text/);
});
test('the app icon is a 1024 × 1024 PNG and every installer uses it', () => {
  const png = readFileSync('build/icon.png');
  expect(png.subarray(1, 4).toString()).toBe('PNG');
  expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([1024, 1024]);
  const cfg = JSON.parse(readFileSync('electron-builder.json', 'utf8'));
  expect(cfg.icon).toBe('build/icon.png');
});
test('the Logo component is hidden from screen readers and sized as asked', () => {
  const html = renderToStaticMarkup(createElement(Logo, { size: 28 }));
  expect(html).toContain('aria-hidden="true"');
  expect(html).toContain('class="logo"');
  expect(html).toMatch(/width:28px/);
  expect(html).toContain('<svg');
});
```

(Paths are relative to `app/`; vitest runs from there.)

- [ ] **Step 2: Run to see them fail**

Run: `cd app && npx vitest run tests/unit/logo.test.ts`
Expected: FAIL — files missing.

- [ ] **Step 3: Draw the logo and wire it up.**
  - `logo.svg`: `viewBox="0 0 64 64"`, a full `#0a0a0a` square, and `[ai]` in `#f2f2f2` built from rectangles and paths, strokes thick enough to read at 16 px (at least 4 units). No `width`/`height` attributes, so CSS sizes it.
  - `Logo.tsx`: imports the SVG with `?raw` and renders `<span className="logo" aria-hidden="true" style={{ width: size, height: size }} dangerouslySetInnerHTML={{ __html: svg }} />`; CSS makes the inner `svg` fill the span (`display: block; width: 100%; height: 100%`).
  - Launcher header: the `h1` gets `<Logo size={28} />` before the name, aligned on one line. Workshop sidebar: `<Logo size={24} />` before `ai workshop`.
  - `make-icon.mjs`: launches Playwright's Chromium (`require('playwright')` via `createRequire`), sets the page to the SVG at 1024×1024 (`deviceScaleFactor: 1`), screenshots to `build/icon.png`. Run `npm run icon` once and commit the PNG.
  - `electron-builder.json`: top-level `"icon": "build/icon.png"` and `"directories": { "output": "dist", "buildResources": "build" }`.

- [ ] **Step 4: Run the tests and look at the icon**

Run: `cd app && npx vitest run tests/unit/logo.test.ts && npm run typecheck`
Expected: PASS. Then view `build/icon.png` and a 32 px downscale of it (Playwright screenshot at 32×32) and check the mark reads as `[ai]`.

- [ ] **Step 5: Commit** — `git commit -m "feat(app): an [ai] logo for the app icon and both windows"`

### Task 2: Typing name, step fade and button invert

**Files:**
- Create: `app/src/renderer/motion.ts`, `app/src/renderer/launcher/TypedName.tsx`
- Modify: `app/src/renderer/launcher/Launcher.tsx`, `app/src/renderer/workshop/Workshop.tsx`, `app/src/renderer/styles.css`
- Test: `app/tests/unit/motion.test.ts`, `app/tests/e2e/look.spec.ts`

**Interfaces:**
- Consumes: Task 1's `Logo`.
- Produces: `export function typedText(full: string, elapsedMs: number, msPerChar = 70): string`; `export function prefersReducedMotion(): boolean` (false when `matchMedia` is missing); `export function TypedName({ text }: { text: string }): JSX.Element`.

- [ ] **Step 1: Write the failing tests.** Unit, `motion.test.ts`:

```ts
test('the name types out one character every 70 ms', () => {
  expect(typedText('AI Workshop', 0)).toBe('');
  expect(typedText('AI Workshop', 69)).toBe('');
  expect(typedText('AI Workshop', 70)).toBe('A');
  expect(typedText('AI Workshop', 350)).toBe('AI Wo');
  expect(typedText('AI Workshop', 10_000)).toBe('AI Workshop');
});
test('the typed name is hidden from screen readers, the full name is not', () => {
  const html = renderToStaticMarkup(createElement(TypedName, { text: 'AI Workshop' }));
  expect(html).toMatch(/<span class="visually-hidden">AI Workshop<\/span>/);
  expect(html).toMatch(/<span aria-hidden="true" class="typed">/);
  expect(html).toMatch(/class="cursor"/);
});
test('the step fade, the button invert and the cursor blink are CSS that reduced motion switches off', () => {
  const css = readFileSync('src/renderer/styles.css', 'utf8');
  expect(css).toMatch(/\.step-enter\s*\{[^}]*animation:\s*step-enter 150ms/);
  expect(css).toMatch(/button\.primary:active:not\(:disabled\)\s*\{[^}]*background:\s*#000000[^}]*color:\s*#ffffff/);
  expect(css).toMatch(/\.cursor\s*\{[^}]*animation:\s*blink 1s steps\(1\) infinite/);
  expect(css).toMatch(/@media \(prefers-reduced-motion: reduce\)\s*\{\s*\*\s*\{\s*transition: none !important; animation: none !important;/);
});
```

e2e, appended to `look.spec.ts` (fresh launcher, no engine):

```ts
test('the launcher name types out and then stays', async () => {
  const { app, launcher } = await launchApp();
  await expect(launcher.getByRole('heading', { name: 'AI Workshop' })).toBeVisible({ timeout: 30_000 });
  await expect(launcher.locator('h1 .typed')).toHaveText('AI Workshop', { timeout: 3_000 });
  await app.close();
});
test('with reduced motion the full name shows at once', async () => {
  const { app, launcher } = await launchApp();
  await launcher.emulateMedia({ reducedMotion: 'reduce' });
  await launcher.reload();
  await expect(launcher.locator('h1 .typed')).toHaveText('AI Workshop', { timeout: 500 });
  expect(await launcher.locator('h1 .cursor').evaluate((e) => getComputedStyle(e).animationName)).toBe('none');
  await app.close();
});
```

- [ ] **Step 2: Run to see them fail**

Run: `cd app && npx vitest run tests/unit/motion.test.ts` and `npm run build && xvfb-run -a npx playwright test tests/e2e/look.spec.ts --trace off`
Expected: FAIL — `motion` module missing; no `.typed` in the heading.

- [ ] **Step 3: Implement.**
  - `typedText`: `full.slice(0, Math.min(full.length, Math.floor(elapsedMs / msPerChar)))`.
  - `TypedName`: renders `<span class="visually-hidden">{text}</span><span aria-hidden="true" class="typed">{shown}</span><span aria-hidden="true" class="cursor"></span>`. `shown` starts as the full text when `prefersReducedMotion()`, otherwise `''`, and an effect advances it with `requestAnimationFrame` from the mount time until it is complete. It types only once per component mount: the launcher keeps it mounted across state updates.
  - Launcher `h1`: `<Logo size={28} /> <TypedName text="AI Workshop" />`.
  - Workshop: wrap the step view as `<div key={current} className="step-enter">{stepView(current)}</div>`.
  - CSS: `@keyframes step-enter { from { opacity: 0 } to { opacity: 1 } }`, `.step-enter { animation: step-enter 150ms ease-out; }`; `.cursor { display: inline-block; width: 0.6em; height: 1em; background: var(--text); vertical-align: -0.12em; margin-left: 2px; animation: blink 1s steps(1) infinite; }`, `@keyframes blink { 50% { opacity: 0 } }`; `button.primary { transition: background 120ms, color 120ms, border-color 120ms; }` and `button.primary:active:not(:disabled) { background: #000000; color: #ffffff; border-color: #ffffff; }`. Keep the existing reduced-motion rule as it is.

- [ ] **Step 4: Run**

Run: `cd app && npx vitest run tests/unit/motion.test.ts && npm run typecheck && npm run build && xvfb-run -a npx playwright test tests/e2e/look.spec.ts tests/e2e/smoke.spec.ts tests/e2e/workshop-shell.spec.ts --trace off`
Expected: PASS (the smoke test's `heading name 'AI Workshop'` still finds the heading).

- [ ] **Step 5: Commit** — `git commit -m "feat(app): typing name, step fade and pressed buttons"`

### Task 3: Setup bar and drawing loss line

**Files:**
- Modify: `app/src/renderer/motion.ts`, `app/src/renderer/launcher/SetupPanel.tsx`, `app/src/renderer/workshop/LossChart.tsx`, `app/src/renderer/styles.css`
- Test: `app/tests/unit/motion.test.ts`

**Interfaces:**
- Consumes: Task 2's `motion.ts`.
- Produces: `export function drawFrom(prevLength: number, length: number): number` — the dash offset a path starts at so only its new part draws in.

- [ ] **Step 1: Write the failing tests** in `motion.test.ts`:

```ts
test('only the new part of the loss line draws in', () => {
  expect(drawFrom(0, 300)).toBe(300);
  expect(drawFrom(200, 300)).toBe(100);
  expect(drawFrom(300, 300)).toBe(0);
  expect(drawFrom(400, 300)).toBe(0); // rescaled shorter: show it whole at once
  expect(drawFrom(NaN, 300)).toBe(0);
});
test('the setup step line shows a moving bar, hidden from screen readers', () => {
  const html = renderToStaticMarkup(
    createElement(Installing, { progress: { phase: 'running', index: 2, label: "Creating the engine's private folder", log: [] } }),
  );
  expect(html).toMatch(/<span class="busy" aria-hidden="true"><\/span>/);
  const css = readFileSync('src/renderer/styles.css', 'utf8');
  expect(css).toMatch(/\.busy::after\s*\{[^}]*animation:\s*busy 1\.2s linear infinite/);
});
test('the loss line draws over 300 ms with a dash offset transition', () => {
  const css = readFileSync('src/renderer/styles.css', 'utf8');
  expect(css).toMatch(/\.loss-chart path\.series\s*\{[^}]*transition:\s*stroke-dashoffset 300ms/);
});
```

- [ ] **Step 2: Run to see them fail**

Run: `cd app && npx vitest run tests/unit/motion.test.ts`
Expected: FAIL — `drawFrom` missing, no `.busy`.

- [ ] **Step 3: Implement.**
  - `drawFrom`: `Number.isFinite(prev) && prev >= 0 && prev < length ? length - prev : 0`, with `prev = 0` giving `length`.
  - `Installing`: a `<span className="busy" aria-hidden="true"></span>` after the step text in `.step-line`. CSS: `.busy` a 48×2 px track in `var(--line)` with `position: relative; overflow: hidden; display: inline-block; vertical-align: middle; margin-left: 10px`; `.busy::after` a 16 px `var(--text)` block moving left to right, `animation: busy 1.2s linear infinite`.
  - `LossChart`: series paths get `className="series"` and a ref per series. In a `useLayoutEffect` on `paths`, for each path: `len = el.getTotalLength()`, `from = drawFrom(prevLen[i], len)`; set `stroke-dasharray` to `${len} ${len}`, set `transition` to `none` and `stroke-dashoffset` to `from`, force a reflow (`el.getBoundingClientRect()`), then clear the inline `transition` and set `stroke-dashoffset` to `0`; store `len`. A series whose name changes starts from 0. CSS: `.loss-chart path.series { transition: stroke-dashoffset 300ms ease-out; }`. Under reduced motion the global rule removes the transition, so the line ends at offset 0 at once.

- [ ] **Step 4: Run**

Run: `cd app && npx vitest run tests/unit/motion.test.ts && npm run typecheck && npm run build && xvfb-run -a npx playwright test tests/e2e/workshop-training.spec.ts tests/e2e/launcher.spec.ts --trace off`
Expected: PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat(app): moving setup bar and a loss line that draws itself"`

- [ ] **Step 6: Whole suite**

Run: `cd engine && uv run pytest -q`, then `cd app && npm test && npm run typecheck && npm run build && xvfb-run -a npx playwright test --trace off` (afterwards `pkill -f 'aiw_engin[e] --port'`).
Expected: all pass (e2e: 42 before, plus 2 new, 3 skipped).
