# OpenCode-Style Look Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restyle both windows (launcher and workshop) in the style of OpenCode's website: near-black, white and grey, monospaced headings and navigation, square white buttons, flat cards, `[x]` / `[-]` / `[ ]` marks in the workshop path.

**Architecture:** The look lives in one stylesheet (`app/src/renderer/styles.css`) driven by CSS variables in `:root`, plus colours baked into four SVG explanation pictures. The palette is swapped there, amber and rounded corners are removed, IBM Plex Mono is bundled the way IBM Plex Sans already is, and the workshop path gets a small pure function for its marks.

**Tech Stack:** React 19, plain CSS, `@fontsource/ibm-plex-mono`, Vitest (node environment, reads source files), Playwright `_electron`.

**Spec:** `docs/superpowers/specs/2026-12-13-opencode-look-design.md`

## Global Constraints

- Only the style changes: no behaviour change, no text change, except the workshop sidebar heading, which reads `ai workshop` (as in the approved sketch).
- Palette (`:root` in `styles.css`), exact values:
  `--ink: #0a0a0a` (background), `--panel: #141414` (cards, panels, chart surface), `--raise: #222222` (filled highlights that were amber-dim), `--line: #2e2e2e` (borders), `--text: #f2f2f2`, `--muted: #8f8f8f`, `--dim: #5e5e5e` (locked steps only), `--error: #ec7d6e`. `--amber` and `--amber-dim` are deleted.
- Main button: background `#ffffff`, text `#000000`, hover background `#d9d9d9`. Other buttons: `var(--ink)` background, 1px `var(--line)` border.
- No rounded corners: every `border-radius` in `styles.css` is `0`, and no SVG `rx` above 0 in `app/src/renderer`. Chart point markers (`<circle>`) stay round.
- None of the old colours anywhere in `app/src/renderer`: `#151b26 #1d2533 #2b3546 #e7eaf0 #8d97a8 #f0b54a #5a4a2a #cdd3dd #f5c46b #1a1407`, nor the word `amber`.
- Keyboard focus: `outline: 2px solid var(--text)`. Native controls (`progress`, range, checkbox) use `accent-color: var(--text)`. `color-scheme: dark` stays.
- Fonts: `--mono: 'IBM Plex Mono', ui-monospace, monospace` for headings (h1–h3), buttons, the workshop path, labels (`h2` section labels, `dt`, `th`, `label`), numbers and code/samples. `--sans: 'IBM Plex Sans', system-ui, sans-serif` stays the root font for running text (paragraphs, list items, explanation text, chat bubbles, text areas). Weights 400, 500, 600 of both are bundled.
- Section labels (`h2` in the launcher, `.learn h3`): small, `var(--muted)`, mono, sentence case — no `text-transform`.
- Training graph colours (`SERIES_COLORS` in `LossChart.tsx`) stay as they are: the dataviz validator passes all checks against `#141414` (dark mode; worst adjacent CVD ΔE 10.1).
- Commit messages end with the session's attribution lines.

## Review Focus

1. A disabled main button (white) must still look disabled: the opacity rule must apply to it too, and its text stays black.
2. Locked steps in the path must look different from open ones (`--dim` title), while the reason text under them stays readable (`--muted`).
3. The wider monospaced font must not make the 252px sidebar overflow sideways (long step names and notes wrap).
4. The highlights that were amber (chat-format `mark`, tokenizer alternating boxes, generate bars, the "× layers" frame) must still stand out from their surroundings.
5. Native controls (select, range, checkbox, progress bar) must render dark, not as light OS widgets.

---

### Task 1: Colours and square corners

**Files:**
- Modify: `app/src/renderer/styles.css`
- Modify: `app/src/renderer/workshop/DataStep.tsx`, `TokenizerStep.tsx`, `TransformerDiagram.tsx`, `GenerateStep.tsx`
- Create: `app/tests/unit/look.test.ts`

**Interfaces:**
- Produces: the `:root` variables listed in Global Constraints (Tasks 2 and 3 use `--text`, `--muted`, `--dim`, `--line`, `--panel`, `--ink`).

- [ ] **Step 1: Write the failing tests** in `app/tests/unit/look.test.ts`. They read files with `readFileSync` relative to the app folder. A helper `rootVars(css): Record<string,string>` parses the `:root { … }` block; `contrast(a, b)` is the WCAG ratio of two hex colours; `rendererFiles()` lists every `.css`, `.ts`, `.tsx` under `src/renderer`.

```ts
test('the palette is near-black, white and grey', () => {
  expect(rootVars(css)).toMatchObject({
    '--ink': '#0a0a0a', '--panel': '#141414', '--raise': '#222222', '--line': '#2e2e2e',
    '--text': '#f2f2f2', '--muted': '#8f8f8f', '--dim': '#5e5e5e', '--error': '#ec7d6e',
  });
  expect(css).toMatch(/color-scheme:\s*dark/);
});
test('text stays readable on every surface', () => {
  const v = rootVars(css);
  for (const fg of ['--text', '--muted']) for (const bg of ['--ink', '--panel', '--raise'])
    expect(contrast(v[fg], v[bg])).toBeGreaterThanOrEqual(4.5);
  for (const bg of ['--ink', '--panel']) expect(contrast(v['--error'], v[bg])).toBeGreaterThanOrEqual(4.5);
  expect(contrast('#000000', '#ffffff')).toBeGreaterThanOrEqual(4.5);
});
test('amber and the old blue-grey colours are gone', () => {
  for (const f of rendererFiles()) {
    const s = readFileSync(f, 'utf8').toLowerCase();
    expect(s, f).not.toContain('amber');
    for (const old of OLD_COLOURS) expect(s, `${f} ${old}`).not.toContain(old);
  }
});
test('nothing has rounded corners', () => {
  for (const m of css.matchAll(/border(-[a-z]+)*-radius:\s*([^;]+);/g)) expect(m[2].trim()).toBe('0');
  for (const f of rendererFiles()) for (const m of readFileSync(f, 'utf8').matchAll(/\brx=\{?"?([\d.]+)/g)) expect(Number(m[1]), f).toBe(0);
});
test('the main button is white with black text and still dims when disabled', () => {
  expect(rule(css, 'button.primary')).toMatch(/background:\s*#ffffff/);
  expect(rule(css, 'button.primary')).toMatch(/color:\s*#000000/);
  expect(css).toMatch(/button:disabled\s*\{[^}]*opacity:/);
});
test('the old highlights still stand out', () => {
  expect(rule(css, 'mark')).toMatch(/background:\s*var\(--raise\)/);
});
```

`rule(css, selector)` returns the declarations of the first rule whose selector list is exactly `selector`. `OLD_COLOURS` is the list from Global Constraints.

- [ ] **Step 2: Run to see them fail**

Run: `cd app && npx vitest run tests/unit/look.test.ts`
Expected: FAIL — palette values differ, `amber` found, radii above 0.

- [ ] **Step 3: Restyle `styles.css`.** Set the `:root` palette; delete `--amber`/`--amber-dim`. Replace each amber use by its role: marks of "current"/"selected"/"running" → `var(--text)`; amber-dim fills (chat-format `mark`, user chat bubble, `.train-loop .num`) → `var(--raise)`; amber borders/dashes → `var(--muted)`; `.warn-text` → `var(--text)`; `accent-color` → `var(--text)`; focus outline → `var(--text)`. `.learn p` colour → `#c8c8c8`. Set every `border-radius` to `0` (including the chat bubbles' per-corner radii). Main button and other buttons as in Global Constraints. Disabled stays `opacity: 0.45`.

- [ ] **Step 4: Redraw the four pictures** with the palette's hex values (SVG attributes, so literal hex): boxes `#222222`, highlighted boxes `#2e2e2e` with a `#f2f2f2` 1px stroke, text `#f2f2f2`, secondary text `#8f8f8f`, the 10 % slice and the generate bars `#f2f2f2`, the "× layers" dashed frame and its label `#8f8f8f`, tokenizer alternating boxes `#222222` / `#2e2e2e` with ids in `#f2f2f2`. All `rx` → `0`.

- [ ] **Step 5: Run the tests**

Run: `cd app && npx vitest run tests/unit/look.test.ts && npm run typecheck`
Expected: PASS, typecheck clean.

- [ ] **Step 6: Commit** — `git commit -m "feat(app): near-black, white and grey, with square corners"`

### Task 2: Monospaced font

**Files:**
- Modify: `app/package.json` (add `@fontsource/ibm-plex-mono`, same major as `@fontsource/ibm-plex-sans`), `app/src/renderer/main.tsx`, `app/src/renderer/styles.css`
- Create: `app/tests/e2e/look.spec.ts`

**Interfaces:**
- Consumes: Task 1's palette.
- Produces: `--mono` and `--sans` CSS variables.

- [ ] **Step 1: Write the failing e2e test** `app/tests/e2e/look.spec.ts`, using `launchApp()` (fresh machine, so the setup screen with "Install engine" shows):

```ts
test('the launcher has the new look', async () => {
  const { app, launcher } = await launchApp();
  const install = launcher.getByRole('button', { name: 'Install engine' });
  await expect(install).toBeVisible({ timeout: 30_000 });
  await launcher.evaluate(() => document.fonts.ready);
  const style = (sel: string) => launcher.locator(sel).first().evaluate((e) => {
    const s = getComputedStyle(e); return { font: s.fontFamily, bg: s.backgroundColor, color: s.color, radius: s.borderRadius };
  });
  expect((await style('body')).bg).toBe('rgb(10, 10, 10)');
  expect((await style('h1')).font).toMatch(/^"?IBM Plex Mono/);
  expect((await style('.tagline')).font).toMatch(/^"?IBM Plex Sans/);
  expect(await install.evaluate((e) => getComputedStyle(e).fontFamily)).toMatch(/^"?IBM Plex Mono/);
  expect(await install.evaluate((e) => [getComputedStyle(e).backgroundColor, getComputedStyle(e).color, getComputedStyle(e).borderRadius]))
    .toEqual(['rgb(255, 255, 255)', 'rgb(0, 0, 0)', '0px']);
  expect(await launcher.evaluate(() => document.fonts.check('600 16px "IBM Plex Mono"'))).toBe(true);
  await app.close();
});
```

(The body background check also needs `body { background: var(--ink) }` or the root background to be the computed body colour; read the `html` element instead if the background stays on `:root`.)

- [ ] **Step 2: Build and run to see it fail**

Run: `cd app && npm run build && xvfb-run -a npx playwright test tests/e2e/look.spec.ts --trace off`
Expected: FAIL — the heading font is IBM Plex Sans.

- [ ] **Step 3: Bundle and apply the font.** `npm install @fontsource/ibm-plex-mono`; import its `400.css`, `500.css`, `600.css` in `main.tsx` next to the Plex Sans imports. In `styles.css` define `--mono` and `--sans`, keep the root on `--sans`, and set `font-family: var(--mono)` on the elements listed in Global Constraints; replace the existing literal `'IBM Plex Mono', …` / `'IBM Plex Sans', …` declarations with the variables. `h2` section labels: 13px, `var(--muted)`, weight 500.

- [ ] **Step 4: Build and run**

Run: `cd app && npm run build && xvfb-run -a npx playwright test tests/e2e/look.spec.ts --trace off && npx vitest run tests/unit/look.test.ts`
Expected: PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat(app): monospaced headings, buttons and labels"`

### Task 3: Workshop path with checkbox marks

**Files:**
- Create: `app/src/renderer/workshop/path-mark.ts`
- Modify: `app/src/renderer/workshop/Workshop.tsx`, `app/src/renderer/styles.css`
- Test: `app/tests/unit/look.test.ts`, `app/tests/e2e/workshop-shell.spec.ts`

**Interfaces:**
- Consumes: Task 1's `--text`, `--muted`, `--dim`; Task 2's `--mono`.
- Produces: `export function pathMark(current: boolean, done: boolean): '[-]' | '[x]' | '[ ]'`.

- [ ] **Step 1: Write the failing tests.** Unit, in `look.test.ts`:

```ts
test('the path marks the current step, finished steps and the rest', () => {
  expect(pathMark(true, false)).toBe('[-]');
  expect(pathMark(true, true)).toBe('[-]');
  expect(pathMark(false, true)).toBe('[x]');
  expect(pathMark(false, false)).toBe('[ ]');
});
```

e2e, in `workshop-shell.spec.ts`, inside the existing test right after the step-button loop (the button names keep their `^1 Data` form, so the marks are `aria-hidden`):

```ts
const mark = (n: string) => nav.getByRole('listitem').filter({ hasText: n }).locator('.mark');
await expect(mark('Data')).toHaveText('[-]');
await expect(mark('Tokenizer')).toHaveText('[ ]');
await expect(w.getByRole('heading', { level: 1, name: 'ai workshop' })).toBeVisible();
const color = (n: string) => nav.getByRole('listitem').filter({ hasText: n }).locator('.title').evaluate((e) => getComputedStyle(e).color);
expect(await color('Tokenizer')).toBe('rgb(94, 94, 94)'); // locked: --dim
expect(await color('Data')).toBe('rgb(242, 242, 242)'); // current: --text
expect(await nav.evaluate((e) => e.scrollWidth <= e.clientWidth)).toBe(true);
await expect(nav.getByRole('button', { name: /^Runs/ }).locator('.mark')).toHaveText('[ ]');
```

- [ ] **Step 2: Run to see them fail**

Run: `cd app && npx vitest run tests/unit/look.test.ts` and `npm run build && xvfb-run -a npx playwright test tests/e2e/workshop-shell.spec.ts --trace off`
Expected: FAIL — `path-mark` missing; no `.mark` elements.

- [ ] **Step 3: Implement.** `pathMark` in `path-mark.ts`. In `Workshop.tsx`: the sidebar `h1` text becomes `ai workshop`; each step button starts with `<span className="mark" aria-hidden="true">{pathMark(p.key === current, !!choice)}</span>` before the `.num` span; the Runs link starts with `<span className="mark" aria-hidden="true">{pathMark(current === 'runs', false)}</span>`. In `styles.css`: drop the circle `.num` and the joining `ol::before` line; `.path` buttons in `var(--mono)`, a grid of mark, number and title with the note below; `.mark` and `.num` `var(--muted)`; current step and Runs link when current: title `var(--text)` weight 600; locked title `var(--dim)`; notes `var(--muted)` and allowed to wrap; the Runs link square with a `var(--line)` border.

- [ ] **Step 4: Run**

Run: `cd app && npx vitest run tests/unit/look.test.ts && npm run typecheck && npm run build && xvfb-run -a npx playwright test tests/e2e/workshop-shell.spec.ts tests/e2e/workshop.spec.ts --trace off`
Expected: PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat(app): workshop path as a checkbox list"`

- [ ] **Step 6: Whole suite**

Run: `cd engine && uv run pytest -q`, then `cd app && npm test && npm run typecheck && npm run build && xvfb-run -a npx playwright test --trace off` (kill leftover engines afterwards with `pkill -f 'aiw_engin[e] --port'`).
Expected: all pass (e2e: the previous 41 plus the new look test, 3 skipped).
