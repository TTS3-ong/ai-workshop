# Installers and Updates Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** People download AI Workshop as a normal installer (Windows `.exe`, macOS `.dmg`, Linux `.AppImage`) from a public GitHub repository. The app tells them when a new version is out and installs it when they agree. A new version that brings a new engine updates the engine without downloading Python and PyTorch again.

**Architecture:**
- **Packaging.** `electron-builder` packages the app with two extra resources: the engine's source and a pinned `uv` binary. The app already looks for both in its resources folder (`app/src/main/paths.ts`).
- **Release builds.** A GitHub Actions workflow in the private source repository builds the installers on Windows, macOS and Linux when a version tag is pushed. It publishes them to the public repository `TTS3-ong/ai-workshop-releases`.
- **Updates.** The packaged app checks that public repository with `electron-updater`. A small controller in the main process (`updater.ts`, with an injected updater so it can be tested) drives the launcher's update banner.

**Tech Stack:**
- electron-builder 26.18.0 and electron-updater 6.8.11
- uv 0.11.32
- GitHub Actions and the `gh` command-line tool
- Existing tools: Electron 45, electron-vite, React 19, Vitest, Playwright

**Spec:** `docs/superpowers/specs/2026-12-11-ai-workshop-design.md`. This plan covers:
- §7.1: the shell installs normally (`.exe` / `.dmg` / `.AppImage`); `uv` is shipped with the app.
- §7.2 item 4: updates of the app and the engine, installed when the user agrees.
- §9: installers built with `electron-builder` in GitHub Actions; updates distributed via GitHub Releases.
- §10.2: all three operating systems.

It builds on plans 1–4. Its own task numbering starts at 1.

**Decided by the user on 2026-12-13:** the source repository stays private. Installers and update information go to a separate **public** repository, `TTS3-ong/ai-workshop-releases`, which holds only the downloads.

**Not in this plan:**
- **App icon:** Electron's default icon stays until the restyle in spec §11.
- **Code-signing certificates:** they cost money. The resulting warnings are documented in the release notes.

## Global Constraints

- **Targets:**
  - Windows x64: NSIS installer, one click, per user (no admin rights). It creates a desktop shortcut and a Start-menu shortcut named "AI Workshop".
  - macOS Apple Silicon (arm64): `.dmg`, plus a `.zip` that only exists for the update information.
  - Linux x64: `.AppImage`.
- **Artifact names:** `AI-Workshop-Setup-${version}.exe`, `AI-Workshop-${version}-arm64.dmg`, `AI-Workshop-${version}-arm64-mac.zip` and `AI-Workshop-${version}.AppImage`.
- **App identity:** `appId` `com.aiworkshop.app`, `productName` "AI Workshop", Linux executable name `ai-workshop`.
- **Versions:** the app's version lives in `app/package.json` only and becomes `0.2.0`. A release tag is `v<version>`. The release workflow refuses a tag that doesn't match.
- **Update source:** owner `TTS3-ong`, repository `ai-workshop-releases`. The download page is `https://github.com/TTS3-ong/ai-workshop-releases/releases/latest`.
- **Pinned uv 0.11.32**, with these SHA-256 checksums of the GitHub release files:
  - `uv-x86_64-pc-windows-msvc.zip`: `acfde570451cfdb8689fa159a138ee805ba4e241c466432750302c86254b0984`
  - `uv-aarch64-apple-darwin.tar.gz`: `ed336d0ba49db8ef89b2b41fffa372ce63bd032f22a56f001c265891aec32829`
  - `uv-x86_64-unknown-linux-gnu.tar.gz`: `aab924fd522efd06f1c5f3b93a243864fc453132c94b2dc49f1371b528a4b967`
- **Updates install only when the user agrees** (spec §7.2.4):
  - `autoDownload = false` and `autoInstallOnAppQuit = false`.
  - The automatic check at start only shows a banner.
- **Nothing leaves the machine without the user knowing** (spec §4). The update check is the only new network call. The launcher says "AI Workshop checks GitHub for a new version when it starts."
- **Data is never touched.** Installing, updating and uninstalling leave the data folder (models, runs, datasets, the engine's Python) alone.
- **An engine update keeps Python and PyTorch:** it runs the installer from the `engine` step. If a future engine raises its minimum PyTorch version, its update must start at the `torch` step instead. This plan does not need that.
- **No signing:**
  - macOS is signed ad hoc (`mac.identity: "-"`). Updates are not installed in the app on macOS, because Squirrel.Mac needs a real signature. The app opens the download page instead.
  - Windows and Linux updates install in the app.
- **Visual system:** keep the launcher's current look and classes (`.setup`, `.notice`, `.muted`, `.link`, `.primary`, `.error-text`). The restyle in spec §11 is a later plan.

## Review Focus

1. **Installing an update while the engine runs, possibly training.** The engine is stopped and its run checkpointed before the installer starts. The installer must actually start: the app's own `before-quit` handler, which calls `app.exit`, must not swallow electron-updater's quit. (Task 4)
2. **No network, or GitHub unreachable, at start.** The automatic check stays silent and the launcher works as usual. A check the user started says plainly that it couldn't check. (Task 4)
3. **Updating to a version with a new engine.** The engine update keeps Python and PyTorch, so it starts at the engine step. A data folder whose engine environment is gone gets the full setup instead of a retry that can never succeed. (Task 3)
4. **The app installed in a folder whose path has spaces** (Windows user names, the "AI Workshop" folder). The bundled `uv` and the engine source are found and run. (Task 2)
5. **macOS without signing.** The app never offers an in-app install that would fail there; it sends the user to the download page. (Task 4)

## File Structure

```
.github/workflows/release.yml        # tag push → draft release → 3 builds → publish
.github/release-notes.md             # download and first-start instructions per OS
app/electron-builder.json            # packaging config (targets, resources, publish)
app/scripts/fetch-uv.mjs             # downloads the pinned uv, checks its SHA-256
app/scripts/check-version.mjs        # tag must equal v<app version>
app/src/main/updater.ts              # update controller (testable, injected updater)
app/src/renderer/launcher/UpdatePanel.tsx   # update banner + "Check for updates"
app/tests/unit/fetch-uv.test.ts, check-version.test.ts, updater.test.ts
app/tests/e2e/packaged.spec.ts       # the packaged app (gated: AIW_E2E_PACKAGED=1)
app/tests/e2e/updates.spec.ts        # update flow with a fake updater
```

Modified: `app/package.json`, `app/src/main/index.ts`, `app/src/main/ipc.ts`, `app/src/preload/index.ts`, `app/src/shared/types.ts`, `app/src/renderer/launcher/Launcher.tsx`, `app/src/renderer/launcher/SetupPanel.tsx`, `app/tests/unit/ipc.test.ts`, `app/tests/e2e/launcher.spec.ts`, `app/README.md`, `.gitignore`.

---

### Task 1: The pinned uv

**Files:**
- Create: `app/scripts/fetch-uv.mjs`
- Test: `app/tests/unit/fetch-uv.test.ts`
- Modify: `app/package.json` (script `"fetch-uv": "node scripts/fetch-uv.mjs"`), `.gitignore` (`app/vendor/`, `app/dist/`)

**Interfaces:**
- Produces:
  - `UV_VERSION = '0.11.32'`
  - `uvAsset(platform: string, arch: string): { file: string; sha256: string; binary: 'uv' | 'uv.exe' }`. It covers `win32/x64`, `darwin/arm64` and `linux/x64`, and throws `Error("No uv build for <platform>/<arch>.")` for anything else.
  - `checkSha256(data: Buffer, expected: string): void`, which throws `Error("The uv download does not match its checksum.")`.
  - Running the script with no arguments fetches uv for the current platform into `app/vendor/uv/<binary>`: it downloads `https://github.com/astral-sh/uv/releases/download/0.11.32/<file>`, checks it, extracts it with `tar -xf` into a temporary folder, finds the binary wherever it sits in the archive, copies it, and on POSIX runs `chmod 755`. It prints `uv 0.11.32 → vendor/uv/<binary>`.

- [ ] **Step 1: Write the failing tests** in `tests/unit/fetch-uv.test.ts`:
  - `uvAsset('win32','x64')` is `{ file: 'uv-x86_64-pc-windows-msvc.zip', binary: 'uv.exe', sha256: 'acfde…0984' }`.
  - `darwin/arm64` and `linux/x64` map to the files and checksums in Global Constraints.
  - `uvAsset('darwin','x64')` throws "No uv build for darwin/x64."
  - `checkSha256(Buffer.from('abc'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')` passes. A wrong checksum throws the message above.
- [ ] **Step 2:** Run `cd app && npx vitest run tests/unit/fetch-uv.test.ts`. Expected: FAIL (the module is missing).
- [ ] **Step 3:** Implement `scripts/fetch-uv.mjs`. It is an ES module that exports the three names. The download-and-extract part runs only when the file is executed directly. Use `fetch` and `node:crypto`; there is no new dependency.
- [ ] **Step 4:** Run the test again. Expected: PASS. Then run `npm run fetch-uv && vendor/uv/uv --version`. Expected: `uv 0.11.32 (…)`.
- [ ] **Step 5:** Commit `build(app): fetch a pinned uv for packaging`.

### Task 2: Packaging

**Files:**
- Create: `app/electron-builder.json`, `app/tests/e2e/packaged.spec.ts`
- Modify: `app/package.json`:
  - version `0.2.0` and `"author": "AI Workshop"`
  - devDependency `electron-builder@26.18.0` and dependency `electron-updater@6.8.11`
  - script `"dist:dir": "electron-builder --linux dir --publish never"`

**Interfaces:**
- Consumes: `vendor/uv/<binary>` (Task 1); `paths.ts`, which looks for `<resources>/engine` and `<resources>/bin/uv[.exe]`.
- Produces: `electron-builder.json` with:
  - `appId`, `productName`, `"files": ["out/**/*", "package.json"]`, `"npmRebuild": false`.
  - `extraResources`:
    - from `../engine` to `engine`, with filter `["pyproject.toml", "src/**/*", "!**/__pycache__/**"]`;
    - from `vendor/uv` to `bin`.
  - `win`: `nsis` target, x64.
  - `nsis`: `oneClick: true`, `perMachine: false`, `createDesktopShortcut: "always"`, `createStartMenuShortcut: true`, `shortcutName: "AI Workshop"`, `deleteAppDataOnUninstall: false`.
  - `mac`: `dmg` and `zip`, arm64, `identity: "-"`.
  - `linux`: `AppImage`, x64, `executableName: "ai-workshop"`, `category: "Education"`.
  - The artifact names from Global Constraints.
  - `publish`: `{ "provider": "github", "owner": "TTS3-ong", "repo": "ai-workshop-releases", "releaseType": "draft" }`.

- [ ] **Step 1: Write the failing e2e test** `tests/e2e/packaged.spec.ts`. Skip it unless `AIW_E2E_PACKAGED === '1'`. It copies `dist/linux-unpacked` to `<tmp>/AI Workshop app/`, whose path has a space (Review Focus 4), and then checks:
  - `resources/bin/uv --version` prints a line starting with `uv 0.11.32`.
  - `resources/engine/pyproject.toml`, `resources/engine/src/aiw_engine/model.py` and `resources/engine/src/aiw_engine/assets/chat_basics.jsonl` exist.
  - `resources/engine/tests` and `resources/engine/.venv` don't exist, and there is no `__pycache__` anywhere under `resources/engine`.
  - Launching `<copy>/ai-workshop` with `--no-sandbox` and `AIW_USER_DATA=<tmp>/user data` shows "First-time setup" within 60 s.

  A second test is skipped unless `AIW_E2E_INSTALL === '1'` is also set. It clicks "Install engine" and expects "Engine: ready" within 20 minutes. This is a real install with the bundled uv, from a path with spaces.
- [ ] **Step 2:** Run `npm run build && AIW_E2E_PACKAGED=1 xvfb-run -a npx playwright test packaged`. Expected: FAIL, because there is no `dist/linux-unpacked`.
- [ ] **Step 3:** Add `electron-builder.json` and the `package.json` changes, then run `npm install`.
- [ ] **Step 4:** Run `npm run build && npm run fetch-uv && npm run dist:dir && AIW_E2E_PACKAGED=1 xvfb-run -a npx playwright test packaged`. Expected: 1 passed, 1 skipped. Then run it once with `AIW_E2E_INSTALL=1` as well. Expected: 2 passed (several minutes).
- [ ] **Step 5:** Run `npx electron-builder --linux AppImage --publish never`. Expected: `dist/AI-Workshop-0.2.0.AppImage` exists.
- [ ] **Step 6:** Commit `build(app): package the app with the engine and uv`.

### Task 3: Engine updates

**Files:**
- Modify: `app/src/shared/types.ts`, `app/src/main/ipc.ts`, `app/src/renderer/launcher/SetupPanel.tsx`, `app/src/renderer/launcher/Launcher.tsx`
- Test: `app/tests/unit/ipc.test.ts`, `app/tests/e2e/launcher.spec.ts`

**Interfaces:**
- Produces:
  - `LauncherState.engineUpdate: { fromStep: 'engine' | 'python' } | null`. It is non-null exactly when the engine is installed (`marker !== null`) but at another version (`marker.engineVersion !== REQUIRED_ENGINE_VERSION`) and `torch.supported`. `fromStep` is `'engine'` when `paths.venvPython` exists, otherwise `'python'`.
  - `EngineUpdate({ state, onUpdate })` in `SetupPanel.tsx`.

- [ ] **Step 1: Write the failing unit tests** in `ipc.test.ts`:
  - An old marker plus an existing venv Python gives `engineUpdate: { fromStep: 'engine' }`.
  - An old marker without the venv gives `{ fromStep: 'python' }`.
  - No marker gives `engineUpdate: null` while `needsInstall` stays true.
  - The current marker gives `null`.
- [ ] **Step 2: Write the failing e2e test** "an engine of another version is updated from the engine step" in `launcher.spec.ts`:
  - Before launch, write `<userData>/data/engine/engine.json` with `engineVersion: '0.1.0'` (otherwise valid), and an empty file at `<userData>/data/engine/.venv/bin/python`.
  - Launch without `AIW_ENGINE_PYTHON`.
  - Expect the heading "The engine needs an update", then click "Update engine".
  - Expect "Setup failed at: Installing the AI Workshop engine". It fails because the fake Python can't run, which proves the update started at the engine step and downloaded nothing.
- [ ] **Step 3:** Run `npx vitest run tests/unit/ipc.test.ts` and `npm run build && xvfb-run -a npx playwright test launcher`. Expected: both FAIL.
- [ ] **Step 4:** Implement it. When `state.engineUpdate` is set, `Launcher` shows `EngineUpdate` instead of `NeedsSetup`, and its button runs `runInstall(state.engineUpdate.fromStep)`. The copy:
  - The section has aria-label "Engine update". The heading is "The engine needs an update".
  - For `fromStep: 'engine'`: "This version of AI Workshop comes with a new engine. Python and PyTorch are kept, so this takes a minute or two. Your models and runs are not touched."
  - For `fromStep: 'python'`: "This version of AI Workshop comes with a new engine. Parts of the engine's folder are missing, so Python and PyTorch are downloaded again (a few gigabytes). Your models and runs are not touched."
  - The button is "Update engine".
- [ ] **Step 5:** Run the step 3 commands again. Expected: PASS.
- [ ] **Step 6:** Commit `feat(app): update the engine without downloading Python and PyTorch again`.

### Task 4: App updates

**Files:**
- Create: `app/src/main/updater.ts`, `app/src/renderer/launcher/UpdatePanel.tsx`, `app/tests/unit/updater.test.ts`, `app/tests/e2e/updates.spec.ts`
- Modify: `app/src/shared/types.ts`, `app/src/main/index.ts`, `app/src/preload/index.ts`, `app/src/renderer/launcher/Launcher.tsx`, `app/src/renderer/styles.css`

**Interfaces:**
- Produces in `shared/types.ts`:
  ```ts
  export type UpdateState =
    | { status: 'unsupported' }
    | { status: 'idle'; current: string }
    | { status: 'checking'; current: string }
    | { status: 'latest'; current: string }
    | { status: 'available'; current: string; version: string; canInstall: boolean }
    | { status: 'downloading'; current: string; version: string; percent: number }
    | { status: 'ready'; current: string; version: string }
    | { status: 'error'; current: string; message: string; during: 'check' | 'download' };
  ```
  `AiwApi` gains:
  - `getUpdateState(): Promise<UpdateState>`
  - `checkForUpdates(): Promise<UpdateState>`, a check the user started
  - `downloadUpdate(): Promise<void>`
  - `installUpdate(): Promise<void>`
  - `openDownloadPage(): Promise<void>`
  - `onUpdateState(cb): () => void`, on the channel `aiw:update-state`
- Produces in `main/updater.ts`:
  - `RELEASES = { owner: 'TTS3-ong', repo: 'ai-workshop-releases' }` and `DOWNLOAD_PAGE`.
  - `isNewer(candidate: string, current: string): boolean`: compares numeric x.y.z; anything else is false.
  - `UpdaterLike`: `autoDownload`, `autoInstallOnAppQuit`, `checkForUpdates(): Promise<{ updateInfo: { version: string } } | null>`, `downloadUpdate(): Promise<unknown>`, `quitAndInstall(): void`, and `on('download-progress', cb: (p: { percent: number }) => void)`.
  - `createUpdates(deps: { updater: () => UpdaterLike | null; current: string; platform: NodeJS.Platform; broadcast: (s: UpdateState) => void; beforeInstall: () => Promise<void>; openExternal: (url: string) => Promise<void> })` returns `{ state(), check(manual: boolean), download(), install(), openDownloadPage() }`.
  - Rules:
    - `updater()` returning null means `unsupported`. That covers development builds without the test hook.
    - A check sets `autoDownload` and `autoInstallOnAppQuit` to false first.
    - A `null` result, or a version that is not newer, gives `latest`.
    - A newer version gives `available`, with `canInstall = platform !== 'darwin'`.
    - A failed automatic check goes back to `idle` silently. A failed manual check gives `error` with `during: 'check'`.
    - `download()` gives `downloading` (progress events set `percent`), then `ready`, or `error` with `during: 'download'`.
    - `install()` works only from `ready`: it awaits `beforeInstall()`, then calls `quitAndInstall()`.
- Wiring in `index.ts`:
  - The packaged app uses electron-updater's `autoUpdater`. Development builds use `testHooks.updater` (a new field: `UpdaterLike | null`, set from Playwright) and otherwise null.
  - `beforeInstall` sets `quitting = true`, then awaits `handlers.shutdown()`. `quitAndInstall` then quits normally: the `before-quit` handler returns early because `quitting` is already true, so electron-updater's `quit` listener runs the installer (Review Focus 1).
  - The packaged app runs `check(false)` once after the launcher window opens.
  - `openExternal` is `shell.openExternal`.

- [ ] **Step 1: Write the failing unit tests** in `updater.test.ts`, using a fake `UpdaterLike`:
  - `isNewer('0.3.0','0.2.0')` is true; `('0.2.0','0.2.0')`, `('0.1.9','0.2.0')` and `('x','0.2.0')` are false; `('0.10.0','0.9.0')` is true.
  - With no updater, the state is `unsupported`.
  - Version `0.3.0` on win32 gives `available` with `canInstall: true`; on darwin `canInstall` is false. The same version gives `latest`.
  - A failed automatic check returns to `idle`; a failed manual check gives `error` with `during: 'check'` and the message.
  - A download emitting progress 40 passes through `downloading` with percent 40 and ends `ready`. A rejected download gives `error` with `during: 'download'`.
  - `install()` calls `beforeInstall` before `quitAndInstall`, and does nothing unless the state is `ready`.
  - `openDownloadPage()` opens `https://github.com/TTS3-ong/ai-workshop-releases/releases/latest`.
  - A check sets `autoDownload` and `autoInstallOnAppQuit` to false.
- [ ] **Step 2: Write the failing e2e tests** in `updates.spec.ts`. Use the development engine (`openWorkshop`'s launch). Through `app.evaluate`, set `__aiwTest.updater` to an inline fake that records its calls on `globalThis`.
  - **Test 1:**
    1. With the fake at `0.3.0`, click "Check for updates" and expect "Version 0.3.0 is available. You have 0.2.0."
    2. Click "Download and install". The fake emits progress 50 and resolves. Expect the progressbar "Update download", then "Version 0.3.0 is ready to install. AI Workshop will close, install it and start again."
    3. Click "Restart and install". Expect, through `app.evaluate`, that the fake's `quitAndInstall` was called and the engine process had already exited before that call (`__aiwTest.enginePid()` is undefined at that moment, recorded by the fake).
  - **Test 2:** with the fake at `0.2.0`, "Check for updates" shows "You have the latest version (0.2.0)."
  - **Test 3:** a fake whose check rejects with "offline" shows "Couldn't check for updates: offline".
- [ ] **Step 3:** Run `npx vitest run tests/unit/updater.test.ts` and `npm run build && xvfb-run -a npx playwright test updates`. Expected: FAIL.
- [ ] **Step 4:** Implement it. `UpdatePanel` sits at the top of the launcher body in every launcher state, including setup and setup failure, because an update may be the fix. Its copy:
  - **available**, when it can install: "Version {v} is available. You have {current}." with the button "Download and install".
  - **available**, when it can't install (macOS): that text, plus "Download the new version and replace the app with it." with the button "Open the download page".
  - **downloading:** "Downloading version {v}…" with a `<progress aria-label="Update download" max=100>`.
  - **ready:** "Version {v} is ready to install. AI Workshop will close, install it and start again." with the button "Restart and install".
  - **error:** during a check, "Couldn't check for updates: {message}"; during a download, "The update could not be downloaded: {message}" with the button "Try again", which downloads again.
  - **Links row:** the "Check for updates" link sits next to "Re-check hardware" and shows "Checking for updates…" while busy. After a manual check it shows "You have the latest version ({current})." Development builds without a fake show "Updates are only available in the installed app."
  - **Disclosure:** the packaged app always shows the muted line "AI Workshop checks GitHub for a new version when it starts."
- [ ] **Step 5:** Run the step 3 commands again, plus the existing `launcher` e2e. Expected: PASS.
- [ ] **Step 6:** Commit `feat(app): check for updates and install them when the user agrees`.

### Task 5: Release workflow

**Files:**
- Create: `.github/workflows/release.yml`, `.github/release-notes.md`, `app/scripts/check-version.mjs`, `app/tests/unit/check-version.test.ts`
- Modify: `app/README.md` (a "Release a new version" section)

**Interfaces:**
- Produces:
  - `tagMatches(tag: string, version: string): boolean`.
  - `node scripts/check-version.mjs <tag>` exits 0 when the tag is `v` plus `app/package.json`'s version. Otherwise it prints "Tag {tag} does not match the app version {version} in app/package.json." and exits 1.
- The workflow, triggered by `push` of tags `v*`, with `permissions: contents: read` and env `RELEASES_REPO: TTS3-ong/ai-workshop-releases`. Every `gh` and publish step uses `GH_TOKEN: ${{ secrets.RELEASES_TOKEN }}`.
  1. **draft** (ubuntu-latest):
     - check out, run `check-version.mjs "$GITHUB_REF_NAME"` in `app/`;
     - run `gh release create "$GITHUB_REF_NAME" --repo "$RELEASES_REPO" --draft --title "AI Workshop ${GITHUB_REF_NAME#v}" --notes-file .github/release-notes.md`.
  2. **build** (needs draft):
     - matrix `{ os: windows-latest, platform: win }`, `{ os: macos-latest, platform: mac }`, `{ os: ubuntu-latest, platform: linux }`, all with working directory `app`;
     - check out, `actions/setup-node@v4` with Node 22 and an npm cache on `app/package-lock.json`;
     - run `npm ci`, `npm run build`, `npm run fetch-uv`, then `npx electron-builder --${{ matrix.platform }} --publish always`. This uploads to the draft.
  3. **publish** (needs build): `gh release edit "$GITHUB_REF_NAME" --repo "$RELEASES_REPO" --draft=false`. If any build fails, the draft stays unpublished and nobody sees half a release.
- `release-notes.md` says which file to download for each system and what the first start looks like:
  - **Windows:** `AI-Workshop-Setup-<version>.exe`. If Windows says "Windows protected your PC", click "More info", then "Run anyway".
  - **macOS (Apple Silicon):** `AI-Workshop-<version>-arm64.dmg`. Drag the app into Applications. If macOS says it can't check the app, open System Settings → Privacy & Security and click "Open Anyway".
  - **Linux:** `AI-Workshop-<version>.AppImage`. Make it executable (`chmod +x`) and run it.
  - **On every system:** the first start downloads Python and PyTorch (a few gigabytes) into the app's data folder.

- [ ] **Step 1: Write the failing tests** in `check-version.test.ts`: `tagMatches('v0.2.0','0.2.0')` is true; `('0.2.0','0.2.0')` and `('v0.2.1','0.2.0')` are false.
- [ ] **Step 2:** Run `npx vitest run tests/unit/check-version.test.ts`. Expected: FAIL.
- [ ] **Step 3:** Implement the script, the workflow, the release notes, and the README section. The section covers bumping `app/package.json`, committing, pushing the `v<version>` tag, the `RELEASES_TOKEN` secret, and where the installers appear.
- [ ] **Step 4:** Run the test again. Expected: PASS. Run `node scripts/check-version.mjs v0.2.0`, which exits 0, and `node scripts/check-version.mjs v9.9.9`, which exits 1 with the message. Lint the workflow with actionlint 1.7.x (the release binary from `github.com/rhysd/actionlint`): `actionlint .github/workflows/release.yml`. Expected: no output.
- [ ] **Step 5:** Run the whole suite:
  - `cd engine && uv run pytest -q`
  - `cd app && npm test && npm run typecheck && npm run build && xvfb-run -a npm run e2e`
  - `npm run fetch-uv && npm run dist:dir && AIW_E2E_PACKAGED=1 xvfb-run -a npx playwright test packaged`

  Expected: all pass.
- [ ] **Step 6:** Commit `ci: build installers and publish them to the public releases repository`, then push.

## After merge: the first release

This runs only after the branch is merged into main, and only after the user has done the two GitHub steps below. These steps can't be done from this session.

**The user's steps:**
1. On GitHub, create the **public** repository `ai-workshop-releases` under the `TTS3-ong` account, with "Add a README file" ticked. A release needs a first commit to attach its tag to.
2. Create a **fine-grained personal access token** with repository access limited to `ai-workshop-releases` and the permission **Contents: Read and write**. In the `ai-workshop` repository, save it under Settings → Secrets and variables → Actions as the secret `RELEASES_TOKEN`. Never paste it into the chat.

**Then, from this session:**
1. Tag main as `v0.2.0` and push the tag.
2. Watch the run with `gh run watch` until it finishes. Expected: draft, the three builds, and publish all succeed.
3. Check the public release's files. Expected: the `.exe`, `.dmg`, mac `.zip`, `.AppImage`, `latest.yml`, `latest-mac.yml` and `latest-linux.yml`.
4. Give the user the download link. The installers can only be tried on Windows and macOS by the user (spec §10.2).
