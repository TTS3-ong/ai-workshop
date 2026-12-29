# AI Workshop — desktop app

The Electron app: the launcher (hardware check, first-time engine setup, settings) and the Workshop window. It starts the Python engine from `../engine` and talks to it through the main process.

## Run

```bash
npm install
npm run dev
```

On a fresh user-data folder the launcher offers **Install engine**, which downloads Python and PyTorch into the data folder. To skip that during development, point the app at an existing engine environment:

```bash
cd ../engine && uv sync && cd ../app
AIW_ENGINE_PYTHON="$PWD/../engine/.venv/bin/python" npm run dev
```

## Test

```bash
npm test                 # unit tests (Vitest)
npm run typecheck
npm run build && npm run e2e                                   # end-to-end tests (Playwright + Electron)
npm run build && AIW_E2E_INSTALL=1 npm run e2e -- install      # real first-run install, several minutes
```

The end-to-end tests use the engine environment at `../engine/.venv` (create it with `uv sync` in `../engine`). On Linux without a display, prefix the e2e commands with `xvfb-run -a`.

`phone.spec.ts` runs the phone app's page (see `../android`) in Chrome. To use another Chromium, set `CHROMIUM_PATH`.

## Environment variables

| Variable | Effect |
|---|---|
| `AIW_ENGINE_PYTHON` | Development only: use this Python (with the engine installed) instead of the installed engine. |
| `AIW_TORCH_INDEX_URL` | Install PyTorch from this package index instead of the one chosen for your hardware. |
| `AIW_USER_DATA` | Use this folder for settings and data instead of the system's app-data folder. |
| `AIW_E2E` | Set to `1` by the end-to-end tests; enables test hooks in development builds. |
| `AIW_E2E_INSTALL` | Set to `1` to run the real install test (`tests/e2e/install.spec.ts`). |
| `AIW_E2E_GPU` | Set by the end-to-end tests: pretend this graphics card was found (JSON). Development builds only. |

## Release a new version

Installers are built by GitHub Actions (`.github/workflows/release.yml`) and published as releases of this repository, [`TTS3-ong/ai-workshop`](https://github.com/TTS3-ong/ai-workshop/releases). The workflow uses GitHub's built-in token; no secret needs to be saved.

For each release:

1. Raise `version` in `app/package.json` (it is the only place the version lives) and commit.
2. Push the commit, then tag it `v<version>` and push the tag:

   ```bash
   git tag v0.3.0
   git push origin v0.3.0
   ```

   Without a local clone, open the repository's **Actions** tab, choose **Release**, then **Run workflow** on `main`. It uses the version in `app/package.json` and creates the tag when the release is published.

3. The workflow runs all tests on Windows, macOS and Linux (`.github/workflows/tests.yml`). If they pass, it checks that the tag matches `app/package.json`, creates a draft release and builds the three installers. Each built app is then started and sets up its engine. The release is published only if all of that works; otherwise the draft stays unpublished.

The installers appear at <https://github.com/TTS3-ong/ai-workshop/releases/latest>. Installed apps find the new version there when they start.
