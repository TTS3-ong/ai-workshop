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

## Environment variables

| Variable | Effect |
|---|---|
| `AIW_ENGINE_PYTHON` | Development only: use this Python (with the engine installed) instead of the installed engine. |
| `AIW_TORCH_INDEX_URL` | Install PyTorch from this package index instead of the one chosen for your hardware. |
| `AIW_USER_DATA` | Use this folder for settings and data instead of the system's app-data folder. |
| `AIW_E2E` | Set to `1` by the end-to-end tests; enables test hooks in development builds. |
| `AIW_E2E_INSTALL` | Set to `1` to run the real install test (`tests/e2e/install.spec.ts`). |
