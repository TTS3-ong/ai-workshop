# Desktop Shell and Launcher Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An Electron desktop app that opens a launcher, detects the hardware, installs the matching PyTorch build and the engine on first run, starts and stops the engine safely, shows what the machine can train, and opens the Workshop window.

**Architecture:** Electron main process (TypeScript) owns everything outside the UI: settings, hardware pre-detection, the installer (driving a `uv` binary), and the engine child process. The renderer (React) never talks to the engine directly. It calls the main process over a typed IPC bridge (`window.aiw`), and the main process forwards requests to the engine with a per-launch secret token. No browser origin ever reaches the engine. The main-process logic lives in plain modules with injected dependencies (command runner, fs paths, fetch), so Vitest can test it without Electron. Playwright drives the real app for end-to-end tests under `xvfb-run`.

**Tech Stack:** Electron 45, electron-vite, React 19, TypeScript, Vitest, Playwright (`_electron`), uv. Engine-side changes in Python with pytest.

**Spec:** `docs/superpowers/specs/2026-12-11-ai-workshop-design.md` (sections 7.1 and 7.2; 7.3 as shown in the launcher). Builds on plan 1, `docs/superpowers/plans/2026-12-11-engine-core.md` (engine API).

**Deferred to later plans:** the guided Workshop steps (plan 3; this plan opens a placeholder Workshop window); update checks and installers, plus bundling `uv` into the app (plan 5; this plan finds `uv` in the app resources or on PATH).

## Global Constraints

- The engine binds to `127.0.0.1` only. Every engine request carries the per-launch token. The engine rejects anything without it.
- The renderer has `contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`. Its only API is `window.aiw` from the preload script.
- PyTorch is installed only in the build that matches the detected hardware: CUDA for NVIDIA, the default (MPS-capable) build on Apple Silicon, CPU otherwise.
- Installer failures show which step failed, the last 40 log lines, and a Retry button. Retry continues from the failed step.
- Closing the app stops the engine gracefully (training checkpoints first, plan 1's shutdown path). It is force-killed only after 70 s.
- User-facing text is English and plain. No jargon without a one-line explanation.
- Platforms: Windows, macOS (Apple Silicon) and Linux. Path and process handling must work on all three. Only Linux is executable in this container.
- This container cannot reach `download.pytorch.org`. Tests that really install torch set `AIW_TORCH_INDEX_URL=https://pypi.org/simple`.

## Review Focus

1. **Engine crashes after start** (e.g. killed by the OS): the launcher switches to an "Engine stopped" state with a Restart button. It doesn't hang or show stale "ready". (Task 6, Task 8)
2. **The user closes the app mid-install:** the next start sees no `engine.json` marker and resumes setup. A half-built venv doesn't count as installed. (Task 5)
3. **The data folder is not writable, or is on a full disk:** settings refuse the folder with a clear message, and the installer reports the failing step. Neither crashes. (Task 3, Task 5)
4. **The engine port is taken by another program:** the app picks a free port each launch and never assumes 8765. (Task 6)
5. **Old NVIDIA driver, or Intel Mac:** the variant choice explains why ("update your NVIDIA driver to use the GPU", "Intel Macs are not supported"), offers CPU where possible, and doesn't install a build that can't load. (Task 4)

---

## File Structure

```
engine/src/aiw_engine/api.py, __main__.py, sizing.py      # Task 1 changes
app/
  package.json  electron.vite.config.ts  tsconfig*.json  vitest.config.ts  playwright.config.ts
  src/shared/types.ts          # types shared by main, preload, renderer
  src/main/index.ts            # app lifecycle, windows, quit handling
  src/main/paths.ts            # where things live (dev vs packaged)
  src/main/settings.ts         # load/save/validate settings.json
  src/main/hardware.ts         # pre-engine GPU detection + torch variant choice
  src/main/runner.ts           # CommandRunner: spawn with streamed output (injectable)
  src/main/installer.ts        # first-run setup pipeline
  src/main/engine.ts           # EngineProcess: spawn, health, request, shutdown
  src/main/ipc.ts              # IPC handlers wiring modules to the renderer
  src/preload/index.ts         # exposes window.aiw
  src/renderer/index.html, main.tsx, styles.css
  src/renderer/launcher/Launcher.tsx, HardwareCard.tsx, SetupPanel.tsx, SettingsPanel.tsx
  src/renderer/workshop/Workshop.tsx      # placeholder until plan 3
  tests/unit/*.test.ts                    # Vitest
  tests/e2e/*.spec.ts                     # Playwright + Electron
```

---

### Task 1: Engine security, shutdown and resource limits

**Files:**
- Modify: `engine/src/aiw_engine/api.py`, `engine/src/aiw_engine/__main__.py`, `engine/src/aiw_engine/sizing.py`
- Test: `engine/tests/test_api.py`, `engine/tests/test_sizing.py`, `engine/tests/test_main.py` (new)

**Interfaces:**
- Produces:
  - `create_app(data_dir: Path, allowed_origins: tuple[str, ...] = (), token: str | None = None, on_shutdown: Callable[[], None] | None = None, memory_fraction: float = 1.0) -> FastAPI`
  - Token check: when `token` is set, every HTTP request needs header `X-AIW-Token: <token>` and every WebSocket needs query `?token=<token>`. Otherwise HTTP returns 401 `{"error":"Missing or wrong engine token."}` and the WebSocket closes with code 1008.
  - `POST /shutdown` → `{"status":"shutting_down"}`, then calls `on_shutdown()`. Uvicorn's exit then runs the lifespan, which checkpoints a running job.
  - `assess(cfg, hw, batch_size, memory_fraction: float = 1.0) -> Fit`: available memory × `memory_fraction`. The reason text uses the reduced number.
  - CLI: `python -m aiw_engine --port P --data-dir D [--token T] [--allow-origin O ...] [--gpu-memory-percent N] [--cpu-threads N]`. `--gpu-memory-percent` (10–100) → `memory_fraction = N/100`, plus `torch.cuda.set_per_process_memory_fraction(N/100)` on CUDA. `--cpu-threads` → `torch.set_num_threads(N)`. The token can also come from the env var `AIW_ENGINE_TOKEN` (preferred, since command lines are visible to other processes); the flag overrides the env var.
  - `__main__.build_server(argv: list[str]) -> uvicorn.Server`: parses args and wires `on_shutdown` to `server.should_exit = True`.

- [ ] **Step 1: Write failing tests**

```python
# test_api.py
def test_token_required_when_set(tmp_path):
    with TestClient(create_app(tmp_path, token="s3cret"), base_url=BASE) as c:
        assert c.get("/health").status_code == 401
        assert c.get("/health", headers={"X-AIW-Token": "wrong"}).status_code == 401
        assert c.get("/health", headers={"X-AIW-Token": "s3cret"}).status_code == 200

def test_websocket_needs_token(tmp_path):
    with TestClient(create_app(tmp_path, token="s3cret"), base_url=BASE) as c:
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("ws://127.0.0.1/runs/x/events") as ws: ws.receive_json()
        with c.websocket_connect("ws://127.0.0.1/runs/x/events?token=s3cret"): pass

def test_shutdown_calls_hook(tmp_path):
    called = []
    with TestClient(create_app(tmp_path, on_shutdown=lambda: called.append(1)), base_url=BASE) as c:
        assert c.post("/shutdown").json() == {"status": "shutting_down"}
    assert called == [1]

# test_sizing.py
def test_memory_fraction_reduces_available():
    p = PRESETS["tiny"]
    full, half = assess(p.model_config(65), hw(8), p.batch_size), assess(p.model_config(65), hw(8), p.batch_size, 0.5)
    assert half.available_bytes == full.available_bytes // 2 and "4.0 GB" in half.reason

# test_main.py
def test_build_server_wires_flags(monkeypatch, tmp_path):
    threads = []
    monkeypatch.setattr(torch, "set_num_threads", threads.append)
    server = build_server(["--port", "1", "--data-dir", str(tmp_path), "--token", "t", "--cpu-threads", "3", "--gpu-memory-percent", "50"])
    assert server.config.host == "127.0.0.1" and threads == [3]
    server.config.app.state.request_shutdown()   # create_app stores on_shutdown here
    assert server.should_exit is True

def test_token_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AIW_ENGINE_TOKEN", "fromenv")
    server = build_server(["--port", "1", "--data-dir", str(tmp_path)])
    assert server.config.app.state.token == "fromenv"

def test_gpu_memory_percent_validated(tmp_path):
    with pytest.raises(SystemExit): build_server(["--port", "1", "--data-dir", str(tmp_path), "--gpu-memory-percent", "5"])
```

- [ ] **Step 2:** Run `cd engine && uv run pytest -q`. Expected: the new tests FAIL; the old ones still pass.
- [ ] **Step 3:** Implement. Token check is a pure ASGI middleware (like `OriginGuard`) that compares in constant time with `hmac.compare_digest`. Store `app.state.token` and `app.state.request_shutdown` (the `on_shutdown` hook, or a no-op). Pass `memory_fraction` to every `assess` call in `api.py`. Keep `build_uvicorn_config` working for the existing test, or update that test to `build_server`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(engine): token auth, graceful shutdown endpoint, resource limits`

---

### Task 2: App scaffold

**Files:**
- Create: `app/package.json`, `app/electron.vite.config.ts`, `app/tsconfig.json`, `app/tsconfig.node.json`, `app/tsconfig.web.json`, `app/vitest.config.ts`, `app/playwright.config.ts`, `app/src/main/index.ts`, `app/src/preload/index.ts`, `app/src/renderer/index.html`, `app/src/renderer/main.tsx`, `app/src/renderer/styles.css`, `app/src/shared/types.ts`
- Test: `app/tests/e2e/smoke.spec.ts`, `app/tests/unit/sanity.test.ts`

**Interfaces:**
- Produces:
  - npm scripts: `dev` (electron-vite dev), `build` (electron-vite build → `app/out/`), `test` (vitest run), `e2e` (`playwright test`; on Linux run it as `xvfb-run -a npm run e2e`), `typecheck` (`tsc --noEmit -p tsconfig.node.json && tsc --noEmit -p tsconfig.web.json`)
  - The renderer picks its view from the URL hash: `#/launcher` or `#/workshop`.
  - E2E helper `tests/e2e/launch.ts`: `launchApp(env?: Record<string,string>) -> Promise<{ app: ElectronApplication, launcher: Page }>`. It launches `out/main/index.js` with `--no-sandbox` on Linux and a fresh temp `AIW_USER_DATA` dir per test. `AIW_USER_DATA` overrides `app.getPath('userData')`, which is needed for test isolation.

- [ ] **Step 1:** Scaffold with exact dependencies: `electron@45`, `electron-vite`, `react@19`, `react-dom@19`, `@vitejs/plugin-react`, `typescript`, `vitest`, `@playwright/test`, `@types/react`, `@types/react-dom`, `@types/node`. Add `app/node_modules/` and `app/out/` to `.gitignore`. Run `cd app && npm install`. Expected: completes.
- [ ] **Step 2: Write failing tests**

```ts
// tests/e2e/smoke.spec.ts
test('launcher window opens with the app title', async () => {
  const { app, launcher } = await launchApp();
  await expect(launcher).toHaveTitle('AI Workshop');
  await expect(launcher.getByRole('heading', { name: 'AI Workshop' })).toBeVisible();
  expect(await launcher.evaluate(() => typeof (window as any).aiw)).toBe('object');
  expect(await launcher.evaluate(() => typeof (window as any).require)).toBe('undefined');
  await app.close();
});
// tests/unit/sanity.test.ts — imports src/shared/types.ts and asserts a constant APP_NAME === 'AI Workshop'
```

- [ ] **Step 3:** Run `npm run build && xvfb-run -a npm run e2e` and `npm test`. Expected: FAIL (no window and title yet / no `APP_NAME`).
- [ ] **Step 4:** Implement the main process: create a launcher window 560×720, not resizable, title "AI Workshop", with secure `webPreferences` (Global Constraints). The preload exposes an empty `window.aiw = { version }` for now. The renderer shows the heading "AI Workshop".
- [ ] **Step 5:** Run the tests again, plus `npm run typecheck`. Expected: all pass.
- [ ] **Step 6:** Commit: `feat(app): electron + react scaffold with e2e smoke test`

---

### Task 3: Settings

**Files:**
- Create: `app/src/main/settings.ts`, `app/src/main/paths.ts`
- Test: `app/tests/unit/settings.test.ts`

**Interfaces:**
- Produces:
  - `interface Settings { dataDir: string; gpuMemoryPercent: number; cpuThreads: number | null }` in `shared/types.ts`
  - `defaultSettings(userDataDir: string): Settings` → `{ dataDir: join(userDataDir, 'data'), gpuMemoryPercent: 90, cpuThreads: null }`
  - `loadSettings(file: string, userDataDir: string): Settings`: missing, corrupt or out-of-range fields fall back to the defaults per field and never throw
  - `saveSettings(file: string, s: Settings): void`: atomic (temp file + rename)
  - `validateSettings(s: Settings): { ok: true } | { ok: false; field: keyof Settings; message: string }`. Rules: `gpuMemoryPercent` integer 10–100; `cpuThreads` null or integer 1–`os.cpus().length`; `dataDir` absolute, creatable and writable (the check writes and deletes a probe file).
  - `paths.ts`: `type AppPaths = ReturnType<typeof appPaths>`; `appPaths(settings: Settings, opts: { resourcesPath: string; isPackaged: boolean; repoRoot: string; platform?: NodeJS.Platform })` → `{ pythonDir, engineDir, venvDir, venvPython, markerFile, workshopDataDir, engineSource, uvCandidates: string[] }`:

    | key | value |
    |---|---|
    | pythonDir | `<dataDir>/python` |
    | engineDir | `<dataDir>/engine` |
    | venvDir | `<engineDir>/.venv` |
    | venvPython | `<venvDir>/Scripts/python.exe` on Windows, else `<venvDir>/bin/python` |
    | markerFile | `<engineDir>/engine.json` |
    | workshopDataDir | `<dataDir>/workshop` |
    | engineSource | packaged: `<resourcesPath>/engine`; dev: `<repoRoot>/engine` |
    | uvCandidates | `<resourcesPath>/bin/uv(.exe)` when packaged, then `uv` (PATH) |

- [ ] **Step 1: Write failing tests**: defaults; round-trip save/load; a corrupt JSON file → defaults; `gpuMemoryPercent: 500` in the file → 90; validate rejects 5 % with a message containing "10", rejects a relative `dataDir`, and rejects an unwritable dir (a `chmod 0o500` temp dir; skip on Windows and as root, checked via `process.getuid?.() === 0`) with "can't write"; `appPaths` gives the Windows `venvPython` when `platform` is `'win32'`. `appPaths` takes an optional `platform` parameter for the test.
- [ ] **Step 2:** Run `npm test -- settings`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `npm test -- settings`. Expected: pass.
- [ ] **Step 5:** Commit: `feat(app): settings and app paths`

---

### Task 4: Hardware pre-detection and PyTorch build choice

**Files:**
- Create: `app/src/main/runner.ts`, `app/src/main/hardware.ts`
- Test: `app/tests/unit/hardware.test.ts`, `app/tests/unit/runner.test.ts`

**Interfaces:**
- Produces:
  - `runner.ts`: `type CommandRunner = (cmd: string, args: string[], opts: { env?: Record<string,string>; cwd?: string; onLine?: (line: string) => void; timeoutMs?: number }) => Promise<{ code: number; output: string }>`. `realRunner` uses `child_process.spawn` without a shell. stdout and stderr are merged into lines; a missing executable resolves to `{ code: -1, output: '<message>' }` and never rejects.
  - `hardware.ts`:
    - `interface GpuInfo { kind: 'nvidia' | 'apple' | 'none'; name: string | null; vramBytes: number | null; driverVersion: string | null }`
    - `detectGpu(run: CommandRunner, platform: NodeJS.Platform, arch: string): Promise<GpuInfo>`. On Apple: `platform === 'darwin' && arch === 'arm64'`. NVIDIA: `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`, first line, memory in MiB. Any failure → `none`.
    - `interface TorchChoice { variant: 'cu130' | 'cu128' | 'cu126' | 'mps' | 'cpu'; indexUrl: string | null; supported: boolean; note: string | null }`
    - `chooseTorch(gpu: GpuInfo, platform: NodeJS.Platform, arch: string, overrideIndexUrl?: string): TorchChoice`

  Choice table (first match wins; `indexUrl: null` means default PyPI):

  | Condition | variant | indexUrl | supported | note |
  |---|---|---|---|---|
  | darwin + x64 | cpu | null | **false** | "Intel Macs are not supported: PyTorch no longer publishes builds for them." |
  | darwin + arm64 | mps | null | true | null |
  | nvidia, driver ≥ 580 | cu130 | `https://download.pytorch.org/whl/cu130` | true | null |
  | nvidia, driver ≥ 570 | cu128 | `…/whl/cu128` | true | null |
  | nvidia, driver ≥ 560 | cu126 | `…/whl/cu126` | true | null |
  | nvidia, older driver | cpu | `…/whl/cpu` | true | "Your NVIDIA driver (<v>) is too old for GPU training. Update it to version 560 or newer to use your GPU; until then the CPU is used." |
  | otherwise (linux/win32) | cpu | `https://download.pytorch.org/whl/cpu` | true | null |

  `overrideIndexUrl` (from env `AIW_TORCH_INDEX_URL`) replaces `indexUrl` when set. The driver thresholds are this plan's call. The current list of published CUDA builds must be checked against pytorch.org on a real NVIDIA machine before release; see the Ruling in the ledger.

- [ ] **Step 1: Write failing tests**: `detectGpu` with a fake runner returning `"NVIDIA GeForce RTX 3060, 12288, 572.16"` → `{kind:'nvidia', name:'NVIDIA GeForce RTX 3060', vramBytes:12288*1024**2, driverVersion:'572.16'}`; fake `code:-1` → `none`; darwin/arm64 → `apple` without calling the runner. `chooseTorch` gets one test per table row, with driver `'559.9'` → cpu and a note containing "560". Override replaces `indexUrl`. For `realRunner`: `node -e "console.log('a');console.error('b')"` → output contains `a` and `b`, `onLine` called twice; a missing command → `code:-1`.
- [ ] **Step 2:** Run `npm test -- hardware runner`. Expected: FAIL.
- [ ] **Step 3:** Implement. Compare drivers numerically on major.minor.
- [ ] **Step 4:** Run the tests. Expected: pass.
- [ ] **Step 5:** Commit: `feat(app): hardware pre-detection and torch build choice`

---

### Task 5: First-run installer

**Files:**
- Create: `app/src/main/installer.ts`
- Test: `app/tests/unit/installer.test.ts`

**Interfaces:**
- Consumes: `CommandRunner` (4), `TorchChoice` (4), `appPaths` (3)
- Produces:
  - `type InstallStep = 'python' | 'venv' | 'torch' | 'engine' | 'verify'`, in this order
  - `interface EngineMarker { variant: string; torchVersion: string; engineVersion: string; cuda: boolean; mps: boolean; installedAt: string }`
  - `type InstallEvent = { type: 'step'; step: InstallStep; index: number; total: 5; label: string } | { type: 'log'; line: string } | { type: 'done'; marker: EngineMarker } | { type: 'error'; step: InstallStep; message: string; logTail: string[] }`
  - `readMarker(markerFile: string): EngineMarker | null`: null when the file is missing or invalid
  - `needsInstall(marker: EngineMarker | null, choice: TorchChoice): boolean`: true when there is no marker or `marker.variant !== choice.variant`
  - `class Installer { constructor(deps: { run: CommandRunner; uv: string; paths: AppPaths; choice: TorchChoice }); install(onEvent: (e: InstallEvent) => void, fromStep?: InstallStep): Promise<boolean> }`

  Commands (env for all of them: `UV_PYTHON_INSTALL_DIR=<pythonDir>`, `UV_NO_PROGRESS=1`):

  | step | label (user-facing) | command |
  |---|---|---|
  | python | "Downloading Python" | `uv python install 3.12` |
  | venv | "Creating the engine's private folder" | `uv venv <venvDir> --python 3.12 --python-preference only-managed --clear` |
  | torch | "Downloading PyTorch (<variant>), the AI library — this is the big one" | `uv pip install --python <venvPython> torch` plus `--index-url <indexUrl>` when not null |
  | engine | "Installing the AI Workshop engine" | `uv pip install --python <venvPython> <engineSource>` |
  | verify | "Checking that everything works" | `<venvPython> -c "<VERIFY_SCRIPT>"` |

  `VERIFY_SCRIPT` prints one JSON line: `{"torch": torch.__version__, "engine": aiw_engine.__version__, "cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}`. Verify also fails when `choice.variant` starts with `cu` and `cuda` is false (message: "PyTorch was installed but can't use your NVIDIA GPU. Updating the NVIDIA driver usually fixes this."), or when the variant is `mps` and `mps` is false.
  - The marker (`engine.json`) is written **only** after verify succeeds, atomically. Any failure → `error` event with the last 40 log lines, returns `false`, no marker.
  - Before the `venv` step, the old marker is deleted, so a half-finished reinstall never counts as installed.

- [ ] **Step 1: Write failing tests** with a fake runner that records calls and scripts outcomes:
  - **happy path:** commands in order with exact args and env; events are 5 `step`s then `done`; the marker file exists with the fields parsed from the verify output.
  - **torch step fails:** `error` with `step:'torch'` and a `logTail` of at most 40 lines; no marker; returns false.
  - **retry with `fromStep:'torch'`:** python and venv are not run again.
  - **verify reports `cuda:false` for `cu128`:** error message contains "NVIDIA driver".
  - **reinstall:** an existing marker is deleted before `venv`.
  - `needsInstall` cases.
  - `indexUrl: null` → no `--index-url` argument.
- [ ] **Step 2:** Run `npm test -- installer`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: pass.
- [ ] **Step 5:** Commit: `feat(app): first-run engine installer`

---

### Task 6: Engine process manager

**Files:**
- Create: `app/src/main/engine.ts`
- Test: `app/tests/unit/engine.test.ts` (integration: spawns the real engine from `engine/.venv`)

**Interfaces:**
- Consumes: engine CLI and API (Task 1, plan 1)
- Produces:
  - `type EngineState = { status: 'stopped' } | { status: 'starting' } | { status: 'ready'; port: number; version: string } | { status: 'crashed'; message: string; logTail: string[] }`
  - `class EngineProcess`:
    - `constructor(opts: { python: string; dataDir: string; gpuMemoryPercent: number; cpuThreads: number | null; startTimeoutMs?: number /* default 60000 */; stopTimeoutMs?: number /* default 70000 */ })`
    - `start(): Promise<EngineState>`
    - `stop(): Promise<void>`
    - `request<T>(method: 'GET'|'POST', path: string, body?: unknown): Promise<{ status: number; data: T }>`
    - `subscribe(runId: string, onEvent: (e: unknown) => void): () => void`
    - `state: EngineState`
    - `onStateChange(cb: (s: EngineState) => void): () => void`
  - Start: pick a free port (listen on `127.0.0.1:0`, read it, close). Generate a token of 32 random bytes in hex. Spawn `python -m aiw_engine --port P --data-dir D --gpu-memory-percent N [--cpu-threads N]` with env `AIW_ENGINE_TOKEN=<token>` and `PYTHONUNBUFFERED=1`. Poll `GET /health` every 250 ms until 200 or timeout. Keep the last 200 output lines.
  - Exit while `starting` or `ready` → `crashed` with the log tail, unless `stop()` is in progress.
  - Stop: `POST /shutdown`, wait for exit up to `stopTimeoutMs`, then `kill()` → `stopped`.
  - `subscribe` uses Node's global `WebSocket` to `ws://127.0.0.1:P/runs/<id>/events?token=<token>`.

- [ ] **Step 1: Write failing tests** (skip the whole file when `engine/.venv` is missing; resolve the python path relative to the repo):
  - **start → ready:** `request('GET','/hardware')` returns `device`; a request with a deliberately wrong token, sent via raw `fetch`, gets 401.
  - **two engines:** they get different ports.
  - **stop:** port closed afterwards (a connect fails), state `stopped`.
  - **crash:** the process is killed externally (`process.kill(pid)`, pid exposed as `engine.pid`) → state becomes `crashed` within 5 s.
  - **graceful stop keeps progress:** create a tiny run (`model: {n_layer:2,n_head:2,n_embd:32,block_size:32}`, `train: {max_steps: 100000, batch_size: 4}`), start it, wait 1 s, `stop()` → restart the engine → `GET /runs/<id>` status `paused`.
  - **subscribe:** receives at least one `step` event while training.
- [ ] **Step 2:** Run `npm test -- engine`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: pass, in under 60 s.
- [ ] **Step 5:** Commit: `feat(app): engine process manager`

---

### Task 7: IPC bridge and preload API

**Files:**
- Create: `app/src/main/ipc.ts`
- Modify: `app/src/preload/index.ts`, `app/src/shared/types.ts`, `app/src/main/index.ts`
- Test: `app/tests/unit/ipc.test.ts`

**Interfaces:**
- Produces, in `shared/types.ts`: the `AiwApi` interface, exposed as `window.aiw`:

```ts
interface AiwApi {
  version: string;
  getLauncherState(): Promise<LauncherState>;
  recheckHardware(): Promise<LauncherState>;
  installEngine(fromStep?: InstallStep): Promise<boolean>;
  restartEngine(): Promise<LauncherState>;
  getSettings(): Promise<Settings>;
  saveSettings(s: Settings): Promise<{ ok: true } | { ok: false; field: string; message: string }>;
  chooseDataDir(): Promise<string | null>;             // native folder picker
  engineRequest<T = unknown>(method: 'GET' | 'POST', path: string, body?: unknown): Promise<{ status: number; data: T }>;
  subscribeRun(runId: string, onEvent: (e: unknown) => void): () => void;
  openWorkshop(): Promise<void>;
  onLauncherState(cb: (s: LauncherState) => void): () => void;
  onInstallEvent(cb: (e: InstallEvent) => void): () => void;
}
interface PresetSummary {             // one item of engine GET /presets
  key: string; name: string; params: number; blurb: string; batch_size: number; block_size: number;
  fit: { status: 'fits' | 'tight' | 'too_big'; needed_bytes: number; available_bytes: number; reason: string };
}
interface LauncherState {
  gpu: GpuInfo; torch: TorchChoice; marker: EngineMarker | null;
  system: { ramBytes: number; cpuCores: number; diskFreeBytes: number };   // from Node os / fs.statfs(dataDir)
  needsInstall: boolean; engine: EngineState;
  hardware: Record<string, unknown> | null;   // engine GET /hardware when ready
  presets: PresetSummary[] | null;            // engine GET /presets when ready
  canTrainUpTo: { name: string; params: number } | null;
}
```

  - `canTrainUpTo` = the largest preset whose `fit.status` is `fits` or `tight`, or null.
  - `ipc.ts` exports `createHandlers(deps) -> Record<string, (...args) => Promise<unknown>>`. It is pure: deps are injected (`settingsFile`, `userDataDir`, `run`, `platform`, `arch`, `engineFactory`, `installerFactory`, `dialog`, `openWorkshopWindow`, `broadcast`), so it is testable without Electron. `registerIpc(handlers)` binds them with `ipcMain.handle('aiw:<name>', …)`.
  - `saveSettings` validates. On success it saves and restarts the engine when `dataDir`, `gpuMemoryPercent` or `cpuThreads` changed. Data in the old folder stays where it is; the UI says so.
  - `engineRequest` only allows paths that start with `/` and contain no `..`, and returns `{status: 503, data: {error: 'Engine is not running.'}}` when the engine isn't ready.

- [ ] **Step 1: Write failing tests** with fake deps:
  - **launcher state:** `getLauncherState` on a fresh machine (no marker) → `needsInstall: true`, engine `stopped`, `canTrainUpTo: null`.
  - **after install and engine start:** with a fake marker and a fake engine (ready, presets with tiny and small `fits`, medium `too_big`), `canTrainUpTo` is `{name:'Small', …}`.
  - **settings:** `saveSettings` with an invalid percent → `{ok:false, field:'gpuMemoryPercent'}`, and the engine is not restarted. A valid change restarts the fake engine once.
  - **request guard:** `engineRequest('GET','/../etc')` is rejected; with the engine stopped → status 503.
  - **install events:** `installEngine` broadcasts the installer's events on the `install-event` channel.
- [ ] **Step 2:** Run `npm test -- ipc`. Expected: FAIL.
- [ ] **Step 3:** Implement `ipc.ts`. The preload builds `window.aiw` from `ipcRenderer.invoke`/`on`. `subscribeRun` works through main: `aiw:subscribe` and `aiw:unsubscribe` with a subscription id, and events come back on `aiw:run-event:<id>`. In `index.ts`, on `ready`, load the settings and call `getLauncherState()`. When `needsInstall` is false, start the engine automatically.
- [ ] **Step 4:** Run the tests and `npm run typecheck`. Expected: pass.
- [ ] **Step 5:** Commit: `feat(app): typed IPC bridge between UI and main process`

---

### Task 8: Launcher UI

**Files:**
- Create: `app/src/renderer/launcher/Launcher.tsx`, `HardwareCard.tsx`, `SetupPanel.tsx`, `SettingsPanel.tsx`
- Modify: `app/src/renderer/main.tsx`, `app/src/renderer/styles.css`
- Test: `app/tests/e2e/launcher.spec.ts`

**Interfaces:**
- Consumes: `window.aiw` (Task 7)
- Dev/test hook: env `AIW_ENGINE_PYTHON=<path>` makes the main process skip the installer and treat that Python as the installed engine (marker synthesized from a verify run). It only applies when `!app.isPackaged`.

Screens: one window, states driven by `LauncherState`. Exact texts (tests assert them):

| State | Shows |
|---|---|
| Checking | "Checking your computer…" |
| Needs setup | HardwareCard; "First-time setup"; one sentence per what will be installed; button **Install engine**; if `torch.note`: the note in a notice box; if `!torch.supported`: no button, only the note |
| Installing | "Step i of 5: <label>"; progress bar (i/5); collapsible "Show details" with live log lines |
| Install failed | "Setup failed at: <label>"; the message; "Show details" (log tail); button **Retry** (calls `installEngine(failedStep)`) |
| Starting engine | "Starting the engine…" |
| Ready | HardwareCard; "You can train up to: ~<params rounded, e.g. 120M> parameters (<Name>)", or "Your computer can train the Tiny model" if only tiny fits; "Engine: ready (PyTorch <ver>, <device>)"; button **▶ Start Workshop**; links **Re-check hardware**, **Settings** |
| Engine stopped | "The engine stopped unexpectedly."; "Show details"; button **Restart engine** |

HardwareCard rows: GPU (`name · N GB VRAM`, or "Apple Silicon GPU", or "No dedicated GPU (CPU will be used)"), RAM, CPU cores, free disk. In the Ready state the engine's numbers are used; before that, `LauncherState.gpu` and `LauncherState.system` are used.

SettingsPanel (overlay): data folder (path + **Change…** using `chooseDataDir`, note "Existing models stay in the old folder."), "GPU memory the app may use" slider 10–100 %, "CPU threads" select (Auto, 1…N). **Save** shows validation errors inline under the field. **Cancel**.

Visual direction: dark, calm, one accent colour, generous spacing, system font. Use the frontend-design skill for this task's styling.

- [ ] **Step 1: Write failing e2e tests** (`AIW_ENGINE_PYTHON` = repo `engine/.venv` python):
  - **ready state:** the launcher reaches "Engine: ready" within 60 s and shows "You can train up to:"; the GPU row reads "No dedicated GPU (CPU will be used)" (container); "Start Workshop" is enabled.
  - **settings validation:** open Settings, set CPU threads to 1, Save → the engine restarts and Ready appears again. An invalid data folder (`/proc/forbidden`, set through a test-only IPC `aiw:test-set-data-dir` registered only when `AIW_E2E=1`) shows an inline error containing "can't write".
  - **crash recovery:** kill the engine process (pid via the test-only IPC `aiw:test-engine-pid`) → "The engine stopped unexpectedly." → click **Restart engine** → Ready again.
  - **needs setup:** with no `AIW_ENGINE_PYTHON` and an empty user data dir → "First-time setup" and an **Install engine** button visible. Don't click.
- [ ] **Step 2:** Run `npm run build && xvfb-run -a npm run e2e -- launcher`. Expected: FAIL.
- [ ] **Step 3:** Implement the components and the dev hooks.
- [ ] **Step 4:** Run the tests. Expected: pass. Take a screenshot of the Ready and Needs setup states at `deviceScaleFactor: 2` into `app/tests/e2e/__screens__/` (git-ignored) to check the look.
- [ ] **Step 5:** Commit: `feat(app): launcher UI`

---

### Task 9: Workshop window placeholder and quit handling

**Files:**
- Create: `app/src/renderer/workshop/Workshop.tsx`
- Modify: `app/src/main/index.ts`, `app/src/main/ipc.ts`
- Test: `app/tests/e2e/workshop.spec.ts`

**Interfaces:**
- `openWorkshop()` opens (or focuses) a 1280×800 resizable window at `#/workshop` and hides the launcher. Closing the Workshop window shows the launcher again.
- The Workshop placeholder shows the heading "Workshop" and "Connected to the engine (<device>)", read from `engineRequest('GET','/hardware')`, plus the line "The guided steps arrive in the next version."
- Quit (last window closed, or Cmd+Q): `before-quit` → `preventDefault` once → show "Saving your progress…" in the focused window → `engine.stop()` → `app.exit(0)`. On macOS, closing all windows also quits. This is deliberate: a launcher app with no window has no use.

- [ ] **Step 1: Write failing e2e tests:**
  - **open and return:** click Start Workshop → a new window with the heading "Workshop" and "Connected to the engine (cpu)"; the launcher window is hidden; closing the Workshop shows the launcher again.
  - **quit keeps progress:** create and start a tiny training run through `window.aiw.engineRequest`, wait 1 s, `app.close()` → afterwards the engine port refuses connections, and a fresh engine started on the same data dir reports the run `paused` with a checkpoint.
- [ ] **Step 2:** Run `npm run build && xvfb-run -a npm run e2e -- workshop`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the whole suite: `npm test && npm run typecheck && npm run build && xvfb-run -a npm run e2e`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(app): workshop window placeholder and graceful quit`

---

### Task 10: Real first-run install (end to end)

**Files:**
- Test: `app/tests/e2e/install.spec.ts`

- [ ] **Step 1: Write the test**, which runs only when `AIW_E2E_INSTALL=1` (several minutes, downloads Python and PyTorch). Launch with an empty user data dir, no `AIW_ENGINE_PYTHON`, and `AIW_TORCH_INDEX_URL=https://pypi.org/simple`. Click **Install engine**, then expect "Step 1 of 5", then within 15 min "Engine: ready". `engine.json` exists with `variant: 'cpu'`. Restart the app → it goes straight to Ready with no setup screen.
- [ ] **Step 2:** Run `AIW_E2E_INSTALL=1 xvfb-run -a npm run e2e -- install`. Expected: pass. If it fails, fix through the earlier tasks' modules with a failing unit test first.
- [ ] **Step 3:** Add a short `app/README.md`: how to run (`npm install`, `npm run dev`), how to test (unit, e2e, install e2e), and the env vars `AIW_ENGINE_PYTHON`, `AIW_TORCH_INDEX_URL`, `AIW_USER_DATA`, `AIW_E2E`, `AIW_E2E_INSTALL`.
- [ ] **Step 4:** Commit: `test(app): end-to-end first-run install` and push.
