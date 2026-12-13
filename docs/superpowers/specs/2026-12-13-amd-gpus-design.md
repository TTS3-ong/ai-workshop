# AMD graphics cards — design

Approved by the user on 2026-12-13 ("yes go ahead like that"). Extends `2026-12-11-ai-workshop-design.md` (§7.1 hardware detection and setup).

## Intent

The user has an AMD card and wants training to run on it instead of the processor. Today the app only recognises NVIDIA cards (it asks `nvidia-smi`); an AMD card shows as "No dedicated GPU", the CPU build of PyTorch is installed and training runs on the processor.

The app finds AMD cards by itself. Nobody has to tell it which card is installed.

## Goals

- Windows and Linux: the launcher recognises an AMD card and shows its name and video memory under "Your computer".
- A supported card: "Install engine" installs AMD's PyTorch (ROCm) instead of the CPU build. Training uses the card; "What it can train" comes from the card's video memory.
- An engine already installed for the CPU: the launcher says "Your AMD card can be used for training" with the button "Use my GPU". It reinstalls PyTorch only (from the `torch` step); Python, models, runs and datasets are untouched.
- An unsupported card: the launcher shows the card and says plainly that it can't be used for training on this system and why; the CPU is used. Same pattern as the existing note for an NVIDIA driver that is too old.

## Non-goals

- DirectML (Microsoft's route for older cards on Windows). Added later only if the user's card needs it.
- macOS: unchanged (the app targets Apple Silicon only).
- AMD Instinct data-centre cards.
- Choosing between several GPUs in the UI.

## Approaches

1. **AMD's ROCm PyTorch (chosen).** ROCm presents an AMD card through PyTorch's `torch.cuda` API, so the engine (which already uses `torch.cuda`) needs no change; the work is detection and installation. AMD now publishes it for Windows and Linux from one package index.
2. **DirectML.** Works with any DirectX 12 card on Windows, but is a separate device type in the engine, slower, and tied to an older PyTorch. Kept for later.
3. **Tell users to install ROCm themselves.** Rejected: the app's promise is that setup is one button.

## Facts this design rests on (checked 2026-12-13, ROCm/TheRock on GitHub)

- Stable index: `https://stable.repo.amd.com/rocm/whl-next/`. PyTorch is installed as `torch[device-<gfx target>]` (e.g. `torch[device-gfx1100]`); the matching ROCm runtime comes with it as dependencies (~1.1 GB). Python 3.11+ (the app uses 3.12).
- AMD's Radeon targets, built and tested on both Linux and Windows (`SUPPORTED_GPUS.md`): RDNA4 gfx1200, gfx1201 (RX 9060/9070); RDNA3.5 gfx1150–gfx1153 (Ryzen AI chips); RDNA3 gfx1100–gfx1103 (RX 7000, Ryzen 7040-series graphics); RDNA2 gfx1030–gfx1036 (RX 6000, 680M); RDNA1 gfx1010–gfx1012 (RX 5000).
- Driver: AMD recommends the latest Adrenalin driver on Windows and the in-kernel `amdgpu` driver on Linux, where the user needs access to the GPU device (`render`/`video` groups).
- AMD's own detector (`rocm-bootstrap`) reads the gfx target from Linux sysfs, and on Windows needs `clinfo`, which the driver doesn't ship. So the app does its own detection.

## Calls I made (the builder may revisit them with a reason)

- **Linux detection:** read `/sys/class/kfd/kfd/topology/nodes/*/properties` (`gfx_target_version`, e.g. 110000 → gfx1100), and the card's video memory from `/sys/class/drm/card*/device/mem_info_vram_total`. No extra program needed.
- **Windows detection:** read the display adapters from the registry (driver description, `HardwareInformation.qwMemorySize`, PCI vendor/device ID; vendor 1002 is AMD). Map the PCI device ID to a gfx target with a table in the app, generated once from the public PCI ID list (codename such as "Navi 31" → gfx1100) and checked in.
- **Several cards:** NVIDIA keeps priority (existing behaviour); among AMD cards the supported one with the most video memory wins, so a graphics card beats the processor's built-in graphics.
- **Install source:** the `torch` step installs `torch[device-<target>]` from AMD's stable index, with PyPI as the index for everything AMD doesn't host.
- **Verification:** the existing final check already runs a real GPU operation. For AMD it fails with "PyTorch was installed but can't use your AMD GPU. Updating the AMD graphics driver usually fixes this.", as it does for NVIDIA.
- **"Use my GPU"** appears only when the installed engine is the CPU build and today's choice is ROCm.

## Testing

Unit tests with recorded registry and sysfs output. This session has no AMD card and can't reach AMD's index, so the real install is first tried by the user on their PC; the release notes don't promise more than that.
