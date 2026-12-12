"""Find out what this computer can do: GPU type, video memory, RAM, CPU and disk.

Every check is wrapped so that a missing or broken GPU driver never crashes the
app; we simply fall back to the next device kind (cuda -> mps -> cpu).
"""

from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import psutil
import torch

Device = Literal["cuda", "mps", "cpu"]


@dataclass(frozen=True)
class HardwareInfo:
    device: Device
    gpu_name: str | None
    vram_bytes: int | None
    ram_bytes: int
    cpu_cores: int
    disk_free_bytes: int

    def to_dict(self) -> dict:
        return asdict(self)


def _cuda() -> tuple[str, int] | None:
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return props.name, int(props.total_memory)
    except Exception:
        pass
    return None


def _mps() -> bool:
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def probe(data_dir: Path) -> HardwareInfo:
    """Detect the hardware. Never raises because of GPU drivers."""
    ram = int(psutil.virtual_memory().total)
    # End-to-end tests pretend to have more memory, so an open model's card can be used on a small test machine.
    if os.environ.get("AIW_TEST_RAM_BYTES", "").isdigit():
        ram = int(os.environ["AIW_TEST_RAM_BYTES"])
    cores = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    disk = int(shutil.disk_usage(data_dir).free)

    cuda = _cuda()
    if cuda is not None:
        name, vram = cuda
        return HardwareInfo("cuda", name, vram, ram, cores, disk)
    if _mps():
        return HardwareInfo("mps", "Apple Silicon GPU", None, ram, cores, disk)
    return HardwareInfo("cpu", None, None, ram, cores, disk)


def available_memory(hw: HardwareInfo) -> int:
    """Memory (bytes) we may plan to use for training on this machine."""
    if hw.device == "cuda":
        return int(hw.vram_bytes or 0)
    if hw.device == "mps":
        # Apple Silicon shares RAM between CPU and GPU; leave room for the system.
        return int(0.6 * hw.ram_bytes)
    return int(0.5 * hw.ram_bytes)
