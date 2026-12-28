"""Start the engine.

    python -m aiw_engine --port 8765 --data-dir <folder> [--token T] [--allow-origin O ...]
                         [--gpu-memory-percent N] [--cpu-threads N]

The token is best passed in the environment variable AIW_ENGINE_TOKEN, because
command lines can be seen by other programs on the computer.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import threading
from pathlib import Path

import torch
import uvicorn
from platformdirs import user_data_dir

from .api import create_app

HOST = "127.0.0.1"  # local only: nothing outside this computer can reach the engine
WARM_UP_AFTER = 3.0  # seconds


def _percent(value: str) -> int:
    n = int(value)
    if not 10 <= n <= 100:
        raise argparse.ArgumentTypeError("must be between 10 and 100")
    return n


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return n


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aiw_engine", description="AI Workshop engine")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--data-dir", type=Path, default=Path(user_data_dir("AI Workshop", appauthor=False)))
    p.add_argument("--token", default=None, help="secret every request must carry (default: $AIW_ENGINE_TOKEN)")
    p.add_argument("--allow-origin", action="append", default=[], help="browser origin allowed to call the engine")
    p.add_argument("--gpu-memory-percent", type=_percent, default=100)
    p.add_argument("--cpu-threads", type=_positive, default=None)
    return p


def build_uvicorn_config(port: int, data_dir: Path) -> uvicorn.Config:
    return uvicorn.Config(create_app(data_dir), host=HOST, port=port, log_level="info")


def warm_up() -> None:
    """Load the parts of PyTorch that the first training run needs (about a second), so its start doesn't wait."""
    with contextlib.suppress(Exception):
        torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])


def build_server(argv: list[str]) -> uvicorn.Server:
    args = _parser().parse_args(argv)
    token = args.token or os.environ.get("AIW_ENGINE_TOKEN") or None
    fraction = args.gpu_memory_percent / 100

    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    if fraction < 1.0:
        with contextlib.suppress(Exception):
            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(fraction)

    holder: dict[str, uvicorn.Server] = {}

    def request_shutdown() -> None:
        holder["server"].should_exit = True

    app = create_app(
        args.data_dir,
        allowed_origins=tuple(args.allow_origin),
        token=token,
        on_shutdown=request_shutdown,
        memory_fraction=fraction,
    )
    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=args.port, log_level="info"))
    holder["server"] = server
    return server


def main(argv: list[str] | None = None) -> None:
    import sys

    server = build_server(sys.argv[1:] if argv is None else argv)
    later = threading.Timer(WARM_UP_AFTER, warm_up)  # not at once: the app's first requests come first
    later.daemon = True
    later.start()
    server.run()


if __name__ == "__main__":
    main()
