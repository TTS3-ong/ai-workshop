"""Start the engine: python -m aiw_engine --port 8765 --data-dir <folder>"""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from platformdirs import user_data_dir

from .api import create_app

HOST = "127.0.0.1"  # local only: nothing outside this computer can reach the engine


def build_uvicorn_config(port: int, data_dir: Path) -> uvicorn.Config:
    return uvicorn.Config(create_app(data_dir), host=HOST, port=port, log_level="info")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="aiw_engine", description="AI Workshop engine")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=Path(user_data_dir("AI Workshop", appauthor=False)))
    args = parser.parse_args(argv)
    uvicorn.Server(build_uvicorn_config(args.port, args.data_dir)).run()


if __name__ == "__main__":
    main()
