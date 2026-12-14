import pytest
import torch

from aiw_engine.__main__ import build_server


def test_build_server_wires_flags(monkeypatch, tmp_path):
    threads = []
    monkeypatch.setattr(torch, "set_num_threads", threads.append)
    server = build_server(["--port", "1", "--data-dir", str(tmp_path), "--token", "t",
                           "--cpu-threads", "3", "--gpu-memory-percent", "50"])
    assert server.config.host == "127.0.0.1" and threads == [3]
    assert server.config.app.state.token == "t"
    server.config.app.state.request_shutdown()
    assert server.should_exit is True


def test_token_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AIW_ENGINE_TOKEN", "fromenv")
    server = build_server(["--port", "1", "--data-dir", str(tmp_path)])
    assert server.config.app.state.token == "fromenv"


def test_gpu_memory_percent_validated(tmp_path):
    with pytest.raises(SystemExit):
        build_server(["--port", "1", "--data-dir", str(tmp_path), "--gpu-memory-percent", "5"])


def test_memory_fraction_reaches_presets(tmp_path):
    from fastapi.testclient import TestClient

    server = build_server(["--port", "1", "--data-dir", str(tmp_path), "--gpu-memory-percent", "50"])
    full = build_server(["--port", "1", "--data-dir", str(tmp_path)])
    with TestClient(server.config.app, base_url="http://127.0.0.1") as c, \
         TestClient(full.config.app, base_url="http://127.0.0.1") as f:
        half_avail = c.get("/presets").json()[0]["fit"]["available_bytes"]
        full_avail = f.get("/presets").json()[0]["fit"]["available_bytes"]
    assert half_avail == full_avail // 2


def _spy_memory_limit(monkeypatch, hip: str | None, platform: str) -> list[float]:
    calls: list[float] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, *a, **k: calls.append(f))
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr("aiw_engine.__main__.sys.platform", platform)
    return calls


def test_memory_limit_set_on_nvidia(monkeypatch, tmp_path):
    calls = _spy_memory_limit(monkeypatch, None, "win32")
    build_server(["--port", "1", "--data-dir", str(tmp_path), "--gpu-memory-percent", "90"])
    assert calls == [0.9]


def test_no_memory_limit_on_amd_windows(monkeypatch, tmp_path):
    # With the limit set, training on an RX 9070 (ROCm on Windows) hung at its first step.
    calls = _spy_memory_limit(monkeypatch, "7.17.26434", "win32")
    build_server(["--port", "1", "--data-dir", str(tmp_path), "--gpu-memory-percent", "90"])
    assert calls == []
