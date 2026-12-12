import torch

from aiw_engine.hardware import HardwareInfo, available_memory, probe

GB = 1024**3


def test_probe_returns_sane_values(tmp_path):
    hw = probe(tmp_path)
    assert hw.device in ("cuda", "mps", "cpu")
    assert hw.ram_bytes > 0 and hw.cpu_cores >= 1 and hw.disk_free_bytes > 0
    if hw.device == "cpu":
        assert hw.vram_bytes is None


def test_probe_survives_broken_cuda(tmp_path, monkeypatch):
    def boom():
        raise RuntimeError("driver broken")

    monkeypatch.setattr(torch.cuda, "is_available", boom)
    assert probe(tmp_path).device in ("mps", "cpu")


def test_available_memory_rules():
    base = dict(gpu_name=None, ram_bytes=16 * GB, cpu_cores=8, disk_free_bytes=GB)
    assert available_memory(HardwareInfo(device="cuda", vram_bytes=8 * GB, **base)) == 8 * GB
    assert available_memory(HardwareInfo(device="mps", vram_bytes=None, **base)) == int(0.6 * 16 * GB)
    assert available_memory(HardwareInfo(device="cpu", vram_bytes=None, **base)) == 8 * GB


def test_to_dict_has_all_fields(tmp_path):
    d = probe(tmp_path).to_dict()
    assert set(d) == {"device", "gpu_name", "vram_bytes", "ram_bytes", "cpu_cores", "disk_free_bytes"}


def test_ram_can_be_overridden_for_end_to_end_tests(tmp_path, monkeypatch):
    from aiw_engine.hardware import probe

    monkeypatch.setenv("AIW_TEST_RAM_BYTES", str(64 * 1024**3))
    assert probe(tmp_path).ram_bytes == 64 * 1024**3
