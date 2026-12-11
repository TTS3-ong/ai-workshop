import pytest

from aiw_engine.hardware import HardwareInfo
from aiw_engine.model import GPT
from aiw_engine.sizing import PRESETS, assess, count_params, estimate_train_memory

GB = 1024**3


def hw(vram_gb, device="cuda"):
    return HardwareInfo(
        device=device, gpu_name="x", vram_bytes=vram_gb * GB,
        ram_bytes=32 * GB, cpu_cores=8, disk_free_bytes=GB,
    )


def test_preset_keys_in_order():
    assert list(PRESETS) == ["tiny", "small", "medium", "large", "xl"]


def test_count_params_matches_model():
    cfg = PRESETS["small"].model_config(vocab_size=65)
    assert count_params(cfg) == GPT(cfg).num_params()


@pytest.mark.parametrize(
    "key,lo,hi",
    [("tiny", 0.5e6, 2e6), ("small", 8e6, 13e6), ("medium", 40e6, 60e6), ("large", 100e6, 140e6), ("xl", 300e6, 400e6)],
)
def test_preset_sizes_match_spec(key, lo, hi):
    assert lo <= count_params(PRESETS[key].model_config(vocab_size=8192)) <= hi


def test_assess_tiny_fits_xl_too_big_on_8gb():
    for key, want in [("tiny", "fits"), ("xl", "too_big")]:
        p = PRESETS[key]
        f = assess(p.model_config(8192), hw(8), p.batch_size)
        assert f.status == want and "GB" in f.reason


def test_assess_cpu_uses_half_ram():
    p = PRESETS["tiny"]
    f = assess(p.model_config(65), hw(0, device="cpu"), p.batch_size)
    assert f.available_bytes == 16 * GB


def test_memory_grows_with_batch():
    cfg = PRESETS["small"].model_config(65)
    assert estimate_train_memory(cfg, 64) > estimate_train_memory(cfg, 8)


def test_cuda_large_fits_and_xl_trainable_on_12gb():
    # Review #1: on CUDA, flash attention + bf16 means no fp32 T×T attention matrix.
    large, xl = PRESETS["large"], PRESETS["xl"]
    assert assess(large.model_config(8192), hw(12), large.batch_size).status == "fits"
    assert assess(xl.model_config(8192), hw(12), xl.batch_size).status in ("fits", "tight")


def test_cpu_estimate_is_larger_than_cuda_estimate():
    cfg = PRESETS["large"].model_config(8192)
    assert estimate_train_memory(cfg, 8, "cpu") > estimate_train_memory(cfg, 8, "cuda")


def test_memory_fraction_reduces_available():
    p = PRESETS["tiny"]
    full = assess(p.model_config(65), hw(8), p.batch_size)
    half = assess(p.model_config(65), hw(8), p.batch_size, 0.5)
    assert half.available_bytes == full.available_bytes // 2 and "4.0 GB" in half.reason
