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
    assert list(PRESETS) == ["tiny", "small", "medium", "large", "xl", "gigantic"]


def test_count_params_matches_model():
    cfg = PRESETS["small"].model_config(vocab_size=65)
    assert count_params(cfg) == GPT(cfg).num_params()


@pytest.mark.parametrize(
    "key,lo,hi",
    [("tiny", 0.5e6, 2e6), ("small", 8e6, 13e6), ("medium", 40e6, 60e6), ("large", 100e6, 140e6), ("xl", 300e6, 400e6),
     ("gigantic", 0.9e9, 1.1e9)],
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


OLD_ESTIMATES = {
    ("tiny", 65, "cpu"): 574427136, ("tiny", 65, "cuda"): 418399027, ("tiny", 4096, "cpu"): 742839091,
    ("tiny", 4096, "cuda"): 586810982, ("small", 65, "cpu"): 2471472230, ("small", 65, "cuda"): 1152153907,
    ("small", 4096, "cpu"): 2814487756, ("small", 4096, "cuda"): 1495169433, ("medium", 65, "cpu"): 9325178880,
    ("medium", 65, "cuda"): 3411210240, ("medium", 4096, "cpu"): 9691722547, ("medium", 4096, "cuda"): 3777753907,
    ("large", 65, "cpu"): 25705989734, ("large", 65, "cuda"): 6620228812, ("large", 4096, "cpu"): 26082439987,
    ("large", 4096, "cuda"): 6996679065, ("xl", 65, "cpu"): 29335742054, ("xl", 65, "cuda"): 10249981132,
    ("xl", 4096, "cpu"): 29573500108, ("xl", 4096, "cuda"): 10487739187,
}


def test_estimate_memory_matches_the_old_formula():
    from aiw_engine.sizing import estimate_memory, estimate_train_memory

    for (key, vocab, device), old in OLD_ESTIMATES.items():
        p = PRESETS[key]
        cfg = p.model_config(vocab)
        assert estimate_train_memory(cfg, p.batch_size, device) == old
        assert estimate_memory(count_params(cfg), cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.vocab_size,
                               cfg.block_size, p.batch_size, device) == old


def test_fit_for_uses_the_same_thresholds():
    from aiw_engine.sizing import fit_for

    hw = HardwareInfo("cpu", None, None, 16 * GB, 8, 100 * GB)
    assert fit_for(1 * GB, hw).status == "fits"
    assert fit_for(100 * GB, hw).status == "too_big" and "you have" in fit_for(100 * GB, hw).reason
