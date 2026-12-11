import math

import pytest
import torch

from aiw_engine.benchmark import estimate_duration, measure_step_time, suggested_steps
from aiw_engine.model import GPT, ModelConfig

CFG = ModelConfig(65, 2, 2, 32, 32)


def test_measure_step_time_positive_and_finite():
    t = measure_step_time(CFG, batch_size=4, device="cpu")
    assert 0 < t < 5


def test_oom_returns_inf(monkeypatch):
    def oom(*a, **k):
        raise torch.OutOfMemoryError("oom")

    monkeypatch.setattr(GPT, "forward", oom)
    assert measure_step_time(CFG, 4, "cpu") == math.inf


def test_suggested_steps_clamped():
    assert suggested_steps(CFG, 64) == 500  # 20 * 28_576 params // (64 * 32) = 279 -> clamped up
    assert suggested_steps(ModelConfig(8192, 24, 16, 1024, 1024), 1) == 20000


def test_estimate_duration_combines():
    d = estimate_duration(CFG, 4, "cpu")
    assert d["total_seconds"] == pytest.approx(d["seconds_per_step"] * d["steps"])
    assert 500 <= d["steps"] <= 20000
