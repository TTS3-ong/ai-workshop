from dataclasses import dataclass

import numpy as np
import pytest
import torch

from aiw_engine.data import load_text, prepare
from aiw_engine.model import ModelConfig
from aiw_engine.runs import Run, RunStore
from aiw_engine.tokenizers import CharTokenizer
from aiw_engine.train import Trainer, TrainConfig


@dataclass
class Setup:
    run: Run
    cfg: ModelConfig
    tok: CharTokenizer
    train: np.ndarray
    val: np.ndarray


@pytest.fixture
def setup(tmp_path):
    text = load_text("shakespeare")[:50_000]
    tok = CharTokenizer.train(text)
    train, val = prepare(text, tok, block_size=32)
    run = RunStore(tmp_path).create("t", {})
    return Setup(run, ModelConfig(tok.vocab_size, 2, 2, 32, 32), tok, train, val)


def make_trainer(s: Setup, tc: TrainConfig) -> Trainer:
    return Trainer(s.run, s.cfg, tc, s.tok, s.train, s.val, "cpu")


def test_loss_goes_down_and_events_emitted(setup):
    events = []
    t = make_trainer(setup, TrainConfig(max_steps=200, batch_size=16, learning_rate=3e-3, eval_every=100,
                                        sample_every=100, checkpoint_every=100, warmup_steps=10))
    t.run_loop(events.append, lambda: False)
    evals = [e for e in events if e["type"] == "eval"]
    assert evals[-1]["val_loss"] < evals[0]["val_loss"] - 0.3
    assert {"step", "eval", "sample", "checkpoint", "finished"} <= {e["type"] for e in events}
    assert setup.run.status == "finished"
    assert len(setup.run.metrics()) == len(evals) and setup.run.samples()


def test_step_events_have_documented_fields(setup):
    events = []
    make_trainer(setup, TrainConfig(max_steps=10, batch_size=4)).run_loop(events.append, lambda: False)
    step = next(e for e in events if e["type"] == "step")
    assert set(step) == {"type", "step", "loss", "lr", "tokens_per_sec", "memory_bytes"}


def test_stop_then_resume_continues_from_checkpoint(setup):
    cfg = TrainConfig(max_steps=100, batch_size=8, checkpoint_every=1000, eval_every=1000, sample_every=1000)
    ev1 = []
    make_trainer(setup, cfg).run_loop(ev1.append, lambda: len([e for e in ev1 if e["type"] == "step"]) >= 3)
    stopped = next(e for e in ev1 if e["type"] == "stopped")
    assert setup.run.status == "paused" and stopped["step"] >= 30
    ev2 = []
    make_trainer(setup, cfg).run_loop(ev2.append, lambda: False)
    assert next(e for e in ev2 if e["type"] == "step")["step"] > stopped["step"]
    assert ev2[-1] == {"type": "finished", "step": 100}


def test_oom_is_reported_cleanly(setup, monkeypatch):
    t = make_trainer(setup, TrainConfig(max_steps=50, batch_size=8))
    t.run.save_checkpoint({"step": 0, "marker": True})

    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(t.model, "forward", oom)
    events = []
    t.run_loop(events.append, lambda: False)  # must not raise
    err = events[-1]
    assert err["type"] == "error" and err["kind"] == "oom" and "smaller" in err["suggestion"]
    assert setup.run.status == "error" and setup.run.load_checkpoint()["marker"] is True


def test_other_errors_are_reported(setup, monkeypatch):
    t = make_trainer(setup, TrainConfig(max_steps=50, batch_size=8))

    def bad(*a, **k):
        raise ValueError("something odd")

    monkeypatch.setattr(t.model, "forward", bad)
    events = []
    t.run_loop(events.append, lambda: False)
    assert events[-1]["kind"] == "other" and "something odd" in events[-1]["message"]
