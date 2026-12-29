from dataclasses import dataclass

import numpy as np
import pytest
import torch

from aiw_engine.data import load_text, prepare
from aiw_engine.model import ModelConfig
from aiw_engine.runs import Run, RunStore
from aiw_engine.tokenizers import CharTokenizer
from aiw_engine.train import Trainer, TrainConfig, pretrain_trainer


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
    return pretrain_trainer(s.run, s.cfg, tc, s.tok, s.train, s.val, "cpu")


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
    assert set(step) == {"type", "step", "loss", "lr", "tokens_per_sec", "seconds_per_step", "memory_bytes"}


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


@pytest.mark.parametrize(
    "exc",
    [
        torch.OutOfMemoryError("CUDA out of memory"),
        RuntimeError("[enforce fail at alloc_cpu.cpp:127] DefaultCPUAllocator: can't allocate memory: you tried to allocate 4000 bytes."),
        RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 4000 bytes."),
        RuntimeError("MPS backend out of memory"),
        MemoryError(),
    ],
)
def test_is_oom_recognises_all_platforms(exc):
    # Review #4
    from aiw_engine.train import _is_oom

    assert _is_oom(exc)


def test_is_oom_rejects_other_errors():
    from aiw_engine.train import _is_oom

    assert not _is_oom(RuntimeError("shape mismatch"))


def test_diverging_loss_is_reported(setup):
    # Review #3: a far too high learning rate makes the loss NaN/inf.
    events = []
    t = make_trainer(setup, TrainConfig(max_steps=300, batch_size=8, learning_rate=1e6, warmup_steps=1,
                                        eval_every=1000, sample_every=1000, checkpoint_every=1000))
    t.run_loop(events.append, lambda: False)
    err = events[-1]
    assert err["type"] == "error" and err["kind"] == "diverged" and "lower learning rate" in err["suggestion"]
    assert setup.run.status == "error"


def test_amp_prefers_native_bf16_only(monkeypatch):
    # Review #11: emulated bf16 on pre-Ampere GPUs must fall back to fp16 + GradScaler.
    from aiw_engine.train import amp_dtype

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert amp_dtype("cuda") == torch.float16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert amp_dtype("cuda") == torch.bfloat16
    assert amp_dtype("cpu") is None


class Crash(BaseException):
    """Simulates the app being killed mid-run (not caught like a normal error)."""


def test_crash_then_resume_has_no_duplicate_metrics(setup):
    # Review #10b
    cfg = TrainConfig(max_steps=40, batch_size=4, eval_every=10, eval_batches=1, sample_every=10, sample_tokens=5,
                      checkpoint_every=20)
    ev = []

    def crash_after_step_30():
        if any(e["type"] == "eval" and e["step"] == 30 for e in ev):
            raise Crash()
        return False

    with pytest.raises(Crash):
        make_trainer(setup, cfg).run_loop(ev.append, crash_after_step_30)
    make_trainer(setup, cfg).run_loop(lambda e: None, lambda: False)
    assert [m["step"] for m in setup.run.metrics()] == [0, 10, 20, 30, 40]
    assert [s["step"] for s in setup.run.samples()] == [10, 20, 30, 40]


class FixedBatches:
    def __init__(self, vocab, block):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randint(vocab, (4, block), generator=g)
        self.y = torch.randint(vocab, (4, block), generator=g)

    def get(self, split, batch_size, device):
        return self.x[:batch_size].to(device), self.y[:batch_size].to(device)


def test_trainer_runs_with_a_custom_batch_source(setup):
    from aiw_engine.model import GPT

    model = GPT(setup.cfg)
    cfg = TrainConfig(max_steps=5, batch_size=4, eval_every=1000, sample_every=1000, checkpoint_every=1000,
                      warmup_steps=1)
    events = []
    Trainer(setup.run, cfg, setup.tok, model, FixedBatches(setup.tok.vocab_size, 32), "cpu",
            ckpt_meta={"marker": "yes", "model_cfg": setup.cfg.to_dict()}).run_loop(events.append, lambda: False)
    assert events[-1] == {"type": "finished", "step": 5}
    ckpt = setup.run.load_checkpoint()
    assert ckpt["marker"] == "yes" and ckpt["model_cfg"] == setup.cfg.to_dict() and ckpt["step"] == 5


class EndWriter(torch.nn.Module):
    """Always writes "a", then a blank line, then "a" again."""

    block_size = 64

    def __init__(self, tok):
        super().__init__()
        self.tok = tok
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.written = 0

    def generate(self, idx, n, temperature=1.0, top_k=None):
        text = "a\n\na" * (self.written + n)
        new = self.tok.encode(text[self.written:self.written + n])
        self.written += n
        return torch.cat([idx, torch.tensor([new], dtype=torch.long)], dim=1)


def test_sample_is_cut_at_the_stop_text(setup):
    cfg = TrainConfig(max_steps=1, batch_size=1, sample_tokens=10)
    t = Trainer(setup.run, cfg, setup.tok, EndWriter(setup.tok), FixedBatches(setup.tok.vocab_size, 8), "cpu",
                ckpt_meta={}, sample_prompts=["Hi:"], sample_stop="\n\n")
    assert t._sample() == "Hi:a"


def test_each_sample_continues_the_next_prompt(setup):
    cfg = TrainConfig(max_steps=1, batch_size=1, sample_tokens=1, sample_every=5)
    t = Trainer(setup.run, cfg, setup.tok, EndWriter(setup.tok), FixedBatches(setup.tok.vocab_size, 8), "cpu",
                ckpt_meta={}, sample_prompts=["A:", "B:"])
    starts = []
    for t.step in (0, 5, 10):
        starts.append(t._sample()[:2])
    assert starts == ["A:", "B:", "A:"]


def test_pause_mid_step_drops_the_unfinished_step(setup):
    cfg = TrainConfig(max_steps=100, batch_size=8, eval_every=1000, eval_batches=1, sample_every=1000,
                      checkpoint_every=1000)
    t = make_trainer(setup, cfg)
    orig, n, stop = t.model.forward, [0], [False]

    def forward(*a, **k):
        if t.model.training:
            n[0] += 1
            if n[0] == 3:
                stop[0] = True  # Pause pressed while step 3 is being computed
        return orig(*a, **k)

    t.model.forward = forward
    events = []
    t.run_loop(events.append, lambda: stop[0])
    assert events[-1] == {"type": "stopped", "step": 2}
    assert setup.run.status == "paused" and setup.run.load_checkpoint()["step"] == 2


def test_pause_during_loss_check_stops_it_at_once(setup):
    t = make_trainer(setup, TrainConfig(max_steps=100, batch_size=8, eval_batches=50))
    orig, fetched = t.batches.get, [0]

    def get(*a, **k):
        fetched[0] += 1
        return orig(*a, **k)

    t.batches.get = get
    events = []
    t.run_loop(events.append, lambda: fetched[0] >= 3)
    assert fetched[0] < 10
    assert [e["type"] for e in events] == ["stopped"] and events[0]["step"] == 0
    assert setup.run.status == "paused" and t.model.training


def count_written_tokens(model) -> list[int]:
    """Counts the tokens the model writes, in a one-item list."""
    orig, calls = model.stream, [0]

    def stream(*a, **k):
        for token in orig(*a, **k):
            calls[0] += 1
            yield token

    model.stream = stream
    return calls


def test_pause_during_sample_stops_it_at_once(setup):
    cfg = TrainConfig(max_steps=100, batch_size=8, eval_every=1000, eval_batches=1, sample_every=5,
                      sample_tokens=500, checkpoint_every=1000)
    t = make_trainer(setup, cfg)
    calls = count_written_tokens(t.model)
    events = []
    t.run_loop(events.append, lambda: calls[0] >= 3)
    assert "sample" not in {e["type"] for e in events}
    assert events[-1] == {"type": "stopped", "step": 5}
    assert setup.run.status == "paused" and t.model.training


def test_resume_redoes_a_loss_check_that_a_pause_interrupted(setup):
    cfg = TrainConfig(max_steps=20, batch_size=8, eval_every=10, eval_batches=2, sample_every=1000,
                      checkpoint_every=1000)
    t = make_trainer(setup, cfg)
    t.run_loop(lambda e: None, lambda: t.step == 20 and not t.model.training)  # paused in the last loss check
    assert setup.run.status == "paused" and [m["step"] for m in setup.run.metrics()] == [0, 10]
    events = []
    make_trainer(setup, cfg).run_loop(events.append, lambda: False)
    assert [m["step"] for m in setup.run.metrics()] == [0, 10, 20]
    assert [e["type"] for e in events] == ["eval", "finished"]


def test_resume_redoes_a_sample_that_a_pause_interrupted(setup):
    cfg = TrainConfig(max_steps=20, batch_size=8, eval_every=1000, eval_batches=1, sample_every=10,
                      sample_tokens=50, checkpoint_every=1000)
    t = make_trainer(setup, cfg)
    calls = count_written_tokens(t.model)
    t.run_loop(lambda e: None, lambda: t.step == 20 and calls[0] > 50)  # paused in the second sample
    assert setup.run.status == "paused" and [s["step"] for s in setup.run.samples()] == [10]
    make_trainer(setup, cfg).run_loop(lambda e: None, lambda: False)
    assert [s["step"] for s in setup.run.samples()] == [10, 20]
