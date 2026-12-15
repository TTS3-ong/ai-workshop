import math

import pytest
import torch

from aiw_engine.grow import growth_problem, grow_state
from aiw_engine.model import GPT, ModelConfig

SMALL = ModelConfig(vocab_size=16, n_layer=2, n_head=2, n_embd=32, block_size=32)


def trained_small() -> tuple[GPT, torch.Tensor]:
    """A small model that has learned a repeating sequence well."""
    torch.manual_seed(0)
    pattern = torch.randint(0, 16, (24,))
    data = pattern.repeat(20)
    m = GPT(SMALL)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    starts = torch.arange(0, len(data) - SMALL.block_size - 1, 7)
    x = torch.stack([data[s : s + SMALL.block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + SMALL.block_size + 1] for s in starts])
    for _ in range(300):
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    return m, (x, y)


def loss_of(m: GPT, batch) -> float:
    with torch.no_grad():
        return m(*batch)[1].item()


def grown(m: GPT, cfg: ModelConfig) -> GPT:
    big = GPT(cfg)
    big.load_state_dict(grow_state(m.state_dict(), m.cfg, cfg))  # strict: every weight is there, shapes match
    big.eval()
    return big


def test_deeper_and_longer_context_computes_exactly_what_the_old_model_did():
    small, batch = trained_small()
    cfg = ModelConfig(vocab_size=16, n_layer=4, n_head=2, n_embd=32, block_size=64)
    big = grown(small, cfg)
    with torch.no_grad():
        assert torch.allclose(small(batch[0])[0], big(batch[0])[0], atol=1e-5)


def test_wider_model_starts_close_to_the_old_one_and_far_below_a_fresh_one():
    small, batch = trained_small()
    old = loss_of(small, batch)
    assert old < 0.5  # it learned the sequence
    cfg = ModelConfig(vocab_size=16, n_layer=3, n_head=4, n_embd=64, block_size=64)
    new = loss_of(grown(small, cfg), batch)
    fresh = loss_of(GPT(cfg).eval(), batch)
    assert fresh > math.log(16) - 0.5
    assert abs(new - old) < 0.02


def test_the_head_and_the_token_table_stay_one_table():
    small, _ = trained_small()
    cfg = ModelConfig(vocab_size=16, n_layer=3, n_head=4, n_embd=64, block_size=64)
    state = grow_state(small.state_dict(), SMALL, cfg)
    assert torch.equal(state["head.weight"], state["tok_emb.weight"])


@pytest.mark.parametrize(
    "new, problem",
    [
        (ModelConfig(16, 1, 2, 32, 32), "fewer layers"),
        (ModelConfig(16, 2, 1, 32, 32), "fewer attention heads"),
        (ModelConfig(16, 2, 2, 16, 32), "smaller embedding"),
        (ModelConfig(16, 2, 2, 32, 16), "shorter context"),
        (ModelConfig(16, 2, 4, 32, 32), "smaller heads"),
        (ModelConfig(16, 2, 2, 32, 32), "bigger"),
        (ModelConfig(20, 3, 2, 32, 32), "tokenizer"),
    ],
)
def test_shapes_that_are_not_an_upgrade_are_refused(new, problem):
    assert problem in growth_problem(SMALL, new)


def test_a_bigger_shape_is_an_upgrade():
    assert growth_problem(SMALL, ModelConfig(16, 3, 4, 64, 64)) is None
