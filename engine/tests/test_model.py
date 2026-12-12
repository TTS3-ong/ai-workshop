import math

import torch

from aiw_engine.model import GPT, ModelConfig

CFG = ModelConfig(vocab_size=50, n_layer=2, n_head=2, n_embd=32, block_size=16)


def test_forward_shapes_and_loss():
    m = GPT(CFG)
    x = torch.randint(0, 50, (3, 16))
    logits, loss = m(x, x)
    assert logits.shape == (3, 16, 50) and loss.ndim == 0
    assert abs(loss.item() - math.log(50)) < 1.0  # untrained ≈ uniform


def test_forward_without_targets_has_no_loss():
    _, loss = GPT(CFG)(torch.randint(0, 50, (1, 8)))
    assert loss is None


def test_generate_extends_and_crops_context():
    m = GPT(CFG)
    out = m.generate(torch.zeros((1, 1), dtype=torch.long), 40, top_k=5)
    assert out.shape == (1, 41) and out.max() < 50  # longer than block_size works


def test_overfits_tiny_batch():
    torch.manual_seed(0)
    m = GPT(CFG)
    x = torch.randint(0, 50, (2, 16))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(150):
        _, loss = m(x, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5


def test_config_roundtrip():
    assert ModelConfig.from_dict(CFG.to_dict()) == CFG


def test_sample_next_respects_top_k():
    from aiw_engine.model import sample_next

    logits = torch.tensor([[0.0, 5.0, 1.0]])
    for _ in range(20):
        assert sample_next(logits, 1.0, 1).tolist() == [[1]]


def test_gpt_loss_ignores_minus_100():
    import torch.nn.functional as F

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=10, n_layer=1, n_head=1, n_embd=8, block_size=6)
    model = GPT(cfg)
    x = torch.randint(10, (1, 6))
    targets = torch.full((1, 6), -100)
    targets[0, 3] = 7
    logits, loss = model(x, targets)
    expected = F.cross_entropy(logits[0, 3:4], torch.tensor([7]))
    assert torch.allclose(loss, expected)
    assert model.block_size == 6
