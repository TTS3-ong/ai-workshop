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


def rereading_everything(model, idx, n, top_k=None):
    """Writing without a memory: the whole window is read again for every token."""
    from aiw_engine.model import sample_next

    with torch.no_grad():
        for _ in range(n):
            logits, _ = model(idx[:, -model.block_size:])
            idx = torch.cat((idx, sample_next(logits[:, -1, :], 1.0, top_k)), dim=1)
    return idx


def test_writing_reads_only_new_tokens_and_gives_the_same_text():
    """Past the end of the context (16) too, and for several texts at once."""
    torch.manual_seed(0)
    model = GPT(CFG).eval()
    start = torch.randint(0, 50, (3, 5))
    expected = rereading_everything(model, start, 30, top_k=1)
    assert model.generate(start, 30, top_k=1).tolist() == expected.tolist()
    torch.manual_seed(7)
    drawn = rereading_everything(model, start[:1], 30)
    torch.manual_seed(7)
    assert list(model.stream(start[:1], 30)) == drawn[0, 5:].tolist()


def test_a_reader_gives_the_same_scores_as_the_whole_model():
    from aiw_engine.model import Reader

    torch.manual_seed(0)
    model = GPT(CFG).eval()
    text = torch.randint(0, 50, (2, 20))
    reader, shown = Reader(model), []
    model.blocks[0].register_forward_pre_hook(lambda _m, args: shown.append(args[0].shape[1]))
    for n in range(4, 21):
        got = reader(text[:, :n])
        read = shown[-1]
        want = model(text[:, max(0, n - 16) : n])[0][:, -1]
        assert torch.allclose(got, want, atol=1e-5), n
        assert read == (4 if n == 4 else 1 if n <= 16 else 16)
