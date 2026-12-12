import functools
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
import tiny_open_model  # noqa: E402


@pytest.fixture(scope="session")
def tiny_model_files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny-open-model")
    tiny_open_model.main(str(folder))
    return folder


@pytest.fixture
def data_dir(tmp_path, tiny_model_files):
    shutil.copytree(tiny_model_files, tmp_path / "models" / "smollm2-135m")
    return tmp_path


def test_offline_flags_are_set_on_import():
    import aiw_engine.openmodels  # noqa: F401

    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_catalog_and_urls():
    from aiw_engine.openmodels import OPEN_MODELS, file_url

    assert list(OPEN_MODELS) == ["smollm2-135m", "smollm2-360m", "qwen2.5-0.5b"]
    m = OPEN_MODELS["smollm2-135m"]
    assert m.name == "SmolLM2 135M" and m.license == "Apache-2.0" and m.params == 134_515_008
    assert file_url(m, "config.json") == "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/config.json"


def test_is_downloaded_needs_every_file(tmp_path):
    from aiw_engine.openmodels import is_downloaded, model_dir

    d = model_dir(tmp_path, "smollm2-135m")
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / "tokenizer.json").write_text("{}")
    (d / "model.safetensors.part").write_bytes(b"half")
    assert not is_downloaded(tmp_path, "smollm2-135m")
    (d / "model.safetensors.part").rename(d / "model.safetensors")
    assert is_downloaded(tmp_path, "smollm2-135m")


def test_tiny_open_model_loads_trains_and_generates(data_dir):
    from aiw_engine.chat import ChatExamples, load_conversations
    from aiw_engine.openmodels import load_open_model

    model, tok = load_open_model(data_dir, "smollm2-135m", 512)
    assert model.block_size == 128  # the tiny model's own limit is smaller than 512
    ex = ChatExamples(load_conversations("chat-basics", data_dir), tok, model.block_size)
    x, y = ex.get("train", 2, "cpu")
    _, loss = model(x, y)
    assert torch.isfinite(loss)
    out = model.generate(x[:1, :5], 3, temperature=1.0, top_k=10)
    assert out.shape == (1, 8)


def _count_tokens_fed(model) -> list[int]:
    """Record how many new tokens each call of the Hugging Face model is given."""
    fed: list[int] = []
    forward = model.hf.forward

    @functools.wraps(forward)  # keeps the signature, so the model's cache argument is found
    def counting(*args, **kwargs):
        fed.append(int(kwargs["input_ids"].shape[1]))
        return forward(*args, **kwargs)

    model.hf.forward = counting
    return fed


def test_open_model_reply_feeds_one_token_per_step_after_the_prompt(data_dir):
    from aiw_engine.chat import write_reply
    from aiw_engine.openmodels import load_open_model

    model, tok = load_open_model(data_dir, "smollm2-135m")
    fed = _count_tokens_fed(model)
    write_reply(model, tok, "User: hello there\n\nAssistant: ", 20, 1.0, None, "cpu")
    assert len(fed) >= 2
    assert fed[0] > 1 and all(n == 1 for n in fed[1:])


def test_cached_stream_matches_uncached_generation(data_dir):
    from aiw_engine.openmodels import load_open_model

    model, tok = load_open_model(data_dir, "smollm2-135m")
    start = torch.tensor([tok.encode("User: hello there\n\nAssistant: ")], dtype=torch.long)
    plain = model.generate(start, 12, temperature=1.0, top_k=1)[0, start.shape[1]:].tolist()
    assert list(model.stream(start, 12, temperature=1.0, top_k=1)) == plain


def test_stream_never_feeds_more_than_the_context(data_dir):
    from aiw_engine.openmodels import load_open_model

    model, _ = load_open_model(data_dir, "smollm2-135m")
    fed = _count_tokens_fed(model)
    start = torch.randint(1, 250, (1, 100))
    out = list(model.stream(start, 200, temperature=1.0, top_k=5))
    assert len(out) == 200
    seen = 0
    for n in fed:  # re-primes start a fresh window, which itself fits
        seen = n if n > 1 else seen + 1
        assert seen <= model.block_size
