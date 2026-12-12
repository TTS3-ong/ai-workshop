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
