import shutil
import sys
from pathlib import Path

import pytest
import torch

from aiw_engine.hf_export import export_hf
from aiw_engine.model import GPT, ModelConfig
from aiw_engine.openmodels import load_open_model
from aiw_engine.runs import RunStore
from aiw_engine.tokenizers import BPETokenizer, CharTokenizer

TEXT = "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n"


def own_run(tmp_path, tok):
    cfg = ModelConfig(tok.vocab_size, 2, 2, 32, 16)
    torch.manual_seed(0)
    model = GPT(cfg)
    for p in model.parameters():  # trained-looking weights, biases included
        p.data.normal_(0, 0.1)
    run = RunStore(tmp_path / "runs").create("mine", {"kind": "pretrain", "model": cfg.to_dict()})
    tok.save(run.dir / "tokenizer.json")
    run.save_checkpoint({"model": model.state_dict(), "model_cfg": cfg.to_dict(), "step": 5})
    return run, model


def same_outputs(folder, model, tok, text):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(str(folder))
    ids = hf_tok(text)["input_ids"]
    assert ids == tok.encode(text)
    hf = AutoModelForCausalLM.from_pretrained(str(folder)).eval()
    x = torch.tensor([ids[:16]])
    with torch.no_grad():
        ours, _ = model.eval()(x)
        theirs = hf(x).logits
    assert torch.allclose(ours, theirs, atol=1e-4)
    assert hf_tok.decode(ids) == tok.decode(ids)


@pytest.mark.parametrize("make_tok", [lambda: CharTokenizer.train(TEXT), lambda: BPETokenizer.train(TEXT * 20, 300)])
def test_own_models_load_in_transformers_with_the_same_outputs(tmp_path, make_tok):
    tok = make_tok()
    run, model = own_run(tmp_path, tok)
    export_hf(run, tmp_path / "out", tmp_path)
    assert (tmp_path / "out" / "config.json").exists() and (tmp_path / "out" / "model.safetensors").exists()
    same_outputs(tmp_path / "out", model, tok, "Speak, citizen!\nAll: zé")


def test_a_fine_tuned_open_model_loads_in_transformers_with_its_own_weights(tmp_path):
    sys.path.insert(0, str(Path(__file__).parent))
    import tiny_open_model

    data = tmp_path / "data"
    tiny_open_model.main(str(data / "models" / "smollm2-135m"))
    model, tok = load_open_model(data, "smollm2-135m", 64)
    for p in model.parameters():
        p.data.add_(0.05)  # fine-tuned: different from the downloaded base
    run = RunStore(data / "runs").create("chat", {"kind": "open", "open_model": "smollm2-135m"})
    tok.save(run.dir / "tokenizer.json")
    run.save_checkpoint({"model": model.state_dict(), "open_model": "smollm2-135m", "block_size": 64, "step": 3})
    export_hf(run, tmp_path / "out", data)
    same_outputs(tmp_path / "out", model, tok, "Hello! Who are you?")


def test_a_folder_that_is_not_empty_is_refused(tmp_path):
    run, _ = own_run(tmp_path, CharTokenizer.train(TEXT))
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("mine")
    with pytest.raises(ValueError, match="Choose an empty folder"):
        export_hf(run, out, tmp_path)
    assert [p.name for p in out.iterdir()] == ["keep.txt"]


def test_the_tokenizer_files_load_in_older_transformers_too(tmp_path):
    import json

    run, _ = own_run(tmp_path, CharTokenizer.train(TEXT))
    export_hf(run, tmp_path / "out", tmp_path)
    cfg = json.loads((tmp_path / "out" / "tokenizer_config.json").read_text())
    assert cfg["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert cfg["clean_up_tokenization_spaces"] is False
