import jinja2
import numpy as np
import pytest

from aiw_engine.chat import chat_prompt, clean_for_chat
from aiw_engine.gguf_export import chat_template, export_gguf
from aiw_engine.tokenizers import BPETokenizer, CharTokenizer
from test_hf_export import TEXT, own_run
from test_share import FAST, client, wait_status  # noqa: F401 (client is a fixture)

WORDS = BPETokenizer.train((TEXT + "\n\n") * 20, 300)
NO_BLANK_LINE = BPETokenizer.train(TEXT * 20, 300)
CHARS = CharTokenizer.train(TEXT + "é€")


def read(path):
    from gguf import GGUFReader

    r = GGUFReader(path)
    return {k: f.contents() for k, f in r.fields.items()}, {t.name: t for t in r.tensors}


@pytest.mark.parametrize("tok", [WORDS, CHARS], ids=["word pieces", "characters"])
def test_all_weights_and_tokens_are_in_the_file(tmp_path, tok):
    run, model = own_run(tmp_path, tok)
    export_gguf(run, "My model", tmp_path / "x.gguf")
    fields, tensors = read(tmp_path / "x.gguf")
    assert (fields["general.architecture"], fields["general.name"]) == ("gpt2", "My model")
    assert (fields["gpt2.context_length"], fields["gpt2.block_count"], fields["gpt2.attention.head_count"]) == (
        model.cfg.block_size, model.cfg.n_layer, model.cfg.n_head)
    assert len(fields["tokenizer.ggml.tokens"]) == tok.vocab_size
    assert len(tensors) == len(model.state_dict()) - 1  # the output shares the first table
    for theirs, ours in [("token_embd.weight", "tok_emb.weight"), ("position_embd.weight", "pos_emb.weight"),
                         ("blk.1.attn_qkv.weight", "blocks.1.attn.qkv.weight"), ("blk.0.ffn_down.bias", "blocks.0.mlp.proj.bias")]:
        want = model.state_dict()[ours].numpy()
        assert tensors[theirs].data.shape == want.shape
        assert np.allclose(tensors[theirs].data, want, atol=1e-3)
    assert [p.name for p in tmp_path.glob("x.*")] == ["x.gguf"]


def test_a_chat_ends_its_replies_with_the_blank_line(tmp_path):
    ends = {}
    for name, tok in (("words", WORDS), ("no blank line", NO_BLANK_LINE), ("chars", CHARS)):
        for dataset in (None, "everyday-chat"):
            run, _ = own_run(tmp_path / f"{name}{dataset}", tok)
            run.settings["dataset"] = dataset
            export_gguf(run, "x", tmp_path / "x.gguf")
            fields, _ = read(tmp_path / "x.gguf")
            ends[name, dataset] = fields["tokenizer.ggml.tokens"][fields["tokenizer.ggml.eos_token_id"]]
    # A model that only continues text stops at a token it never writes.
    assert ends == {("words", "everyday-chat"): "ĊĊ", ("no blank line", "everyday-chat"): "Ċ", ("chars", "everyday-chat"): "Ċ",
                    ("words", None): "ÿ", ("no blank line", None): "ÿ", ("chars", None): "ï¿½"}


@pytest.mark.parametrize("clean", [None, {"lowercase": True}])
def test_conversations_look_like_in_the_app(clean):
    history = [{"role": "user", "content": "Hi there "}, {"role": "assistant", "content": 'Say "Hello"!'}]
    messages = [{"role": "system", "content": "Be nice"}, *history, {"role": "user", "content": "One more"}]
    shown = jinja2.Template(chat_template(clean, chats=True)).render(messages=messages)
    assert shown == clean_for_chat(chat_prompt(history, "One more"), clean)
    assert jinja2.Template(chat_template(clean, chats=False)).render(messages=[{"role": "user", "content": "ROMEO:"}]) == "ROMEO:"


def test_the_app_can_save_a_model_for_lm_studio(client, tmp_path):
    body = {"name": "Bard", "source": "shakespeare", "tokenizer": {"kind": "char"}, "preset": "tiny",
            "train": {"max_steps": 5, "batch_size": 4, **FAST}}
    rid = client.post("/runs", json=body).json()["id"]
    path = tmp_path / "bard.gguf"
    assert client.post(f"/runs/{rid}/export-gguf", json={"path": str(path)}).status_code == 400  # not trained yet
    client.post(f"/runs/{rid}/start")
    wait_status(client, rid, "finished")
    assert client.post(f"/runs/{rid}/export-gguf", json={"path": str(path)}).json() == {"path": str(path)}
    assert read(path)[0]["general.name"] == "Bard"
    r = client.post(f"/runs/{rid}/export-gguf", json={"path": str(tmp_path / "nowhere" / "x.gguf")})
    assert r.status_code == 400 and "could not be saved" in r.json()["error"]


def test_open_models_are_refused(tmp_path):
    run, model = own_run(tmp_path, CHARS)
    run.save_checkpoint({"model": model.state_dict(), "open_model": "smollm2-135m", "step": 1})
    with pytest.raises(ValueError, match="not open models"):
        export_gguf(run, "x", tmp_path / "x.gguf")
    assert not list(tmp_path.glob("x.*"))
