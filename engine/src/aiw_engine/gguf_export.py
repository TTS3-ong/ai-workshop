"""Save a trained model as one GGUF file, for LM Studio and other apps built on llama.cpp.

Our own GPT has the same layout as GPT-2, so it is saved as a GPT-2 model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from tokenizers import pre_tokenizers

from .chat import ASSISTANT, END, USER, clean_for_chat
from .model import ModelConfig
from .runs import Run
from .tokenizers import BPETokenizer, CharTokenizer, Tokenizer, load_tokenizer

LAYER = {"ln1": "attn_norm", "attn.qkv": "attn_qkv", "attn.proj": "attn_output", "ln2": "ffn_norm", "mlp.fc": "ffn_up", "mlp.proj": "ffn_down"}
OUTSIDE = {"tok_emb.weight": "token_embd.weight", "pos_emb.weight": "position_embd.weight",
           "ln_f.weight": "output_norm.weight", "ln_f.bias": "output_norm.bias"}


def _name(ours: str) -> str:
    """A weight's name in a GGUF file."""
    if ours in OUTSIDE:
        return OUTSIDE[ours]
    _, i, rest = ours.split(".", 2)
    part, kind = rest.rsplit(".", 1)
    return f"blk.{i}.{LAYER[part]}.{kind}"


def _as_bytes(text: str) -> str:
    """The text the way GPT-2 vocabularies write it: one printable character for each byte."""
    return "".join(piece for piece, _ in pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False).pre_tokenize_str(text))


def _vocabulary(tok: Tokenizer) -> tuple[list[str], list[str]]:
    """Every token in id order, and the merges, as a GPT-2 vocabulary."""
    if isinstance(tok, BPETokenizer):
        vocab = tok.hf.get_vocab()
        merges = json.loads(tok.hf.to_str())["model"]["merges"]
        return sorted(vocab, key=vocab.get), [m if isinstance(m, str) else " ".join(m) for m in merges]
    assert isinstance(tok, CharTokenizer)
    tokens = [_as_bytes(c) for c in tok.itos]
    # A character of several bytes is put together from them, one after the other.
    merges = dict.fromkeys(f"{t[:k]} {t[k]}" for t in tokens for k in range(1, len(t)))
    return tokens, list(merges)


def _end(tok: Tokenizer, tokens: list[str], chats: bool) -> int:
    """The token that ends a reply. A model that doesn't chat gets one it never writes: without any, llama.cpp picks one itself."""
    if chats:
        # Not every tokenizer has one token for the blank line at the end. Then a reply already ends with its first line.
        for text in (END, END[0]):
            if _as_bytes(text) in tokens:
                return tokens.index(_as_bytes(text))
    # The byte 255 is in no text, and every word-piece vocabulary has all bytes.
    return tokens.index("ÿ") if tok.kind == "bpe" else 0


def chat_template(clean: dict | None, chats: bool) -> str:
    """How an app writes out a conversation for the model."""
    if not chats:  # it only continues text
        return "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    said = "{{ m['content'] | trim" + (" | lower" if (clean or {}).get("lowercase") else "") + " }}"
    user, assistant = (json.dumps(clean_for_chat(x, clean)) for x in (USER, ASSISTANT))
    newline, end = json.dumps("\n"), json.dumps(END)
    return (
        "{% for m in messages %}"
        "{% if m['role'] == 'user' %}{{ " + user + " }}" + said + "{{ " + newline + " }}"
        "{% elif m['role'] == 'assistant' %}{{ " + assistant + " }}" + said + "{{ " + end + " }}{% endif %}"
        "{% endfor %}{{ " + assistant + " }}"
    )


def export_gguf(run: Run, name: str, path: Path) -> None:
    """Write the run's model and tokenizer to `path`. Raises ValueError for a model that can't be saved this way."""
    from gguf import GGMLQuantizationType, GGUFWriter, LlamaFileType, TokenType

    ckpt = run.load_weights()
    if "open_model" in ckpt:
        raise ValueError("Only models you trained yourself can be saved for LM Studio, not open models.")
    cfg = ModelConfig.from_dict(ckpt["model_cfg"])
    tok = load_tokenizer(run.dir / "tokenizer.json")
    tokens, merges = _vocabulary(tok)
    chats = bool(run.settings.get("dataset"))

    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    w = GGUFWriter(tmp, "gpt2")
    try:
        w.add_name(name)
        w.add_block_count(cfg.n_layer)
        w.add_context_length(cfg.block_size)
        w.add_embedding_length(cfg.n_embd)
        w.add_feed_forward_length(4 * cfg.n_embd)
        w.add_head_count(cfg.n_head)
        w.add_layer_norm_eps(1e-5)
        w.add_file_type(LlamaFileType.MOSTLY_F16)
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre("gpt-2")
        w.add_token_list(tokens)
        w.add_token_types([TokenType.NORMAL] * len(tokens))
        w.add_token_merges(merges)
        w.add_bos_token_id(_end(tok, tokens, chats=False))
        w.add_eos_token_id(_end(tok, tokens, chats))
        w.add_add_bos_token(False)
        w.add_add_eos_token(False)
        w.add_chat_template(chat_template(run.settings.get("clean"), chats))
        for ours, weight in ckpt["model"].items():
            if ours == "head.weight":  # the same table as tok_emb.weight
                continue
            theirs = _name(ours)
            # Half precision, except for the few small ones that llama.cpp wants in full.
            half = weight.ndim == 2 and theirs != "position_embd.weight"
            data = (weight.half() if half else weight.float()).numpy()
            w.add_tensor(theirs, data, raw_dtype=GGMLQuantizationType.F16 if half else GGMLQuantizationType.F32)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        os.replace(tmp, path)
    except BaseException:
        w.close()
        tmp.unlink(missing_ok=True)
        raise
