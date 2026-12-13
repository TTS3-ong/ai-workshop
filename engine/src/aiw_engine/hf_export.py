"""Save a trained model as a standard Hugging Face folder, ready to upload to huggingface.co.

The folder loads with transformers' AutoModelForCausalLM and AutoTokenizer.
Our own GPT has the same layout as GPT-2 (with exact GELU), so it is saved as a
GPT-2 model; a fine-tuned open model keeps its own architecture.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from .model import ModelConfig
from .openmodels import load_open_model
from .runs import Run
from .tokenizers import UNKNOWN

NOT_EMPTY = "Choose an empty folder for the Hugging Face files."


def _gpt2_weights(sd: dict, n_layer: int) -> dict:
    """Our GPT's weight names (and nn.Linear shapes) as GPT-2's (whose Conv1D stores them transposed)."""
    out = {
        "transformer.wte.weight": sd["tok_emb.weight"],
        "transformer.wpe.weight": sd["pos_emb.weight"],
        "transformer.ln_f.weight": sd["ln_f.weight"],
        "transformer.ln_f.bias": sd["ln_f.bias"],
    }
    pairs = [("ln1", "ln_1", False), ("ln2", "ln_2", False), ("attn.qkv", "attn.c_attn", True),
             ("attn.proj", "attn.c_proj", True), ("mlp.fc", "mlp.c_fc", True), ("mlp.proj", "mlp.c_proj", True)]
    for i in range(n_layer):
        for ours, theirs, linear in pairs:
            w = sd[f"blocks.{i}.{ours}.weight"]
            out[f"transformer.h.{i}.{theirs}.weight"] = w.t().contiguous() if linear else w
            out[f"transformer.h.{i}.{theirs}.bias"] = sd[f"blocks.{i}.{ours}.bias"]
    return out


def _save_own_model(ckpt: dict, folder: Path) -> None:
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = ModelConfig.from_dict(ckpt["model_cfg"])
    config = GPT2Config(
        vocab_size=cfg.vocab_size, n_positions=cfg.block_size, n_embd=cfg.n_embd, n_layer=cfg.n_layer,
        n_head=cfg.n_head, n_inner=4 * cfg.n_embd, activation_function="gelu", layer_norm_epsilon=1e-5,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, tie_word_embeddings=True,
        bos_token_id=None, eos_token_id=None,
    )
    model = GPT2LMHeadModel(config)
    model.load_state_dict(_gpt2_weights(ckpt["model"], cfg.n_layer), strict=False)
    model.tie_weights()
    model.save_pretrained(str(folder), safe_serialization=True)


def _hf_tokenizer(run: Run):
    """Our tokenizer as a transformers tokenizer."""
    from tokenizers import Regex, decoders, models, pre_tokenizers
    from tokenizers import Tokenizer as HFTokenizer
    from transformers import PreTrainedTokenizerFast

    data = json.loads((run.dir / "tokenizer.json").read_text(encoding="utf-8"))
    if data["kind"] == "bpe":
        return PreTrainedTokenizerFast(tokenizer_object=HFTokenizer.from_str(data["tokenizer"]))
    # Characters: one token per character, unknown ones become id 0, decoding joins without spaces.
    vocab = {c: i for i, c in enumerate([UNKNOWN] + [c for c in data["chars"] if c != UNKNOWN])}
    hf = HFTokenizer(models.WordLevel(vocab, unk_token=UNKNOWN))
    hf.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    hf.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=hf, unk_token=UNKNOWN)


def export_hf(run: Run, folder: Path, data_dir: Path) -> None:
    """Write the run's model and tokenizer to `folder` (new or empty). Raises ValueError if not empty."""
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(NOT_EMPTY)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        ckpt = run.load_weights()
        if "open_model" in ckpt:
            model, _ = load_open_model(data_dir, ckpt["open_model"], ckpt.get("block_size", 512))
            model.load_state_dict(ckpt["model"])
            model.hf.save_pretrained(str(folder), safe_serialization=True)
        else:
            _save_own_model(ckpt, folder)
        _hf_tokenizer(run).save_pretrained(str(folder))
        # Name the class every transformers version knows, and keep spaces exactly as the model wrote them.
        cfg_path = folder / "tokenizer_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg.update(tokenizer_class="PreTrainedTokenizerFast", clean_up_tokenization_spaces=False)
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    except BaseException:
        for p in folder.iterdir():  # leave nothing half-written behind
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        raise
