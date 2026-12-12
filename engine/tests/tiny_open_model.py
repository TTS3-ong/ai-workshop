"""Writes a tiny, randomly initialised open model (Llama layout) to a folder, for tests.

    python tiny_open_model.py <dir>

The folder gets config.json, model.safetensors and tokenizer.json, the same
files the app downloads for a real open model.
"""

import sys
from pathlib import Path

import torch


def main(out: str) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    from aiw_engine.chat import load_conversations, render
    from aiw_engine.tokenizers import BPETokenizer

    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    text = "".join(t for c in load_conversations("chat-basics", folder) for t, _ in render(c))
    tok = BPETokenizer.train(text, 300)
    tok.hf.save(str(folder / "tokenizer.json"))
    torch.manual_seed(0)
    cfg = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        vocab_size=tok.vocab_size,
    )
    LlamaForCausalLM(cfg).save_pretrained(str(folder), safe_serialization=True)


if __name__ == "__main__":
    main(sys.argv[1])
