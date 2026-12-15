"""Grow a trained model into a bigger shape, so the bigger one starts with what the smaller one learned.

The old weights are copied into the "corner" of the bigger ones. The new parts are set so that, at first,
the bigger model computes nearly what the old one did:

* New embedding dimensions start at 0, so the old part of each token's vector is unchanged.
* Old attention head h becomes new head h. Its extra dimensions get zero queries, so attention scores are
  unchanged; queries are scaled for the longer head size.
* New heads, new MLP units and new input columns start random (so they can learn), but every weight that
  writes from something new into the residual stream starts at 0.
* New layers are added at the end and start as pass-through: their output projections are 0.
* LayerNorm scales are adjusted for the wider vector (the zeros make its spread smaller).

Growing only deeper (or to a longer context) reproduces the old model exactly. Growing wider is close, not
exact, because LayerNorm then averages over more numbers.
"""

from __future__ import annotations

import math

import torch

from .model import GPT, ModelConfig
from .sizing import count_params


def growth_problem(old: ModelConfig, new: ModelConfig) -> str | None:
    """Why `new` is not an upgrade of `old`, in words for the learner; None when it is."""
    if new.vocab_size != old.vocab_size:
        return "An upgrade must use the same tokenizer as the old model."
    if new.n_layer < old.n_layer:
        return f"An upgrade can't have fewer layers (the old model has {old.n_layer})."
    if new.n_head < old.n_head:
        return f"An upgrade can't have fewer attention heads (the old model has {old.n_head})."
    if new.n_embd < old.n_embd:
        return f"An upgrade can't have a smaller embedding size (the old model has {old.n_embd})."
    if new.block_size < old.block_size:
        return f"An upgrade can't have a shorter context (the old model sees {old.block_size} tokens)."
    if new.n_embd % new.n_head != 0:
        return "The embedding size must be divisible by the number of heads."
    if new.n_embd // new.n_head < old.n_embd // old.n_head:
        return (
            "An upgrade can't have smaller heads: the embedding size divided by the heads "
            f"must be at least {old.n_embd // old.n_head}."
        )
    if count_params(new) <= count_params(old):
        return "An upgrade must be bigger than the old model."
    return None


@torch.no_grad()
def grow_state(old_state: dict[str, torch.Tensor], old: ModelConfig, new: ModelConfig, seed: int = 0) -> dict[str, torch.Tensor]:
    """The weights of a GPT(new) grown from a GPT(old)'s weights (state dict)."""
    problem = growth_problem(old, new)
    if problem:
        raise ValueError(problem)
    torch.manual_seed(seed)
    s = {k: v.clone() for k, v in GPT(new).state_dict().items()}  # a fresh model gives the random parts
    o = {k: v.detach().float() for k, v in old_state.items()}
    n_o, n_n = old.n_embd, new.n_embd
    hs_o, hs_n = n_o // old.n_head, n_n // new.n_head
    # Where old attention dimension i (head h, place j) goes in the new model: head h, place j.
    heads = torch.tensor([h * hs_n + j for h in range(old.n_head) for j in range(hs_o)])
    q_scale = math.sqrt(hs_n / hs_o)  # attention divides by sqrt(head size): keep the scores as they were
    ln_scale = math.sqrt(n_o / n_n)  # the zeros shrink the spread LayerNorm divides by

    def set_ln(name: str) -> None:
        s[f"{name}.weight"][:n_o] = o[f"{name}.weight"] * ln_scale
        s[f"{name}.bias"][:n_o] = o[f"{name}.bias"]

    s["tok_emb.weight"][:, :n_o] = o["tok_emb.weight"]
    s["tok_emb.weight"][:, n_o:] = 0
    s["pos_emb.weight"][: old.block_size, :n_o] = o["pos_emb.weight"]
    s["pos_emb.weight"][: old.block_size, n_o:] = 0

    for layer in range(new.n_layer):
        p = f"blocks.{layer}."
        if layer >= old.n_layer:  # a new layer: pass-through until it learns something
            for w in ("attn.proj.weight", "attn.proj.bias", "mlp.proj.weight", "mlp.proj.bias"):
                s[p + w].zero_()
            continue
        set_ln(p + "ln1")
        set_ln(p + "ln2")

        qkv_w, qkv_b = s[p + "attn.qkv.weight"], s[p + "attn.qkv.bias"]
        old_w, old_b = o[p + "attn.qkv.weight"], o[p + "attn.qkv.bias"]
        for part in range(3):  # queries, keys, values
            rows = part * n_n + heads
            w, b = old_w[part * n_o : (part + 1) * n_o], old_b[part * n_o : (part + 1) * n_o]
            scale = q_scale if part == 0 else 1.0
            qkv_w[rows, :n_o] = w * scale
            qkv_w[rows, n_o:] = 0  # old dimensions ignore the new inputs
            qkv_b[rows] = b * scale
        # Extra places in the old heads: no query, so they add nothing to the attention scores.
        old_head_rows = torch.arange(old.n_head * hs_n)
        extra = old_head_rows[~torch.isin(old_head_rows, heads)]
        qkv_w[extra] = 0
        qkv_b[extra] = 0

        proj_w = s[p + "attn.proj.weight"]
        proj_w.zero_()  # nothing new writes into the residual stream at first
        proj_w[:n_o, heads] = o[p + "attn.proj.weight"]
        s[p + "attn.proj.bias"].zero_()
        s[p + "attn.proj.bias"][:n_o] = o[p + "attn.proj.bias"]

        h_o = 4 * n_o
        fc_w = s[p + "mlp.fc.weight"]
        fc_w[:h_o, :n_o] = o[p + "mlp.fc.weight"]
        fc_w[:h_o, n_o:] = 0
        s[p + "mlp.fc.bias"][:h_o] = o[p + "mlp.fc.bias"]
        mp_w = s[p + "mlp.proj.weight"]
        mp_w.zero_()
        mp_w[:n_o, :h_o] = o[p + "mlp.proj.weight"]
        s[p + "mlp.proj.bias"].zero_()
        s[p + "mlp.proj.bias"][:n_o] = o[p + "mlp.proj.bias"]

    set_ln("ln_f")
    s["head.weight"] = s["tok_emb.weight"]  # one table for reading and writing tokens, as in GPT
    return s
