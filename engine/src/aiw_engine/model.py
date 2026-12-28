"""A small GPT: the same kind of model as ChatGPT or Claude, just much smaller.

Read top to bottom:
  1. Tokens become vectors (token embedding + position embedding).
  2. A stack of Transformer blocks lets every token "look at" the tokens before
     it (self-attention) and then think about what it saw (MLP).
  3. A final layer turns each vector back into a score for every possible next
     token. Training pushes up the score of the token that really came next.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int  # how many different tokens exist
    n_layer: int  # how many Transformer blocks are stacked
    n_head: int  # how many attention "heads" each block has
    n_embd: int  # size of each token's vector
    block_size: int  # how many tokens the model can see at once (context length)
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**d)


class Notes:
    """What one attention layer worked out about the tokens it has read, so writing the next one needn't redo it."""

    def __init__(self, room: int):
        self.room = room  # the most tokens it can hold
        self.read = 0
        self.k = self.v = None

    def add(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store the new tokens' keys and values; returns those of every token so far."""
        if self.k is None:
            B, H, _, D = k.shape
            self.k, self.v = k.new_empty(B, H, self.room, D), v.new_empty(B, H, self.room, D)
        start, self.read = self.read, self.read + k.shape[2]
        self.k[:, :, start : self.read] = k
        self.v[:, :, start : self.read] = v
        return self.k[:, :, : self.read], self.v[:, :, : self.read]


class CausalSelfAttention(nn.Module):
    """Each token gathers information from itself and the tokens before it."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)  # queries, keys, values in one go
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, notes: Notes | None = None) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # split the vectors into heads: (B, heads, T, head_size)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if notes is not None:  # writing: earlier tokens were read before
            k, v = notes.add(k, v)
        # is_causal=True hides future tokens, so the model can't cheat (a single new token has none)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=notes is None or T > 1, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    """A small feed-forward network applied to every token separately."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """One Transformer block: attention then MLP, each with a 'shortcut' (residual)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, notes: Notes | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), notes)
        x = x + self.mlp(self.ln2(x))
        return x


def sample_next(logits: torch.Tensor, temperature: float, top_k: int | None) -> torch.Tensor:
    """Pick the next token id for each row of last-position logits (B, vocab) -> (B, 1)."""
    logits = logits / max(temperature, 1e-6)  # temperature: >1 wilder, <1 safer
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        cutoff = torch.topk(logits, k).values[:, [-1]]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))  # keep only top-k
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # "Weight tying": reading and writing tokens share one table. Saves parameters.
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    @property
    def block_size(self) -> int:
        return self.cfg.block_size

    def num_params(self) -> int:
        """Number of learnable numbers in the model (shared weights counted once)."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            # How surprised was the model by the real next tokens? Lower is better.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Write new tokens one at a time, each time picking from the model's guesses."""
        reader = Reader(self)
        for _ in range(max_new_tokens):
            next_id = sample_next(reader(idx), temperature, top_k)
            idx = torch.cat((idx, next_id), dim=1)
        return idx

    @torch.no_grad()
    def stream(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None
    ) -> Iterator[int]:
        """Like generate for one text, but hands out each new token id as soon as it is picked."""
        reader = Reader(self)
        for _ in range(max_new_tokens):
            next_id = sample_next(reader(idx), temperature, top_k)
            yield int(next_id)
            idx = torch.cat((idx, next_id), dim=1)


class Reader:
    """Scores the next token of a growing text, reading only the tokens it hasn't seen yet.

    Call it with the whole text each time. Once the text is longer than the model's
    context every position shifts, so from there on it reads the full window again.
    """

    def __init__(self, model: GPT):
        self.model = model
        self.notes = [Notes(model.block_size) for _ in model.blocks]

    @torch.no_grad()
    def __call__(self, idx: torch.Tensor) -> torch.Tensor:
        m, T = self.model, idx.shape[1]
        fits = T <= m.block_size
        start = self.notes[0].read if fits else 0
        new = idx[:, start:] if fits else idx[:, -m.block_size :]
        pos = torch.arange(start, start + new.shape[1], device=idx.device)
        x = m.drop(m.tok_emb(new) + m.pos_emb(pos))
        for block, notes in zip(m.blocks, self.notes):
            x = block(x, notes if fits else None)
        return m.head(m.ln_f(x[:, -1, :]))  # (B, vocab): only the last position is needed


def stream_tokens(
    model: nn.Module, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None
) -> Iterator[int]:
    """New token ids one at a time, from any model with stream(...) or only generate(...)."""
    if hasattr(model, "stream"):
        yield from model.stream(idx, max_new_tokens, temperature=temperature, top_k=top_k)
        return
    for _ in range(max_new_tokens):
        idx = model.generate(idx, 1, temperature=temperature, top_k=top_k)
        yield int(idx[0, -1])
