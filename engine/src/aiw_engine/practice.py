"""Reward learning: the model practises sums and is rewarded for correct answers.

Each step the model tries every sum several times, writing freely. The tries
that got the right answer are made more likely, the wrong ones less likely,
compared with the other tries at the same sum. Nobody shows the model the
answer; it only learns whether its own answer was right.
"""

from __future__ import annotations

import random
from collections import defaultdict

import torch
import torch.nn.functional as F

from .arithmetic import problem, read_answer
from .data import CleanOptions, clean_text
from .runs import Run
from .tokenizers import Tokenizer
from .train import Trainer, TrainConfig

TRIES = 8  # tries per sum and step
TEST_SUMS = 100  # sums the model never practises on, to measure how many it gets right
SAMPLE_SUMS = 3
TEST_SEED = 4242


def advantages(rewards: torch.Tensor, tries: int) -> torch.Tensor:
    """How much better each try did than the average try at the same sum."""
    r = rewards.view(-1, tries)
    return (r - r.mean(dim=1, keepdim=True)).flatten()


def answer_mask(ids: torch.Tensor, newline_ids: set[int]) -> torch.Tensor:
    """1 for the tokens of each answer up to and including its line end, 0 after it."""
    is_nl = torch.isin(ids, torch.tensor(sorted(newline_ids), dtype=ids.dtype, device=ids.device)).int()
    after = (is_nl.cumsum(dim=1) - is_nl) > 0
    return (~after).int()


class PracticeTrainer(Trainer):
    """A Trainer whose steps reward correct sums instead of predicting text."""

    def __init__(
        self,
        run: Run,
        train_cfg: TrainConfig,
        tok: Tokenizer,
        model: torch.nn.Module,
        device: str,
        *,
        steps: bool,
        clean: dict | None,
        ckpt_meta: dict,
    ):
        super().__init__(run, train_cfg, tok, model, None, device, ckpt_meta=ckpt_meta)  # type: ignore[arg-type]
        self.steps = steps
        self.clean = CleanOptions(**(clean or {}))
        self.newline_ids = {i for i in range(tok.vocab_size) if "\n" in tok.decode([i])}
        self.max_answer = 50 if steps else 6  # tokens: the longest worked answer is 46 characters
        rng = random.Random(TEST_SEED)
        self.test = [problem(rng, steps) for _ in range(TEST_SUMS)]

    # --- writing answers ----------------------------------------------------
    def _encode(self, prompt: str) -> list[int]:
        return self.tok.encode(clean_text(prompt, self.clean))

    def _write(self, prompts: list[list[int]], greedy: bool) -> list[torch.Tensor]:
        """Each prompt's answer, written token by token (prompts of the same length together)."""
        out: list[torch.Tensor] = [torch.empty(0)] * len(prompts)
        groups: dict[int, list[int]] = defaultdict(list)
        for i, p in enumerate(prompts):
            groups[len(p)].append(i)
        nl = torch.tensor(sorted(self.newline_ids), dtype=torch.long, device=self.device)
        self.model.eval()
        try:
            with torch.no_grad():
                for idxs in groups.values():
                    x = torch.tensor([prompts[i] for i in idxs], dtype=torch.long, device=self.device)
                    start = x.shape[1]
                    done = torch.zeros(len(idxs), dtype=torch.bool, device=self.device)
                    for _ in range(self.max_answer):
                        self._check_stop()
                        with self._autocast():
                            logits, _ = self.model(x[:, -self.model.block_size:])
                        last = logits[:, -1, :].float()
                        nxt = last.argmax(-1, keepdim=True) if greedy else torch.multinomial(F.softmax(last, -1), 1)
                        x = torch.cat((x, nxt), dim=1)
                        done |= torch.isin(nxt[:, 0], nl)
                        if bool(done.all()):
                            break
                    for j, i in enumerate(idxs):
                        out[i] = x[j, start:]
        finally:
            self.model.train()
        return out

    def _text(self, answer: torch.Tensor) -> str:
        return self.tok.decode(answer.tolist()).split("\n", 1)[0]

    def _correct(self, answer: torch.Tensor, want: int) -> bool:
        return read_answer(self._text(answer), self.steps) == want

    # --- one step -----------------------------------------------------------
    def _train_step(self) -> tuple[dict, int]:
        rng = random.Random(self.cfg.seed * 1_000_003 + self.step)
        sums = [problem(rng, self.steps) for _ in range(self.cfg.batch_size)]
        prompts = [self._encode(p) for p, _ in sums for _ in range(TRIES)]
        answers = self._write(prompts, greedy=False)
        rewards = torch.tensor([float(self._correct(a, sums[i // TRIES][1])) for i, a in enumerate(answers)])
        fields = {"reward": float(rewards.mean())}
        adv = advantages(rewards, TRIES)
        if not bool(adv.any()):
            return fields, 0  # every try at each sum scored the same: nothing to learn from

        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, (p, a) in enumerate(zip(prompts, answers)):
            if len(a):
                groups[(len(p), len(a))].append(i)
        total = torch.zeros((), device=self.device)
        count = torch.zeros((), device=self.device)
        for (_, n), idxs in groups.items():
            ans = torch.stack([answers[i] for i in idxs])
            seq = torch.cat((torch.tensor([prompts[i] for i in idxs], dtype=torch.long, device=self.device), ans), dim=1)
            seq = seq[:, -(self.model.block_size + 1):]
            with self._autocast():
                logits, _ = self.model(seq[:, :-1])
            logp = F.log_softmax(logits.float(), dim=-1).gather(-1, seq[:, 1:].unsqueeze(-1)).squeeze(-1)[:, -n:]
            mask = answer_mask(ans, self.newline_ids).float()
            a = adv[idxs].to(self.device)
            total = total - (a[:, None] * logp * mask).sum()
            count = count + mask.sum()
        self._learn(total / count.clamp(min=1))
        return fields, int(count.item())

    # --- measuring ----------------------------------------------------------
    def _test_answers(self, n: int) -> list[torch.Tensor]:
        return self._write([self._encode(p) for p, _ in self.test[:n]], greedy=True)

    def _eval(self, emit) -> None:
        answers = self._test_answers(TEST_SUMS)
        accuracy = sum(self._correct(a, want) for a, (_, want) in zip(answers, self.test)) / TEST_SUMS
        self.run.append_metric({"step": self.step, "accuracy": accuracy})
        emit({"type": "eval", "step": self.step, "accuracy": accuracy})

    def _sample(self) -> str:
        answers = self._test_answers(SAMPLE_SUMS)
        lines = []
        for a, (p, want) in zip(answers, self.test):
            mark = "✓" if self._correct(a, want) else "✗"
            lines.append(f"{p.strip()}{self._text(a)}  {mark}")
        return "\n".join(lines)
