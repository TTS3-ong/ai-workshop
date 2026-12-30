"""Reward learning: the model practises tasks and is rewarded for correct answers.

The tasks are sums, or for a chat model questions whose answers can be checked.
Each step the model tries every task several times, writing freely. The tries
that got the right answer are made more likely, the wrong ones less likely,
compared with the other tries at the same task. Nobody shows the model the
answer; it only learns whether its own answer was right.
"""

from __future__ import annotations

import contextlib
import random
from typing import Callable, ContextManager, Iterator, NamedTuple, Protocol

import torch
import torch.nn.functional as F

from .arithmetic import problem, read_answer
from .chat import clean_for_chat, drop_unknown
from .chat_tasks import ABOUT_THE_USER, SKILLS, chat_task, fact_questions, is_right
from .data import CleanOptions, clean_text
from .hardware import HardwareInfo
from .model import ModelConfig, Reader
from .runs import Run
from .sizing import Fit, assess
from .tokenizers import Tokenizer
from .train import Trainer, TrainConfig

TRIES = 8  # tries per task and step
CHAT_TRIES = 4  # fewer, for more tasks per step: chat tasks differ more than sums
SAMPLES = 3
TEST_SEED = 4242
BOT_TEST = 50  # questions of each skill in the bot test


class Task(NamedTuple):
    prompt: str
    right: Callable[[str], bool]  # is this answer right?


class Tasks(Protocol):
    """What is practised. An answer is one line, at most `max_answer` tokens long."""

    max_answer: int
    test: list[Task]  # never practised, to measure how many the model gets right

    def new(self, rng: random.Random) -> Task: ...


class Sums:
    def __init__(self, steps: bool, clean: dict | None = None):
        self.steps = steps
        self.clean = CleanOptions(**(clean or {}))
        self.max_answer = 50 if steps else 6  # the longest worked answer is 46 characters
        rng = random.Random(TEST_SEED)
        self.test = [self.new(rng) for _ in range(100)]

    def new(self, rng: random.Random) -> Task:
        prompt, want = problem(rng, self.steps)
        return Task(clean_text(prompt, self.clean), lambda answer: read_answer(answer, self.steps) == want)


class ChatTasks:
    """Tasks of all skills. Those the model's tokenizer can't write are left out,
    and without `notes` those about the user: only a bot with a memory learned to use notes.

    Memory comes up twice as often as the others. In equal parts with "not told", a small model learned to
    say "You did not tell me yet" about things it was told: 39 instead of 59 of 80 right. This way it got 65.
    """

    def __init__(self, tok: Tokenizer, clean: dict | None = None, notes: bool = True):
        self.tok, self.clean = tok, clean
        self.max_answer = 80  # the longest answer is 64 characters
        self.max_test_answer = 110  # and the longest one about a fact 85
        rng = random.Random(TEST_SEED)
        self.skills = [s for s in SKILLS if (notes or s not in ABOUT_THE_USER) and any(self._try(rng, s) for _ in range(50))]
        if not self.skills:
            raise ValueError("This model can't write any of the chat tasks.")
        self._tested: frozenset[str] = frozenset()
        n = len(self.skills)
        tests = [self._task(rng, self.skills[i % n]) for i in range(BOT_TEST * n)]
        self._tested = frozenset(t.prompt for t in tests)
        self.test = tests[:160]
        self.bot_test = {skill: tests[i::n] for i, skill in enumerate(self.skills)}  # the same questions every time
        about_facts = [t for q in fact_questions() if (t := self._written(*q))]
        if len(about_facts) >= BOT_TEST:  # facts are only asked in the test: guessing can't teach them
            self.bot_test["facts"] = random.Random(TEST_SEED).sample(about_facts, BOT_TEST)

    def _try(self, rng: random.Random, skill: str) -> Task | None:
        return self._written(*chat_task(rng, skill))

    def _written(self, prompt: str, answers: list[str]) -> Task | None:
        prompt, *answers = (clean_for_chat(x, self.clean) for x in (prompt, *answers))
        if any(drop_unknown(x, self.tok)[1] for x in (prompt, *answers)):
            return None
        return Task(prompt, lambda answer: is_right(answer, answers))

    def _task(self, rng: random.Random, skill: str) -> Task:
        while True:
            task = self._try(rng, skill)
            if task and task.prompt not in self._tested:
                return task

    def new(self, rng: random.Random) -> Task:
        return self._task(rng, rng.choice(self.skills + [s for s in self.skills if s == "memory"]))


def rows_that_fit(cfg: ModelConfig, hw: HardwareInfo, rows: int, memory_fraction: float = 1.0) -> tuple[int, Fit]:
    """How many of a step's `rows` (tries) to learn from at once. In parts it takes longer, but it needs less memory."""
    while (fit := assess(cfg, hw, rows, memory_fraction)).status != "fits" and rows > 1:
        rows //= 2
    return rows, fit


def written_at_once(rows_at_once: int | None) -> int | None:
    """How many answers to write at once: without learning a row takes less than a quarter of the memory."""
    return 4 * rows_at_once if rows_at_once else None


def advantages(rewards: torch.Tensor, tries: int) -> torch.Tensor:
    """How much better each try did than the average try at the same task."""
    r = rewards.view(-1, tries)
    return (r - r.mean(dim=1, keepdim=True)).flatten()


class Writer:
    """Writes answers, many at a time."""

    def __init__(
        self,
        model: torch.nn.Module,
        tok: Tokenizer,
        max_answer: int,
        device: str,
        *,
        at_once: int | None = None,  # None: all
        autocast: Callable[[], ContextManager] = contextlib.nullcontext,
        check_stop: Callable[[], None] = lambda: None,
    ):
        self.model, self.tok, self.max_answer, self.device = model, tok, max_answer, device
        self.at_once, self.autocast, self.check_stop = at_once, autocast, check_stop
        self.newline_ids = {i for i in range(tok.vocab_size) if "\n" in tok.decode([i])}

    def write(self, prompts: list[list[int]], greedy: bool) -> list[torch.Tensor]:
        """Each prompt's answer, up to its line end. Prompts of about the same length are done together."""
        groups: dict[int, list[int]] = {}
        for i, p in enumerate(prompts):
            groups.setdefault(len(p) // 32, []).append(i)
        out: list[torch.Tensor] = [torch.empty(0)] * len(prompts)
        for group in groups.values():
            n = self.at_once or len(group)
            for idxs in (group[k : k + n] for k in range(0, len(group), n)):
                for i, answer in zip(idxs, self._together([prompts[i] for i in idxs], greedy)):
                    out[i] = answer
        return out

    @torch.no_grad()
    def _together(self, prompts: list[list[int]], greedy: bool) -> list[torch.Tensor]:
        """Side by side, token by token: a row with a longer prompt still reads while others already write."""
        ends = torch.tensor([len(p) for p in prompts], device=self.device)
        longest = int(ends.max())
        given = torch.tensor([p + [0] * (longest - len(p)) for p in prompts], dtype=torch.long, device=self.device)
        nl = torch.tensor(sorted(self.newline_ids), dtype=torch.long, device=self.device)
        stops = ends + self.max_answer
        x = given[:, : int(ends.min())]
        done = torch.zeros(len(prompts), dtype=torch.bool, device=self.device)
        reader = Reader(self.model)
        while not bool(done.all()):
            self.check_stop()
            with self.autocast():
                last = reader(x).float()
            nxt = last.argmax(-1) if greedy else torch.multinomial(F.softmax(last, -1), 1)[:, 0]
            at = x.shape[1]
            if at < longest:
                nxt = torch.where(at < ends, given[:, at], nxt)
            x = torch.cat((x, nxt[:, None]), dim=1)
            done |= (at >= ends) & (torch.isin(nxt, nl) | (at + 1 >= stops))
        out = []
        for row, p in zip(x, prompts):
            answer = row[len(p) : len(p) + self.max_answer]
            line_end = torch.isin(answer, nl).nonzero()
            out.append(answer[: int(line_end[0]) + 1] if len(line_end) else answer)
        return out

    def text(self, answer: torch.Tensor) -> str:
        return self.tok.decode(answer.tolist()).split("\n", 1)[0]

    def right(self, answer: torch.Tensor, task: Task) -> bool:
        return task.right(self.text(answer))

    def test(self, tasks: list[Task]) -> list[torch.Tensor]:
        """The model's most likely answers."""
        return self.write([self.tok.encode(t.prompt) for t in tasks], greedy=True)


class PracticeTrainer(Trainer):
    """A Trainer whose steps reward correct answers instead of predicting text."""

    def __init__(
        self,
        run: Run,
        train_cfg: TrainConfig,
        tok: Tokenizer,
        model: torch.nn.Module,
        device: str,
        *,
        tasks: Tasks,
        tries: int = TRIES,
        rows_at_once: int | None = None,  # None: all
        ckpt_meta: dict,
    ):
        super().__init__(run, train_cfg, tok, model, None, device, ckpt_meta=ckpt_meta)  # type: ignore[arg-type]
        self.tasks = tasks
        self.tries = tries
        self.rows_at_once = rows_at_once
        self.writer = Writer(
            self.model, tok, tasks.max_answer, self.device, at_once=written_at_once(rows_at_once),
            autocast=self._autocast, check_stop=self._check_stop,
        )

    @contextlib.contextmanager
    def _writing(self) -> Iterator[Writer]:
        self.model.eval()
        try:
            yield self.writer
        finally:
            self.model.train()

    # --- one step -----------------------------------------------------------
    def _train_step(self) -> tuple[dict, int]:
        rng = random.Random(self.cfg.seed * 1_000_003 + self.step)
        tasks = [self.tasks.new(rng) for _ in range(self.cfg.batch_size)]
        prompts = [ids for t in tasks for ids in [self.tok.encode(t.prompt)] * self.tries]
        with self._writing() as writer:
            answers = writer.write(prompts, greedy=False)
        rewards = torch.tensor([float(self.writer.right(a, tasks[i // self.tries])) for i, a in enumerate(answers)])
        fields = {"reward": float(rewards.mean())}
        adv = advantages(rewards, self.tries)
        n_tokens = sum(len(a) for a in answers)
        useful = adv.nonzero()[:, 0].tolist()  # where every try at a task scored the same, there is nothing to learn
        if not useful:
            return fields, 0

        n = self.rows_at_once or len(useful)

        def losses() -> Iterator[torch.Tensor]:
            for k in range(0, len(useful), n):
                part = useful[k : k + n]
                yield self._loss([prompts[i] for i in part], [answers[i] for i in part], adv[part]) / n_tokens

        self._learn(losses())
        return fields, n_tokens

    def _loss(self, prompts: list[list[int]], answers: list[torch.Tensor], adv: torch.Tensor) -> torch.Tensor:
        """Smaller when the answers with a good advantage are likelier, and the others less likely."""
        # One row for each answer: its prompt and itself, then padding, which counts for nothing.
        most = self.model.block_size + 1
        rows = [torch.cat((torch.tensor(p, dtype=torch.long, device=self.device), a))[-most:] for p, a in zip(prompts, answers)]
        width = max(len(row) for row in rows)
        seq = torch.stack([F.pad(row, (0, width - len(row))) for row in rows])
        at = torch.arange(1, width, device=self.device)
        ends = torch.tensor([len(row) for row in rows], device=self.device)[:, None]
        starts = ends - torch.tensor([len(a) for a in answers], device=self.device)[:, None]
        written = ((at >= starts) & (at < ends)).float()
        with self._autocast():
            logits, _ = self.model(seq[:, :-1])
        logp = F.log_softmax(logits.float(), dim=-1).gather(-1, seq[:, 1:].unsqueeze(-1)).squeeze(-1)
        return -(adv.to(self.device)[:, None] * logp * written).sum()

    # --- measuring ----------------------------------------------------------
    def _test_answers(self, n: int) -> list[torch.Tensor]:
        with self._writing() as writer:
            return writer.test(self.tasks.test[:n])

    def _eval(self, emit) -> None:
        test = self.tasks.test
        accuracy = sum(self.writer.right(a, t) for a, t in zip(self._test_answers(len(test)), test)) / len(test)
        self.run.append_metric({"step": self.step, "accuracy": accuracy})
        emit({"type": "eval", "step": self.step, "accuracy": accuracy})

    def _sample(self) -> str:
        lines = []
        for a, t in zip(self._test_answers(SAMPLES), self.tasks.test):
            mark = "✓" if self.writer.right(a, t) else "✗"
            lines.append(f"{t.prompt.strip()}{' ' if t.prompt.endswith(' ') else ''}{self.writer.text(a)}  {mark}")
        return "\n".join(lines)
