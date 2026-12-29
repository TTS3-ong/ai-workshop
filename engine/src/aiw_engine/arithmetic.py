"""Generated arithmetic data: additions of numbers up to 999, plain or with worked steps.

Plain:        482+39=521
Worked steps: 482+039: 2+9=11, 8+3+1=12, 4+0+1=5. Answer 521

The worked steps add the columns from the right, carrying 1 into the next
column, the way it is done on paper. A model that writes these steps before
the answer is "thinking" in the same sense as large models do.
"""

from __future__ import annotations

import random
import re
from functools import lru_cache

LINES = 100_000

# Dataset key -> whether its lines have worked steps.
ARITHMETIC_DATASETS = {"arithmetic": False, "arithmetic-steps": True}
ARITHMETIC_NAMES = {"arithmetic": "Arithmetic (addition)", "arithmetic-steps": "Arithmetic with worked steps"}
# The size of each dataset's text, known up front so listing them doesn't have to write 200,000 lines (a test checks them).
ARITHMETIC_BYTES = {"arithmetic": 1_227_370, "arithmetic-steps": 4_483_679}


def steps_line(a: int, b: int) -> str:
    """'482+039: 2+9=11, 8+3+1=12, 4+0+1=5. Answer 521' (both numbers written with 3 digits)."""
    da, db = f"{a:03d}", f"{b:03d}"
    parts, carry = [], 0
    for x, y in zip(reversed(da), reversed(db)):
        s = int(x) + int(y) + carry
        parts.append(f"{x}+{y}+1={s}" if carry else f"{x}+{y}={s}")
        carry = s // 10
    return f"{da}+{db}: {', '.join(parts)}. Answer {a + b}"


def _line(a: int, b: int, steps: bool) -> str:
    return steps_line(a, b) if steps else f"{a}+{b}={a + b}"


def _pair(rng: random.Random) -> tuple[int, int]:
    return rng.randint(0, 999), rng.randint(0, 999)


@lru_cache(maxsize=2)
def dataset_text(steps: bool) -> str:
    """The dataset's text: the same LINES lines every time."""
    rng = random.Random(0)
    return "".join(_line(*_pair(rng), steps) + "\n" for _ in range(LINES))


def problem_lines(rng: random.Random, steps: bool, n: int) -> str:
    """n new lines like the dataset's."""
    return "".join(_line(*_pair(rng), steps) + "\n" for _ in range(n))


def problem(rng: random.Random, steps: bool) -> tuple[str, int]:
    """A prompt in the dataset's format (starting on a new line) and its correct answer."""
    a, b = _pair(rng)
    prompt = f"\n{a:03d}+{b:03d}:" if steps else f"\n{a}+{b}="
    return prompt, a + b


_PLAIN = re.compile(r"\s*(\d+)")
_STEPS = re.compile(r"answer (\d+)", re.IGNORECASE)


def read_answer(completion: str, steps: bool) -> int | None:
    """The number the model gave as its answer, or None if it gave none."""
    line = completion.split("\n", 1)[0]
    m = _STEPS.search(line) if steps else _PLAIN.match(line)
    return int(m.group(1)) if m else None
