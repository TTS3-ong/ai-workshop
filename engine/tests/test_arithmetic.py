import random

from aiw_engine.arithmetic import dataset_text, problem, read_answer, steps_line


def test_steps_line_writes_each_column_with_its_carry():
    assert steps_line(482, 39) == "482+039: 2+9=11, 8+3+1=12, 4+0+1=5. Answer 521"
    assert steps_line(999, 999) == "999+999: 9+9=18, 9+9+1=19, 9+9+1=19. Answer 1998"
    assert steps_line(0, 0) == "000+000: 0+0=0, 0+0=0, 0+0=0. Answer 0"


def test_dataset_text_is_fixed_and_correct():
    plain = dataset_text(steps=False)
    assert plain == dataset_text(steps=False)
    lines = plain.splitlines()
    assert len(lines) == 100_000
    for line in lines:
        a, rest = line.split("+")
        b, c = rest.split("=")
        assert int(a) + int(b) == int(c)
    worked = dataset_text(steps=True).splitlines()
    assert len(worked) == 100_000
    assert all(read_answer(l.split(":", 1)[1], steps=True) == sum(map(int, l.split(":")[0].split("+"))) for l in worked)


def test_problem_prompts_match_the_dataset_lines():
    rng = random.Random(1)
    prompt, answer = problem(rng, steps=False)
    a, b = map(int, prompt.strip().rstrip("=").split("+"))
    assert prompt.startswith("\n") and prompt.endswith("=") and answer == a + b
    prompt, answer = problem(rng, steps=True)
    assert prompt.startswith("\n") and prompt.endswith(":") and len(prompt) == len("\n123+456:")
    assert steps_line(*map(int, prompt.strip().rstrip(":").split("+"))).endswith(f"Answer {answer}")


def test_read_answer():
    assert read_answer("621\n482+1=483", steps=False) == 621
    assert read_answer("abc", steps=False) is None
    assert read_answer(" 2+9=11, 8+3+1=12, 4+0+1=5. Answer 521\n", steps=True) == 521
    assert read_answer(" 2+9=11, 8+3+1=12. answer 99", steps=True) == 99  # lowercased data
    assert read_answer(" 2+9=11, 8+3+1=12, 4+0+", steps=True) is None
