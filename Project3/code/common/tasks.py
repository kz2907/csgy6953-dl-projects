"""Sudoku and Countdown: prompts, data splits, and rewards.

Prompts follow egspo-dllm-rl, and scoring uses its helper functions. Differences:
  * Sudoku validation and test puzzles are held out from the 1M training file, where
    puzzles have one solution. 124 of the 500 puzzles in the repo's test file have
    several, so that file is kept only for comparison with the paper.
  * Sudoku is also scored by "solved": does the grid satisfy the rules and the clues?
  * Prompts are not truncated (the released configs cut Sudoku prompts to 200 tokens).
"""
import ast
import csv
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2] / "egspo-dllm-rl"
sys.path.insert(0, str(REPO / "egspo"))
from reward_func import (  # noqa: E402
    evaluate_equation, extract_answer_sudoku, extract_solution, validate_equation, validate_sudoku_solution)


def _repo_prompt(name):
    """Read a prompt constant from the repo without importing its data module."""
    for node in ast.parse((REPO / "egspo" / "data_utils.py").read_text()).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


# ---------------------------------------------------------------- Sudoku
def sudoku_solved(answer, puzzle):
    """True if the 16-digit answer keeps the clues and every row, column and box has 1 to 4."""
    if answer is None or len(answer) != 16 or any(p != "0" and p != a for p, a in zip(puzzle, answer)):
        return False
    units = [[4 * r + c for c in range(4)] for r in range(4)]
    units += [[4 * r + c for r in range(4)] for c in range(4)]
    units += [[4 * (r + i) + c + j for i in range(2) for j in range(2)] for r in (0, 2) for c in (0, 2)]
    return all({answer[i] for i in u} == set("1234") for u in units)


def score_sudoku(text, ex):
    """Reward and metrics for one Sudoku answer."""
    ans = extract_answer_sudoku(text)
    return {"reward": validate_sudoku_solution(ans, ex["solution"], ex["puzzle"]),
            "solved": float(sudoku_solved(ans, ex["puzzle"])),
            "formatted": float(ans is not None and len(ans) == 16)}


def _sudoku_example(row, system):
    """Build one problem, with its prompt, from a row of the data file."""
    return {"puzzle": row["Puzzle"], "solution": row["Solution"],
            "prompt": f"{system}\n\nSolve the following Sudoku puzzle: {row['Puzzle']}\n"}


def load_sudoku(n_eval):
    """Sudoku splits. Only the early pilots used Sudoku; the report is about Countdown."""
    system = _repo_prompt("SUDOKU_SYSTEM_PROMPT")
    read = lambda f: list(csv.DictReader(open(REPO / "dataset" / f)))
    paper_test = read("4x4_test_sudoku.csv")
    banned = {r["Puzzle"] for r in paper_test}
    rows = [r for r in read("4x4_sudoku_unique_puzzles.csv") if r["Puzzle"] not in banned]
    random.Random(0).shuffle(rows)  # the split is fixed and does not depend on the training seed
    to = lambda rs: [_sudoku_example(r, system) for r in rs]
    return {"val": to(rows[:n_eval]), "test": to(rows[n_eval:2 * n_eval]), "paper_test": to(paper_test),
            "train": to(rows[2 * n_eval:2 * n_eval + 100_000])}


# ---------------------------------------------------------------- Countdown
def score_countdown(text, ex):
    """Reward and metrics for one Countdown answer.

    Reward: 1 if correct, 0.1 for a wrong answer, 0 if there is no answer. `solved` is the score we report, and `formatted`
    says whether an answer could be found in the text."""
    eq = extract_solution(text)
    if eq is None:
        return {"reward": 0.0, "solved": 0.0, "formatted": 0.0}
    # "**" passes the repo's character filter, and e.g. 99**99**99 would hang the job.
    value = evaluate_equation(eq) if "**" not in eq and validate_equation(eq, ex["numbers"]) else None
    ok = value is not None and abs(value - ex["target"]) < 1e-5
    return {"reward": 1.0 if ok else 0.1, "solved": float(ok), "formatted": 1.0}


def _countdown_example(numbers, target, system):
    """Build one problem, with its prompt, from three numbers and a target."""
    return {"numbers": numbers, "target": target, "prompt": (
        f"{system}\nUsing only the numbers {numbers}, create an arithmetic expression that evaluates to exactly "
        f"{target}. You must use all numbers from the list, and each number must be used exactly once. You may use "
        "the operations +, -, *, and / as needed. After reasoning, provide only your final expression inside "
        "<answer></answer> tags without including an equals sign or the target number. For example, if the numbers "
        "are [2, 3, 4] and the target is 5, a valid answer is: <answer>\n2*4-3\n</answer>")}


SFT_ROWS = 20_000  # reserved for the supervised warm-up, never used for RL or evaluation


def load_countdown(n_eval):
    """Countdown splits: train, val, test, paper_test and sft (warm-up). No problem is in two splits.

    The split is the same for every run. `n_eval` is the size of val and of test."""
    import pandas as pd
    from huggingface_hub import snapshot_download
    system = _repo_prompt("SYSTEM_PROMPT")
    raw = [json.loads(line) for line in open(REPO / "dataset" / "countdown_cd3_test.jsonl")]
    paper = [([int(v) for v in r["input"].split(",")], int(r["output"])) for r in raw]
    seen = {(tuple(sorted(n)), t) for n, t in paper}
    # Read the file directly: load_dataset cannot find a downloaded copy in offline mode.
    folder = snapshot_download("Jiayi-Pan/Countdown-Tasks-3to4", repo_type="dataset")
    data = pd.concat(pd.read_parquet(f) for f in sorted(Path(folder).rglob("*.parquet")))
    rows = []
    for nums, target in zip(data["nums"], data["target"]):
        nums, target = [int(n) for n in nums], int(target)
        key = (tuple(sorted(nums)), target)
        if len(nums) == 3 and key not in seen:  # also drops repeats, so splits cannot share a problem
            seen.add(key)
            rows.append((nums, target))
    random.Random(0).shuffle(rows)
    to = lambda rs: [_countdown_example(n, t, system) for n, t in rs]
    return {"val": to(rows[:n_eval]), "test": to(rows[n_eval:2 * n_eval]), "paper_test": to(paper),
            "train": to(rows[2 * n_eval:-SFT_ROWS]), "sft": to(rows[-SFT_ROWS:])}


TASKS = {"sudoku": (load_sudoku, score_sudoku), "countdown": (load_countdown, score_countdown)}


def clean(text):
    """Cut a decoded completion at its first end-of-text marker."""
    return re.split(r"<\|im_end\|>|<\|endoftext\|>", text)[0]
