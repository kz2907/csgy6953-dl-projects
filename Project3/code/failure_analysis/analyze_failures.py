"""Classify every final answer, and find the training iterations where formatting collapsed.

Reads results/*/*/samples_{paper_test,test}.json and log.jsonl. Needs the same setup as train.py
(egspo-dllm-rl and the dataset, for the problems), but no GPU:

    python code/failure_analysis/analyze_failures.py            # prints markdown tables
"""
import json
import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "common"), str(CODE / "warmup")]  # shared code, and the warm-up's puzzle solver
from sft import attempts  # noqa: E402
from tasks import evaluate_equation, extract_solution, load_countdown, score_countdown, validate_equation  # noqa: E402

RUNS = CODE.parent / "results"
ORDER = [("Warm-up", "baseline_79748/warmup"),
         ("High-entropy, seed 0", "lr_79958/lr1e-4"), ("High-entropy, seed 1", "lr_81067/lr1e-4"),
         ("Random no-blank, seed 0", "random_skip_81291/rand_skip_lr1e-4"),
         ("Random no-blank, seed 1", "random_skip_81292/rand_skip_lr1e-4"),
         ("Uniform no-blank, seed 0", "uniform_84391/uniform_lr1e-4"),
         ("Uniform no-blank, seed 1", "uniform_84392/uniform_lr1e-4"),
         ("Random, seed 0", "random_lr_80198/rand_lr1e-4"), ("Random, seed 1", "random_lr_81068/rand_lr1e-4"),
         ("Low-entropy no-blank, seed 0", "low_skip_81645/low_skip_lr1e-4"),
         ("Low-entropy no-blank, seed 1", "low_skip_81646/low_skip_lr1e-4")]
MINUS = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]  # which numbers are subtracted


def sums(nums):
    """Every total reachable with + and -, keyed by which numbers are subtracted."""
    return {m: sum(-x if i in m else x for i, x in enumerate(nums)) for m in MINUS}


def value(eq):
    """Value of an equation, or None if it cannot be evaluated."""
    return None if "**" in eq else evaluate_equation(eq)


def category(text, ex):
    """Sort an answer: solved, value (wrong result), numbers (misused the given numbers), broken (invalid
    equation) or none (no answer found)."""
    eq = extract_solution(text)
    if eq is None:
        return "none"
    if score_countdown(text, ex)["solved"]:
        return "solved"
    if not validate_equation(eq, ex["numbers"]):
        return "numbers"
    return "broken" if value(eq) is None else "value"


def final_claim(text):
    """(expression, claimed value) on the last reasoning line, or None."""
    m = re.search(r"<reasoning>(.*?)</reasoning>", text, re.S)
    lines = [ln for ln in (m.group(1).split("\n") if m else []) if re.search(r"=\s*-?\d+\s*$", ln)]
    if not lines:
        return None
    left, right = lines[-1].rsplit("=", 1)
    return left.strip(), int(right)


def analyze(rows, problems):
    """Count answer types and patterns for one run.

    rows: saved answers. problems: the matching problems, in the same order.

      solved, value, numbers, broken, none   answers in each category
      false_claim / checked                  wrong answers whose reasoning says they hit the target
      easy / n_easy, hard / n_hard           solved, out of problems where + and - are enough, or are not
      one_minus                              answers that add two numbers and subtract the third
      pick / n_pick                          of those, how often the right number was subtracted"""
    out = dict(solved=0, value=0, numbers=0, broken=0, none=0, false_claim=0, checked=0,
               easy=0, n_easy=0, hard=0, n_hard=0, one_minus=0, pick=0, n_pick=0)
    for row, ex in zip(rows, problems, strict=True):
        cat = category(row["text"], ex)
        assert (cat == "solved") == bool(row["solved"]), "samples do not match the problems"
        out[cat] += 1
        s = sums(ex["numbers"])
        kind = "easy" if ex["target"] in s.values() else "hard"
        out["n_" + kind] += 1
        out[kind] += cat == "solved"
        eq, claim = extract_solution(row["text"]), final_claim(row["text"])
        if cat == "value" and claim and claim[0] == eq:  # the reasoning's last line is the answer
            out["checked"] += 1
            out["false_claim"] += claim[1] == ex["target"]
        if cat in ("solved", "value") and not re.search(r"[*/]", eq):
            v = value(eq)
            if any(v == s[m] for m in MINUS if len(m) == 1):
                out["one_minus"] += 1
                if any(ex["target"] == s[m] for m in MINUS if len(m) == 1):
                    out["n_pick"] += 1
                    out["pick"] += cat == "solved"
    return out


def main():
    """Print the tables used in results/FAILURES.md."""
    data = load_countdown(256)
    print("## Problems\n\n| Split | Solvable with + and - only | Solvable by subtracting exactly one number "
          "| Score from doing that at random |\n|---|---|---|---|")
    for sp in ("paper_test", "test"):
        P = data[sp]
        assert all(ex["target"] in attempts(ex["numbers"]).values() for ex in P)
        ways = [sum(sums(ex["numbers"])[m] == ex["target"] for m in MINUS if len(m) == 1) for ex in P]
        easy = sum(ex["target"] in sums(ex["numbers"]).values() for ex in P)
        print(f"| {sp} | {easy / len(P):.1%} | {sum(w > 0 for w in ways) / len(P):.1%} | {sum(ways) / 3 / len(P):.1%} |")

    for sp in ("paper_test", "test"):
        print(f"\n## Final answers: {sp}\n\n| Run | Solved | Wrong value | Wrong numbers | Broken equation | No answer "
              "| False claim* | Solved, +/- enough | Solved, needs x or / | Subtracts one number | Right one** |\n" + "|---" * 11 + "|")
        for name, run in ORDER:
            rows, P = json.loads((RUNS / run / f"samples_{sp}.json").read_text()), data[sp]
            if len(rows) != len(P):  # the warm-up was scored on larger splits: its val set contains our test set
                rows = json.loads((RUNS / run / "samples_val.json").read_text())[256:512]
            r = analyze(rows, P)
            print(f"| {name} | {r['solved']} | {r['value']} | {r['numbers']} | {r['broken']} | {r['none']} "
                  f"| {r['false_claim']}/{r['checked']} | {r['easy']}/{r['n_easy']} | {r['hard']}/{r['n_hard']} "
                  f"| {r['one_minus']} | {r['pick']}/{r['n_pick']} ({r['pick'] / r['n_pick']:.0%}) |")

    print("\n\\* Wrong-value answers whose reasoning ends with that same equation and says it equals the target."
          "\n\\** Of one-minus answers to problems solvable that way, how many subtract the right number. Chance is about a third.")

    print("\n## Training iterations where under 70% of samples had an answer\n\n| Run | Count | of those, run-on "
          "(blank steps under 40%) | Iterations |\n|---|---|---|---|")
    for name, run in ORDER[1:]:
        T = [json.loads(ln) for ln in (RUNS / run / "log.jsonl").open()]
        bad = [t for t in T if t["kind"] == "train" and t["formatted"] < 0.7]
        print(f"| {name} | {len(bad)} | {sum(t['pad_frac_all'] < 0.4 for t in bad)} | {', '.join(str(t['iter']) for t in bad)} |")


if __name__ == "__main__":
    main()
