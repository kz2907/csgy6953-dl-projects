"""Figures and a results table for the report, built from results/*/*/.

Reads only what is committed (config.json, log.jsonl, samples_*.json), so it runs on a
laptop with no cluster, no GPU and no egspo-dllm-rl checkout. Runs are discovered rather
than listed, so a job that lands later shows up without editing this file.

    python figures/plots.py             # -> figures/
    python figures/plots.py --dark      # same figures stepped for a dark slide deck

Colour follows the method, not the run order: a method keeps its hue whether or not the
other arms have finished. Three of the light hues sit below 3:1 against white, so every
figure carries direct labels and `figures/summary.md` repeats the numbers as a table.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "results"

# Categorical slots 1-6 (blue, orange, aqua, yellow, magenta, green), light and dark steps.
# Six categorical slots, enough for one per method below. Validated with the data-viz
# validator in this order: adjacent CVD dE 9.1 light / 8.4 dark, normal-vision 19.6 / 19.3.
LIGHT = dict(series=("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"),
             surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e7e6e2")
DARK = dict(series=("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300"),
            surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", grid="#383835")

# Fixed hue order per method. A method absent from results/ simply does not appear.
# `+nopad` means --exclude_padding: blank (padding-only) steps are never picked.
METHODS = ("high_entropy", "random", "random+nopad", "uniform+nopad", "low_entropy+nopad",
           "high_entropy+nopad")
LABELS = {"high_entropy": "High-entropy", "random": "Random",
          "random+nopad": "Random, no blank steps",
          "uniform+nopad": "Uniform (evenly spaced), no blank steps",
          "low_entropy+nopad": "Low-entropy, no blank steps",
          "high_entropy+nopad": "High-entropy, no blank steps"}


def method_of(cfg):
    """Method name for a run: its rule, plus "+nopad" if blank steps were skipped."""
    return cfg["rule"] + ("+nopad" if cfg.get("exclude_padding") else "")


def rank(method):
    """Hue/sort slot. An unlisted method sorts last rather than crashing the script,
    so an exploratory run still plots (in a reused hue) without editing this file."""
    return METHODS.index(method) if method in METHODS else len(METHODS)


def label_of(method):
    """Name of a method as shown in the figures."""
    return LABELS.get(method, method.replace("_", "-").replace("+nopad", ", no blank steps"))


def short_of(method):
    """Two-line form for bar tick labels, where one bar group is far too narrow for the
    full name: "Low-entropy, no blank steps" alone overruns its neighbours."""
    return label_of(method).replace(", no blank steps", "\nno blanks").replace(" (evenly spaced)", "")


def run_order(run):
    """Sort key: learning rate, then method, then seed."""
    return run["lr"], rank(run["method"]), run["seed"]


def seed_alpha(run):
    """Seed 0 is drawn solid, repeat seeds lighter, so hue stays with the method."""
    return 1.0 if run["seed"] == 0 else 0.5


def load_runs():
    """All runs under results/, split into trained arms and eval-only reference points."""
    trained, refs = [], []
    for log in sorted(RUNS.glob("*/*/log.jsonl")):
        cfg_file = log.parent / "config.json"
        if not cfg_file.exists():
            continue
        cfg = json.loads(cfg_file.read_text())
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        run = {"dir": log.parent, "name": f"{log.parent.parent.name}/{log.parent.name}", "cfg": cfg,
               "train": [r for r in rows if r.get("kind") == "train"],
               "eval": [r for r in rows if r.get("kind") == "eval"],
               "method": method_of(cfg), "lr": cfg["lr"], "seed": cfg.get("seed", 0)}
        (refs if cfg.get("eval_only") else trained).append(run)
    return trained, refs


def final(run, split):
    """Last recorded eval on `split`, or None if the run never reached it."""
    rows = [r for r in run["eval"] if r["split"] == split]
    return rows[-1] if rows else None


def warmup_level(refs, split):
    """paper/test/val accuracy of the SFT checkpoint every RL run starts from."""
    for r in refs:
        if "sft" in str(r["cfg"]["model"]) and (row := final(r, split)):
            return row["solved"] * 100
    return None


def roll(xs, w=7):
    """Rolling mean over the last w values."""
    return [sum(xs[max(0, i - w + 1):i + 1]) / len(xs[max(0, i - w + 1):i + 1]) for i in range(len(xs))]


def style(ax, C, *, xlabel=None, ylabel=None, title=None, pct=False):
    """Apply the shared look (colours, grid, labels) to one panel."""
    ax.set_facecolor(C["surface"])
    ax.grid(True, color=C["grid"], linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(C["grid"])
        spine.set_linewidth(0.6)
    ax.tick_params(colors=C["ink2"], labelsize=8, length=0)
    if xlabel:
        ax.set_xlabel(xlabel, color=C["ink2"], fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=C["ink2"], fontsize=8)
    if title:
        ax.set_title(title, color=C["ink"], fontsize=9, loc="left", pad=6)
    if pct:
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")


def legend(fig, C, handles, labels):
    """Legend below the figure. Anchoring its *top* at y=0 keeps it clear of the x labels."""
    leg = fig.legend(handles, labels, loc="upper center", ncols=min(3, len(labels)), frameon=False,
                     fontsize=8, bbox_to_anchor=(0.5, -0.02))
    for text in leg.get_texts():
        text.set_color(C["ink2"])


def save(fig, C, path):
    """Write a figure to disk and close it."""
    fig.patch.set_facecolor(C["surface"])
    fig.savefig(path, bbox_inches="tight", facecolor=C["surface"], dpi=200)
    plt.close(fig)
    print("wrote", path)


# ----------------------------------------------------------------- figure 1
def fig_curves(trained, refs, C, out, split="val"):
    """Validation accuracy over RL iterations, one panel per learning rate.

    The paper's Figure 4a plots reward against step for one learning rate; faceting keeps
    each panel to at most three series and stops a learning-rate effect from being read
    as a step-selection effect.
    """
    lrs = sorted({r["lr"] for r in trained})
    fig, axes = plt.subplots(1, len(lrs), figsize=(2.5 * len(lrs) + 0.8, 2.7), sharey=True, squeeze=False)
    fig.subplots_adjust(wspace=0.42)  # room for the end-of-line labels
    base = warmup_level(refs, split)
    seen = {}
    for ax, lr in zip(axes[0], lrs):
        style(ax, C, xlabel="RL iteration", title=f"lr = {lr:g}", pct=True)
        if base is not None:
            ax.axhline(base, color=C["ink2"], linewidth=0.8, zorder=1)
            if ax is axes[0][0]:  # below the rule: every curve starts above the warm-up level
                ax.annotate("warm-up", (0.02, base), xycoords=("axes fraction", "data"),
                            xytext=(0, -10), textcoords="offset points", fontsize=7, color=C["ink2"])
        for run in [r for r in trained if r["lr"] == lr]:
            rows = [r for r in run["eval"] if r["split"] == split]
            if not rows:
                continue
            color = C["series"][rank(run["method"]) % len(C["series"])]
            x = [r["iter"] for r in rows]
            y = [r["solved"] * 100 for r in rows]
            line, = ax.plot(x, y, color=color, alpha=seed_alpha(run), linewidth=2, marker="o", markersize=4,
                            markeredgecolor=C["surface"], markeredgewidth=2, zorder=3)
            if run["seed"] == 0 or run["method"] not in seen:
                seen[run["method"]] = line
            repeated = len({r["seed"] for r in trained if r["lr"] == lr}) > 1
            ax.annotate(f"{y[-1]:.1f}%" + (f" (seed {run['seed']})" if repeated else ""), (x[-1], y[-1]), xytext=(4, 2), textcoords="offset points",
                        fontsize=7, color=C["ink2"])
        ax.set_xlim(left=0)
    axes[0][0].set_ylabel(f"{split} solved", color=C["ink2"], fontsize=8)
    axes[0][0].set_ylim(0, None)
    order = sorted(seen, key=rank)
    legend(fig, C, [seen[m] for m in order], [label_of(m) for m in order])
    save(fig, C, out / "curves.png")


# ----------------------------------------------------------------- figure 2
def fig_final(trained, refs, C, out):
    """Final accuracy on both test splits.

    Two splits side by side because the ordering between methods is not the same on
    both: `test` is held out from the same distribution as training, `paper_test` is
    the 256 problems the paper reports.
    """
    splits = [("test", "Held-out test"), ("paper_test", "Paper test (256)")]
    runs = [r for r in sorted(trained, key=run_order)
            if any(final(r, s) for s, _ in splits)]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(1.3 * len(runs) + 2.2, 2.9))
    style(ax, C, ylabel="solved", pct=True)
    w = 0.36
    bars = []
    for j, (split, label) in enumerate(splits):
        xs = [i + (j - 0.5) * (w + 0.05) for i in range(len(runs))]  # surface gap between the pair
        ys = [(final(r, split) or {"solved": 0})["solved"] * 100 for r in runs]
        bars.append(ax.bar(xs, ys, width=w, color=C["series"][j], linewidth=0, zorder=3, label=label))
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=7, color=C["ink2"])
    if (base := warmup_level(refs, "paper_test")) is not None:
        ax.axhline(base, color=C["ink2"], linewidth=0.8, zorder=1)
        # Outside the axes: every group has a bar standing where an inline label would go.
        ax.annotate("warm-up\n(paper test)", (1.01, base), xycoords=("axes fraction", "data"),
                    va="center", ha="left", fontsize=7, color=C["ink2"])
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([f"{short_of(r['method'])}\nlr {r['lr']:g}, seed {r['seed']}" for r in runs],
                       fontsize=7.5, color=C["ink2"])
    legend(fig, C, [b for b in bars], [label for _, label in splits])
    save(fig, C, out / "final.png")


# ----------------------------------------------------------------- figure 3
def fig_diagnostics(trained, C, out):
    """What the step-selection rule actually did during training.

    pad_frac_selected is the share of selected steps that only wrote padding; the KL
    panel says how far the policy drifted from the reference it is anchored to.
    """
    panels = [("pad_frac_selected", "Selected steps that only write blanks", 100),
              ("entropy_selected", "Mean entropy of selected steps", 1),
              ("kl", "KL to reference model", 1),
              ("solved", "Train-batch solved (rolling mean of 7)", 100)]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.4))
    seen = {}
    for ax, (key, title, scale) in zip(axes.flat, panels):
        style(ax, C, xlabel="RL iteration", title=title, pct=scale == 100)
        for run in trained:
            rows = run["train"]
            if not rows or key not in rows[0]:
                continue
            color = C["series"][rank(run["method"]) % len(C["series"])]
            # Learning rate rides on line style, so hue stays free for the method.
            ls = {0: "-", 1: (0, (5, 2)), 2: (0, (1.5, 1.8))}[sorted({r["lr"] for r in trained}).index(run["lr"]) % 3]
            line, = ax.plot([r["iter"] for r in rows], roll([r[key] * scale for r in rows]),
                            color=color, alpha=seed_alpha(run), linewidth=1.6, linestyle=ls, zorder=3)
            seen[(run["method"], run["lr"], run["seed"])] = line
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    order = sorted(seen, key=lambda t: (rank(t[0]), *t[1:]))
    legend(fig, C, [seen[t] for t in order], [f"{label_of(m)}, lr {lr:g}, seed {seed}" for m, lr, seed in order])
    fig.tight_layout(h_pad=2.0, w_pad=2.0)
    save(fig, C, out / "diagnostics.png")


# ----------------------------------------------------------------- figure 4
ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S)


def answer_stats(run, split="paper_test"):
    """Template concentration and operator mix of a run's final answers."""
    f = run["dir"] / f"samples_{split}.json"
    if not f.exists():
        return None
    rows = json.loads(f.read_text())
    exprs = [m.group(1) if (m := ANSWER.search(r["text"])) else "" for r in rows]
    shapes = Counter(re.sub(r"\d+", "a", e) for e in exprs if e)
    top_shape, top_n = shapes.most_common(1)[0] if shapes else ("", 0)
    muldiv = sum(1 for e in exprs if "*" in e or "/" in e)
    return {"n": len(rows), "top_shape": top_shape, "top_share": 100 * top_n / len(rows),
            "muldiv_share": 100 * muldiv / len(rows),
            "solved": 100 * sum(r["solved"] for r in rows) / len(rows)}


def fig_collapse(trained, refs, C, out):
    """How narrow the final answers are: one template, and almost no * or /.

    Single series per panel, so every bar takes slot 1 -- bar length already carries
    the magnitude and a hue ramp would only repeat it.
    """
    runs = [r for r in refs + sorted(trained, key=run_order)
            if answer_stats(r)]
    runs = [r for r in runs if not (r["cfg"].get("eval_only") and "sft" not in str(r["cfg"]["model"]))]
    if not runs:
        return
    stats = [answer_stats(r) for r in runs]
    names = [("Warm-up (no RL)" if r["cfg"].get("eval_only") else f"{label_of(r['method'])}, lr {r['lr']:g}, seed {r['seed']}")
             for r in runs]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 0.42 * len(runs) + 1.9), sharey=True)
    for ax, (key, title) in zip(axes, [("top_share", "Share using the most common template"),
                                       ("muldiv_share", "Share using × or ÷")]):
        style(ax, C, title=title)
        ax.barh(range(len(runs)), [s[key] for s in stats], height=0.62,
                color=C["series"][0], linewidth=0, zorder=3)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.set_xlim(0, 100)
        for i, s in enumerate(stats):
            note = f"{s[key]:.0f}%" + (f"  {s['top_shape']}" if key == "top_share" else "")
            ax.annotate(note, (s[key], i), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7, color=C["ink2"])
    axes[0].set_yticks(range(len(runs)))
    axes[0].set_yticklabels(names, fontsize=8, color=C["ink2"])
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=3.0)
    save(fig, C, out / "collapse.png")


# ----------------------------------------------------------------- table
def write_summary(trained, refs, out):
    """The same numbers as a table: three light hues sit under 3:1, so the figures owe a text view."""
    lines = ["# Results", "",
             "Generated by `plots.py`. `solved` is the percent of problems solved under greedy decoding.", "",
             "| Run | Method | lr | Seed | Iters | val | test | paper_test |",
             "|---|---|---|---|---|---|---|---|"]
    for r in refs + sorted(trained, key=run_order):
        cells = []
        for split in ("val", "test", "paper_test"):
            row = final(r, split)
            cells.append(f"{row['solved'] * 100:.1f}" if row else "-")
        method = "untrained" if "sft" not in str(r["cfg"]["model"]) else (
            "warm-up only" if r["cfg"].get("eval_only") else label_of(r["method"]))
        lr = "-" if r["cfg"].get("eval_only") else f"{r['lr']:g}"
        seed = "-" if r["cfg"].get("eval_only") else str(r["seed"])
        iters = "-" if r["cfg"].get("eval_only") else str(r["cfg"]["iters"])
        lines.append(f"| `{r['name']}` | {method} | {lr} | {seed} | {iters} | " + " | ".join(cells) + " |")

    lines += ["", "## Answer concentration (paper_test)", "",
              "| Run | Most common template | Its share | Uses × or ÷ |", "|---|---|---|---|"]
    for r in refs + sorted(trained, key=run_order):
        if (s := answer_stats(r)) and (not r["cfg"].get("eval_only") or "sft" in str(r["cfg"]["model"])):
            lines.append(f"| `{r['name']}` | `{s['top_shape']}` | {s['top_share']:.0f}% | {s['muldiv_share']:.0f}% |")

    lines += ["", "## Training diagnostics (mean over iterations)", "",
              "| Run | blanks among selected steps | entropy selected | entropy all | KL (last 10) |",
              "|---|---|---|---|---|"]
    for r in sorted(trained, key=run_order):
        t = r["train"]
        if not t:
            continue
        mean = lambda k, rows=t: sum(x[k] for x in rows) / len(rows)  # noqa: E731
        lines.append(f"| `{r['name']}` | {mean('pad_frac_selected') * 100:.1f}% | {mean('entropy_selected'):.2f} "
                     f"| {mean('entropy_all'):.2f} | {mean('kl', t[-10:]):.3f} |")

    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("wrote", out / "summary.md")


def main():
    """Draw every figure and write summary.md."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=HERE, help="folder to write to (default: figures/)")
    p.add_argument("--dark", action="store_true", help="step the palette for a dark background")
    args = p.parse_args()
    C = DARK if args.dark else LIGHT
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    trained, refs = load_runs()
    if not trained:
        raise SystemExit(f"no runs with a log.jsonl under {RUNS}")
    print(f"{len(trained)} trained run(s), {len(refs)} reference run(s):")
    for r in trained + refs:
        print(f"  {r['name']:28s} {r['method']:14s} lr={r['lr']:<8g} {len(r['train'])} train iters")

    plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False})
    fig_curves(trained, refs, C, out)
    fig_final(trained, refs, C, out)
    fig_diagnostics(trained, C, out)
    fig_collapse(trained, refs, C, out)
    write_summary(trained, refs, out)


if __name__ == "__main__":
    main()
