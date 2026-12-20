"""Supervised warm-up on Countdown, giving all RL runs one shared starting checkpoint.

The untrained 0.6B model solves ~0-2% of problems, which leaves RL no signal. This teaches the
output format with short worked attempts, and stops as soon as validation accuracy reaches
`--target`, so that plenty of room is left for RL.
"""
import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))  # shared code
from modeling_a2d_qwen3 import A2DQwen3LMHeadModel  # noqa: E402
from tasks import TASKS  # noqa: E402
from train import encode, evaluate  # noqa: E402

FORMS = ("{}{}{}{}{}", "({}{}{}){}{}", "{}{}({}{}{})")


def attempts(nums):
    """All integer-valued expressions using each number once, as {expression: value}."""
    found = {}
    for a, b, c in itertools.permutations(nums):
        for p, q in itertools.product("+-*/", repeat=2):
            for form in FORMS:
                e = form.format(a, p, b, q, c)
                try:
                    v = eval(e)
                except ZeroDivisionError:
                    continue
                if abs(v - round(v)) < 1e-9:
                    found[e] = round(v)
    return found


def worked_answer(ex, rng):
    """A few wrong attempts, then a correct one, then the answer."""
    found = attempts(ex["numbers"])
    right = [e for e, v in found.items() if v == ex["target"]]
    wrong = [e for e, v in found.items() if v != ex["target"]]
    if not right:
        return None
    sol = rng.choice(right)
    lines = [f"{e}={found[e]}" for e in rng.sample(wrong, min(len(wrong), rng.randint(1, 4))) + [sol]]
    return "<reasoning>\n" + "\n".join(lines) + f"\n</reasoning>\n<answer>\n{sol}\n</answer>"


def main():
    """Train on worked answers until validation accuracy reaches `--target` or we hit `--max_steps`.

    Our run (job 79695) stopped at 1,500 steps with 14.8% validation accuracy, below the 20% target."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, help="folder for the checkpoint and sft_log.json")
    p.add_argument("--model", default="dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1", help="model to start from")
    p.add_argument("--target", type=float, default=0.2, help="stop at this validation accuracy")
    p.add_argument("--max_steps", type=int, default=1500, help="most training steps to run")
    p.add_argument("--eval_every", type=int, default=100, help="steps between validation scores")
    p.add_argument("--batch", type=int, default=32, help="examples per step")
    p.add_argument("--lr", type=float, default=2e-5, help="learning rate")
    args = p.parse_args()
    args.gen_length, args.diffusion_steps, args.block_length, args.prefill, args.eval_batch = 128, 64, 32, "", 128
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(0)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = A2DQwen3LMHeadModel.from_pretrained(args.model, dtype=torch.float32).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    load, score = TASKS["countdown"]
    data = load(256)
    L, B = args.gen_length, args.block_length
    log = []

    for step in range(1, args.max_steps + 1):
        examples, targets = [], []
        while len(examples) < args.batch:
            ex = rng.choice(data["sft"])
            text = worked_answer(ex, rng)
            ids = tok(text, add_special_tokens=False).input_ids + [tok.eos_token_id] if text else None
            if ids and len(ids) <= L:
                examples.append(ex)
                targets.append(ids + [tok.pad_token_id] * (L - len(ids)))
        y = torch.tensor(targets).cuda()
        pid, pmask = encode(tok, examples, "cuda")
        # Mask as the block-wise sampler does: earlier blocks known, later blocks hidden, this one partly hidden.
        block = torch.randint(0, L // B, (len(y), 1), device="cuda")
        here = torch.arange(L, device="cuda")[None] // B
        ratio = torch.rand(len(y), 1, device="cuda").clamp_min(0.03)
        target_mask = (here == block) & (torch.rand(y.shape, device="cuda") < ratio)
        x = torch.where(target_mask | (here > block), tok.mask_token_id, y)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(input_ids=torch.cat([pid, x], 1), attention_mask=torch.cat([pmask, torch.ones_like(x)], 1),
                            use_cache=False).last_hidden_state[:, pid.shape[1]:]
            logits = model.lm_head(h[target_mask]).float()
        # Weight each token by 1 / mask ratio, so lightly and heavily masked examples count equally on average.
        w = (1 / ratio).expand_as(y)[target_mask]
        loss = (F.cross_entropy(logits, y[target_mask], reduction="none") * w).sum() / (len(y) * B)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % args.eval_every == 0:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                m, rows = evaluate(args, model, tok, data["val"], score)
            log.append({"step": step, "loss": loss.item(), **m})
            print(json.dumps(log[-1]), flush=True)
            if m["solved"] >= args.target:
                break

    print("\n----\n".join(r["text"] for r in rows[:4]))
    model.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    (out / "sft_log.json").write_text(json.dumps({"args": vars(args), "log": log}, indent=2))


if __name__ == "__main__":
    main()
