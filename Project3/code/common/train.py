"""RL fine-tuning of a small diffusion LM, varying only which denoising steps are updated.

Objective (EGSPO with lambda=0): group-centred reward x clipped importance ratio of the tokens
unmasked at each selected step, plus a KL penalty to the base model.

Budget: every run uses the same rollouts and `--updates_per_rollout` optimizer updates per
iteration, whatever the rule or the number of steps k. A larger k costs more compute per update.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

from modeling_a2d_qwen3 import A2DQwen3LMHeadModel
from diffusion import RULES, padding_steps, rollout, select_steps, step_logps
from tasks import TASKS, clean


def get_args():
    """Command-line settings. Each run saves them to config.json."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out", required=True, help="folder for the config, log, samples and adapter")
    p.add_argument("--model", default="dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1", help="starting checkpoint: a Hugging Face name or a local folder")
    p.add_argument("--task", choices=TASKS, default="sudoku", help="puzzle to train on (the report uses countdown)")
    p.add_argument("--rule", choices=RULES, default="high_entropy", help="how to pick the steps to train on: the variable we study")
    p.add_argument("--frac", type=float, default=0.25, help="fraction of denoising steps updated")
    p.add_argument("--exclude_padding", action="store_true", help="never select steps that only fill padding")
    p.add_argument("--seed", type=int, default=0, help="sets the problems, the sampling and the random step picks")
    p.add_argument("--iters", type=int, default=300, help="rollout batches")
    p.add_argument("--prompts", type=int, default=6, help="problems per iteration")
    p.add_argument("--group", type=int, default=8, help="completions per prompt")
    p.add_argument("--updates_per_rollout", type=int, default=4, help="optimizer updates per iteration; the picked steps are split between them")
    p.add_argument("--gen_length", type=int, default=128, help="answer length in tokens")
    p.add_argument("--diffusion_steps", type=int, default=64, help="denoising steps per answer")
    p.add_argument("--block_length", type=int, default=32, help="tokens per block; blocks are written left to right")
    p.add_argument("--prefill", default="", help="text the reply is forced to start with")
    p.add_argument("--temperature", type=float, default=0.9, help="sampling temperature in training (evaluation is greedy)")
    p.add_argument("--lr", type=float, default=3e-5, help="learning rate")
    p.add_argument("--beta", type=float, default=0.04, help="weight of the KL penalty")
    p.add_argument("--eps", type=float, default=0.5, help="clip range for the importance ratio")
    p.add_argument("--max_grad_norm", type=float, default=0.2, help="gradient clipping")
    p.add_argument("--lora_r", type=int, default=128, help="LoRA rank")
    p.add_argument("--lora_alpha", type=int, default=64, help="LoRA scaling")
    p.add_argument("--micro_batch", type=int, default=48, help="(completion, step) pairs per backward pass")
    p.add_argument("--eval_every", type=int, default=25, help="iterations between validation scores")
    p.add_argument("--n_eval", type=int, default=256, help="problems in each of the validation and test splits")
    p.add_argument("--eval_batch", type=int, default=128, help="problems per batch in evaluation")
    p.add_argument("--eval_only", action="store_true", help="score the starting model without training it")
    return p.parse_args()


def encode(tok, examples, dev, prefill=""):
    """Turn problems into left-padded token ids and an attention mask, using the model's chat format."""
    texts = [tok.apply_chat_template([{"role": "user", "content": e["prompt"]}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) + prefill
             for e in examples]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    return enc.input_ids, enc.attention_mask


def generate(args, model, tok, examples, temperature):
    """Sample one answer per example. Returns the rollout (needed for training) and the decoded texts."""
    ids, mask = encode(tok, examples, next(model.parameters()).device, args.prefill)
    ro = rollout(model, ids, mask, mask_id=tok.mask_token_id, gen_length=args.gen_length,
                 steps=args.diffusion_steps, block_length=args.block_length, temperature=temperature)
    return ro, [args.prefill + clean(t) for t in tok.batch_decode(ro.final)]


def evaluate(args, model, tok, examples, score):
    """Greedy decoding. Returns mean scores and the individual outputs."""
    rows = []
    for i in range(0, len(examples), args.eval_batch):
        chunk = examples[i:i + args.eval_batch]
        _, texts = generate(args, model, tok, chunk, 0.0)
        rows += [{**score(t, e), "text": t} for t, e in zip(texts, chunk)]
    return {k: float(np.mean([r[k] for r in rows])) for k in ("reward", "solved", "formatted")}, rows


def main():
    """Train with RL, evaluating as we go. Each iteration:

    1. Sample `group` answers to each of `prompts` problems and score them.
    2. Pick k of the denoising steps of each answer, using the rule under test.
    3. Update the LoRA weights on those steps only.

    Writes config.json, log.jsonl, samples_<split>.json and the LoRA adapter to `--out`."""
    args = get_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    log_file = open(out / "log.jsonl", "w")

    def log(**kw):
        """Print one JSON record and append it to log.jsonl."""
        print(json.dumps(kw), flush=True)
        log_file.write(json.dumps(kw) + "\n")
        log_file.flush()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # Separate stream, so the rule's own random draws do not change the rollout noise.
    sel_gen = torch.Generator(device=dev).manual_seed(10_000 + args.seed)

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = A2DQwen3LMHeadModel.from_pretrained(args.model, dtype=torch.bfloat16).to(dev)
    # No LoRA dropout: log-probs must match between the rollout and the first update.
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # bf16 weights would round away lr=3e-5 updates
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.1)
    autocast = torch.autocast(dev, dtype=torch.bfloat16)
    stop_ids, mask_id = [tok.eos_token_id, tok.pad_token_id], tok.mask_token_id

    load, score = TASKS[args.task]
    data = load(args.n_eval)
    k = max(1, round(args.frac * args.diffusion_steps))
    assert k >= args.updates_per_rollout, "each update needs at least one step per completion"

    def run_eval(split, it):
        """Score a split, log the result and save every answer. Overwrites that split's previous samples."""
        with autocast:
            metrics, rows = evaluate(args, model, tok, data[split], score)
        log(kind="eval", split=split, iter=it, **metrics)
        (out / f"samples_{split}.json").write_text(json.dumps(rows, indent=1))

    run_eval("val", 0)
    order = random.Random(args.seed)  # same prompts for every rule at a given seed
    start = time.time()
    for it in range(1, (0 if args.eval_only else args.iters) + 1):
        # --- 1. Sample answers and score them ---
        t0 = time.time()
        examples = [e for e in order.sample(data["train"], args.prompts) for _ in range(args.group)]
        with autocast:
            ro, texts = generate(args, model, tok, examples, args.temperature)
        scores = [score(t, e) for t, e in zip(texts, examples)]
        r = torch.tensor([s["reward"] for s in scores], device=dev)
        # Advantage: how much better an answer scored than the average answer to the same problem.
        adv = (r.view(-1, args.group) - r.view(-1, args.group).mean(1, keepdim=True)).flatten()
        t_roll = time.time() - t0

        # --- 2. Pick the steps to train on: the only part that differs between methods ---
        pad = padding_steps(ro, stop_ids)
        steps, valid = select_steps(ro.entropy, k, args.rule, generator=sel_gen,
                                    exclude=pad if args.exclude_padding else None)
        # Spread each completion's steps across the updates in random order.
        perm = torch.rand(steps.shape, device=dev, generator=sel_gen).argsort(1)
        steps, valid = steps.gather(1, perm), valid.gather(1, perm)

        # --- 3. Update the model on the chosen steps ---
        stats = []
        for cols in torch.arange(k, device=dev).chunk(args.updates_per_rollout):
            # List the (answer, step) pairs in this update, leaving out invalid picks.
            rows, c = torch.where(valid[:, cols])
            s = steps[rows, cols[c]]
            for i in range(0, len(rows), args.micro_batch):
                rb, sb = rows[i:i + args.micro_batch], s[i:i + args.micro_batch]
                with autocast:
                    # Reference: the starting checkpoint, which is the model with its LoRA adapter turned off.
                    with torch.no_grad(), model.disable_adapter():
                        ref = step_logps(model, ro, rb, sb, mask_id)
                    new = step_logps(model, ro, rb, sb, mask_id)
                # PPO-style clipped policy gradient: the ratio compares the current model with the one that sampled.
                ratio = torch.exp(new - ro.logps[rb, sb])
                clipped = ratio.clamp(1 - args.eps, 1 + args.eps)
                pg = -torch.min(ratio * adv[rb], clipped * adv[rb])
                # Sample-based KL estimate. It is never negative, and is 0 when the model matches the reference.
                kl = torch.exp(ref - new) - (ref - new) - 1
                ((pg + args.beta * kl).sum() / len(rows)).backward()
                stats.append((kl.detach().mean().item(), (ratio.detach() - 1).abs().mean().item()))
            gnorm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item()
            opt.step()
            opt.zero_grad(set_to_none=True)

        log(kind="train", iter=it, reward=r.mean().item(), solved=float(np.mean([s["solved"] for s in scores])),
            formatted=float(np.mean([s["formatted"] for s in scores])), adv_std=adv.std().item(),
            kl=float(np.mean([a for a, _ in stats])), ratio_dev=float(np.mean([b for _, b in stats])),
            grad_norm=gnorm, entropy_selected=ro.entropy.gather(1, steps)[valid].mean().item(),
            entropy_all=ro.entropy.mean().item(), pad_frac_all=pad.float().mean().item(),
            pad_frac_selected=pad.gather(1, steps)[valid].float().mean().item(),
            mean_step_selected=steps[valid].float().mean().item(), pairs=int(valid.sum()),
            sec_rollout=t_roll, sec_iter=time.time() - t0)
        if it % args.eval_every == 0 or it == args.iters:
            run_eval("val", it)
            model.save_pretrained(out / "adapter")  # kept even if the job hits its time limit

    for split in ("test", "paper_test"):
        run_eval(split, 0 if args.eval_only else args.iters)
    log(kind="done", hours=(time.time() - start) / 3600,
        peak_gb=torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0)


if __name__ == "__main__":
    main()
