"""Masked-diffusion rollouts and denoising-step selection.

The sampler follows `EGSPOTrainer.generate` in egspo-dllm-rl (block-wise decoding,
low-confidence remasking, Gumbel sampling), but keeps only what training needs:
for each step, which positions were unmasked, with which tokens, their
log-probabilities, and the mean entropy of the distributions they came from.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

RULES = ("high_entropy", "random", "uniform", "low_entropy")


@dataclass
class Rollout:
    """A batch of generated answers, with what training needs to know about each denoising step.

    B = answers, P = prompt length, L = answer length, T = denoising steps, M = tokens written per step.
    """
    prompt_ids: torch.Tensor   # (B, P), left-padded
    prompt_mask: torch.Tensor  # (B, P)
    final: torch.Tensor        # (B, L) generated tokens
    positions: torch.Tensor    # (B, T, M) positions (within the response) unmasked at each step
    logps: torch.Tensor        # (B, T) mean log-prob of the tokens unmasked at each step
    entropy: torch.Tensor      # (B, T) mean entropy of the distributions at those positions
    step_of: torch.Tensor      # (B, L) step at which each position was unmasked

    def state_before(self, rows, steps, mask_id):
        """Response as the model saw it just before `steps` (one step per row)."""
        hidden = self.step_of[rows] >= steps[:, None]
        return torch.where(hidden, mask_id, self.final[rows])


def response_logits(model, prompt_ids, prompt_mask, response, positions=None, lo=0, hi=None):
    """Logits for response[lo:hi], or for per-row `positions`.

    The LM head runs only on the positions asked for: the vocabulary has ~152k
    entries, so computing logits everywhere would dominate time and memory.
    """
    ids = torch.cat([prompt_ids, response], dim=1)
    mask = torch.cat([prompt_mask, torch.ones_like(response)], dim=1)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    h = h[:, prompt_ids.shape[1]:]
    if positions is None:
        h = h[:, lo:hi]
    else:
        h = h.gather(1, positions[..., None].expand(-1, -1, h.shape[-1]))
    return base.lm_head(h).float()


@torch.no_grad()
def rollout(model, prompt_ids, prompt_mask, *, mask_id, gen_length, steps, block_length, temperature):
    """Generate with T=`steps` denoising steps, unmasking gen_length/steps tokens per step."""
    assert gen_length % block_length == 0 and gen_length % steps == 0
    n_blocks, m = gen_length // block_length, gen_length // steps
    assert steps % n_blocks == 0
    B, dev = prompt_ids.shape[0], prompt_ids.device
    x = torch.full((B, gen_length), mask_id, dtype=torch.long, device=dev)
    step_of = torch.zeros_like(x)
    todo = torch.ones_like(x, dtype=torch.bool)  # tracked separately in case the model emits the mask token
    all_pos, all_logp, all_ent = [], [], []

    for t in range(steps):
        # Each block gets an equal share of the steps; [lo, hi) is the block being written now.
        lo = (t // (steps // n_blocks)) * block_length
        hi = lo + block_length
        logits = response_logits(model, prompt_ids, prompt_mask, x, lo=lo, hi=hi)
        logp = F.log_softmax(logits, dim=-1)
        if temperature > 0:
            # argmax(exp(l) / (-log u)^temp) == argmax(l - temp * log(-log u)), in log space for stability
            u = torch.rand_like(logits).clamp_min(1e-20)
            tok = (logits - temperature * torch.log((-torch.log(u)).clamp_min(1e-20))).argmax(-1)
        else:
            tok = logits.argmax(-1)
        tok_logp = logp.gather(-1, tok[..., None])[..., 0]
        idx = tok_logp.masked_fill(~todo[:, lo:hi], -torch.inf).topk(m, dim=1).indices  # most confident m
        pos = idx + lo
        x.scatter_(1, pos, tok.gather(1, idx))
        step_of.scatter_(1, pos, t)
        todo.scatter_(1, pos, False)
        # Entropy of the model's prediction at each position: high means unsure.
        ent = -(logp.exp() * logp).sum(-1)
        all_pos.append(pos)
        all_logp.append(tok_logp.gather(1, idx).mean(1))
        all_ent.append(ent.gather(1, idx).mean(1))

    return Rollout(prompt_ids, prompt_mask, x, torch.stack(all_pos, 1), torch.stack(all_logp, 1),
                   torch.stack(all_ent, 1), step_of)


def padding_steps(ro, stop_ids):
    """(B, T) bool: steps that only filled positions after the first end-of-text token."""
    stop = torch.isin(ro.final, torch.tensor(stop_ids, device=ro.final.device))
    L = ro.final.shape[1]
    first = torch.where(stop.any(1), stop.int().argmax(1), L)
    return (ro.positions > first[:, None, None]).all(-1)


def select_steps(entropy, k, rule, *, exclude=None, generator=None):
    """Choose k denoising steps per completion. Returns (steps, valid), both (B, k).

    Rules:
      high_entropy  the k steps where the model was least sure (the paper's method)
      low_entropy   the k steps where it was most sure
      random        any k steps
      uniform       k evenly spaced steps

    `exclude` marks steps that may not be chosen (e.g. padding). A completion with fewer
    than k eligible steps uses all of them, and the rest are flagged invalid.
    """
    assert rule in RULES, rule
    B, T = entropy.shape
    assert 1 <= k <= T
    if rule == "random":
        score = torch.rand(B, T, device=entropy.device, generator=generator)
    elif rule == "uniform":
        # The paper's "uniform" baseline: S = {floor(i*T/k) : i in [0:k-1]}, evenly spaced
        # along the trajectory. The spacing is measured over the *eligible* steps, so with
        # --exclude_padding the k picks spread evenly across the non-blank steps instead of
        # bunching up against the last one. Without `exclude` the rank is the step index and
        # this is exactly the formula above. Scoring by distance to the nearest target (rather
        # than marking targets 1 and the rest 0) breaks ties towards a neighbouring step.
        eligible = torch.ones_like(entropy, dtype=torch.bool) if exclude is None else ~exclude
        rank = eligible.cumsum(1) - 1                              # (B, T) index among eligible
        n = eligible.sum(1, keepdim=True)                           # (B, 1) eligible count
        targets = (torch.arange(k, device=entropy.device) * n) // k  # (B, k)
        score = -(rank[:, :, None] - targets[:, None, :]).abs().amin(-1).float()
    else:
        score = entropy.float() if rule == "high_entropy" else -entropy.float()
    if exclude is not None:
        score = score.masked_fill(exclude, -torch.inf)
    top = score.topk(k, dim=1)
    return top.indices, torch.isfinite(top.values)


def step_logps(model, ro, rows, steps, mask_id):
    """Mean log-prob, under `model`, of the tokens unmasked at steps[i] of completion rows[i]."""
    pos = ro.positions[rows, steps]
    logits = response_logits(model, ro.prompt_ids[rows], ro.prompt_mask[rows],
                             ro.state_before(rows, steps, mask_id), positions=pos)
    return F.log_softmax(logits, dim=-1).gather(-1, ro.final[rows].gather(1, pos)[..., None])[..., 0].mean(1)
