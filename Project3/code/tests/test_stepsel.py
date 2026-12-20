"""CPU tests on a tiny random model. Run: python -m pytest -q code/tests"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))  # shared code
import tasks  # noqa: E402
from diffusion import RULES, padding_steps, rollout, select_steps, step_logps  # noqa: E402

MASK = 60


@pytest.fixture(scope="module")
def setup():
    """A tiny random Qwen3 model, three random prompts and small sampler settings."""
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, attn_implementation="eager")
    model = Qwen3ForCausalLM(cfg).eval()
    prompt = torch.randint(0, 59, (3, 7))
    kw = dict(mask_id=MASK, gen_length=16, steps=8, block_length=8)
    return model, prompt, kw


def test_matches_upstream_sampler(setup):
    """Greedy decoding gives the same trajectory, log-probs and entropies as EGSPOTrainer.generate."""
    from egspo_trainer import EGSPOTrainer
    model, prompt, kw = setup
    fake = SimpleNamespace(args=SimpleNamespace(fp16=False), processing_class=SimpleNamespace(eos_token_id=1),
                           get_num_transfer_tokens=lambda m, s: EGSPOTrainer.get_num_transfer_tokens(None, m, s),
                           add_gumbel_noise=lambda l, temperature, dtype: l)
    traj, logps, probs, _, _ = EGSPOTrainer.generate(fake, model, prompt, temperature=0.0, return_metadata=True, **kw)
    ro = rollout(model, prompt, torch.ones_like(prompt), temperature=0.0, **kw)
    assert torch.equal(traj[-1][:, 7:], ro.final)
    for t in range(8):
        before = ro.state_before(torch.arange(3), torch.full((3,), t), MASK)
        assert torch.equal(traj[t][:, 7:], before)
    assert torch.allclose(logps.mean(-1).T, ro.logps, atol=1e-4)
    ent = -(probs * torch.log(probs + 1e-8)).sum(-1).mean(-1).T
    assert torch.allclose(ent, ro.entropy, atol=1e-4)


def test_recomputed_logps_match_rollout(setup):
    """Before any update the importance ratio must be exactly 1 at every step."""
    model, prompt, kw = setup
    ro = rollout(model, prompt, torch.ones_like(prompt), temperature=0.9, **kw)
    rows, steps = torch.where(torch.ones(3, 8, dtype=torch.bool))
    assert torch.allclose(step_logps(model, ro, rows, steps, MASK), ro.logps[rows, steps], atol=1e-4)
    assert torch.equal(ro.positions.flatten(1).sort(1).values, torch.arange(16).expand(3, -1))  # each position once


def test_sampling_follows_temperature():
    """The log-space Gumbel trick samples from softmax(logits / temperature)."""
    torch.manual_seed(0)
    logits, temp = torch.tensor([1.0, 0.0, -1.0]), 0.9
    u = torch.rand(200_000, 3)
    tok = (logits - temp * torch.log(-torch.log(u))).argmax(-1)
    assert torch.allclose(torch.bincount(tok).float() / len(tok), F.softmax(logits / temp, -1), atol=0.01)


def test_selection_rules():
    """Each rule picks the steps it should, and never an excluded one."""
    ent = torch.tensor([[0.1, 3.0, 0.5, 2.0, 0.0, 1.0]]).repeat(2, 1)
    pick = lambda rule, k, **kw: select_steps(ent, k, rule, **kw)
    assert set(pick("high_entropy", 2)[0][0].tolist()) == {1, 3}
    assert set(pick("low_entropy", 2)[0][0].tolist()) == {0, 4}
    # Uniform is evenly spaced and ignores entropy: T=6, k=3 -> {0, 2, 4}.
    s, v = pick("uniform", 3)
    assert v.all() and s.sort(1).values.tolist() == [[0, 2, 4]] * 2
    assert set(pick("uniform", 2)[0][0].tolist()) == {0, 3}
    for rule in RULES:  # at 100% every rule picks the same set, so the rules must agree there
        s, v = pick(rule, 6)
        assert v.all() and s.sort(1).values.tolist() == [list(range(6))] * 2
    many = torch.rand(6000, 6)
    counts = torch.bincount(select_steps(many, 2, "random")[0].flatten(), minlength=6) / 6000
    assert torch.allclose(counts, torch.full((6,), 1 / 3), atol=0.03)
    excl = torch.tensor([[0, 1, 0, 1, 1, 1]] * 2, dtype=torch.bool)
    s, v = pick("high_entropy", 3, exclude=excl)
    assert v.sum(1).tolist() == [2, 2] and set(s[0][v[0]].tolist()) == {0, 2}
    excl = torch.tensor([[0, 0, 0, 0, 1, 0]] * 2, dtype=torch.bool)  # the lowest-entropy step is padding
    s, v = pick("low_entropy", 2, exclude=excl)
    assert v.all() and set(s[0].tolist()) == {0, 2}
    # Uniform spaces itself over the eligible steps, so excluding the tail spreads the picks
    # across what is left instead of bunching them against the last eligible step. Here rows
    # 0 and 1 keep 4 and 6 steps: k=2 -> ranks 0 and 2, i.e. {0, 2} and {0, 2}.
    excl = torch.tensor([[0, 0, 0, 0, 1, 1], [0] * 6], dtype=torch.bool)
    s, v = pick("uniform", 2, exclude=excl)
    assert v.all() and s.sort(1).values.tolist() == [[0, 2], [0, 3]]
    big = torch.rand(1, 64)
    tail = torch.zeros(1, 64, dtype=torch.bool)
    tail[0, 40:] = True  # the answer ends at step 40; the rest write blanks
    s, v = select_steps(big, 16, "uniform", exclude=tail)
    assert v.all() and not tail.gather(1, s).any() and len(set(s[0].tolist())) == 16
    assert s.max() < 40 and (s.sort(1).values.diff() >= 2).all()  # spread out, not clustered


def test_padding_steps():
    """Only steps that write entirely after the end-of-text token count as blank."""
    ro = SimpleNamespace(final=torch.tensor([[5, 5, 1, 1, 1, 1], [5, 5, 5, 5, 5, 5]]),
                         positions=torch.tensor([[[0, 1], [2, 3], [4, 5]]] * 2))
    assert padding_steps(ro, [1, 2]).tolist() == [[False, False, True], [False] * 3]


def test_rewards():
    """Correct, wrong and missing answers get the right reward, and 99**99**99 does not hang."""
    ex = {"puzzle": "0321003004002100", "solution": "4321123434122143"}
    s = tasks.score_sudoku("<answer>4321123434122143</answer>", ex)
    assert s == {"reward": 1.0, "solved": 1.0, "formatted": 1.0}
    assert tasks.score_sudoku("no tags", ex)["reward"] == 0.0
    assert tasks.score_sudoku("<answer>" + "4" * 16 + "</answer>", ex)["solved"] == 0.0
    cd = {"numbers": [2, 3, 4], "target": 5}
    assert tasks.score_countdown("<answer>2*4-3</answer>", cd)["reward"] == 1.0
    assert tasks.score_countdown("<answer>2+4-3</answer>", cd)["reward"] == 0.1
    assert tasks.score_countdown("<answer>99**99**99</answer>", {"numbers": [99] * 3, "target": 5})["solved"] == 0.0


def test_sudoku_splits_are_disjoint():
    """No Sudoku puzzle is in two splits."""
    d = tasks.load_sudoku(64)
    sets = [{e["puzzle"] for e in d[s]} for s in ("train", "val", "test", "paper_test")]
    assert sum(map(len, sets)) == len(set.union(*sets))
