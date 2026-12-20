"""Where does rollout time go, and which prompt format gives the untrained model usable rewards?"""
import sys, time, types, numpy as np, torch
from pathlib import Path
from transformers import AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))  # shared code
from modeling_a2d_qwen3 import A2DQwen3LMHeadModel
from tasks import TASKS
from train import generate
from diffusion import padding_steps, response_logits

name = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
tok = AutoTokenizer.from_pretrained(name, padding_side="left")
model = A2DQwen3LMHeadModel.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
print(torch.cuda.get_device_name(), "attn:", model.config._attn_implementation, flush=True)

def timed(label, fn, n=5):
    """Print the average time of fn() over n calls, after one warm-up call."""
    fn(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize(); print(f"{label}: {(time.time()-t)/n*1000:.0f} ms", flush=True)

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    ids, mask, x = torch.randint(0, 1000, (48, 260)).cuda(), torch.ones(48, 260, dtype=torch.long).cuda(), torch.randint(0, 1000, (48, 128)).cuda()
    timed("backbone + head on one block", lambda: response_logits(model, ids, mask, x, lo=0, hi=32))
    timed("backbone only", lambda: model.model(input_ids=torch.cat([ids, x], 1), attention_mask=torch.ones(48, 388, dtype=torch.long).cuda(), use_cache=False))
    lg = response_logits(model, ids, mask, x, lo=0, hi=32)
    timed("log_softmax + entropy", lambda: (lambda p: -(p.exp() * p).sum(-1))(torch.log_softmax(lg, -1)))
    timed("gumbel sampling", lambda: (lg - .9 * torch.log(-torch.log(torch.rand_like(lg).clamp_min(1e-20)))).argmax(-1))

    data = {t: TASKS[t][0](128)["val"][:48] for t in TASKS}
    for task in TASKS:
        for prefill, length in [("", 128), ("<reasoning>\n", 128), ("<answer>\n", 32)]:
            for temp in (0.0, 0.5, 0.9):
                a = types.SimpleNamespace(prefill=prefill, gen_length=length, diffusion_steps=length // 2, block_length=32)
                torch.manual_seed(0); t0 = time.time()
                ro, texts = generate(a, model, tok, data[task], temp)
                s = [TASKS[task][1](t, e) for t, e in zip(texts, data[task])]
                m = {k: round(float(np.mean([r[k] for r in s])), 3) for k in s[0]}
                pad = padding_steps(ro, [tok.eos_token_id, tok.pad_token_id]).float().mean().item()
                print(f"{task:9} prefill={prefill!r:16} len={length} temp={temp} {m} pad={pad:.2f} {time.time()-t0:.1f}s | {texts[0][:160]!r}", flush=True)
