"""Training run: GPT-2 tokens (FineWeb-Edu), bf16 autocast, fixed token budget."""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from model_fla import LM

p = argparse.ArgumentParser()
p.add_argument("--kind", default="rdn")
p.add_argument("--d", type=int, default=768)
p.add_argument("--L", type=int, default=12)
p.add_argument("--H", type=int, default=12)
p.add_argument("--T", type=int, default=1024)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--accum", type=int, default=1)
p.add_argument("--tokens", type=float, default=1e9)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", default="/data")
p.add_argument("--out", default="results-gpu")
p.add_argument("--compile", type=int, default=1)
p.add_argument("--bench", type=int, default=0, help="only time N steps")
a = p.parse_args()
torch.manual_seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = "cuda"
tr = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
va = np.memmap(os.path.join(a.data, "val.bin"), dtype=np.uint16, mode="r")
V = 50304
tok_per_step = a.bs * a.T * a.accum
steps = a.bench or int(a.tokens // tok_per_step)
tag = f"{a.kind}-d{a.d}L{a.L}-lr{a.lr:g}-s{a.seed}"
os.makedirs(a.out, exist_ok=True)


def get(src, n, rng):
    ix = rng.integers(0, len(src) - a.T - 1, n)
    x = torch.from_numpy(np.stack([src[i:i + a.T + 1].astype(np.int64) for i in ix]))
    return x[:, :-1].pin_memory().to(dev, non_blocking=True), x[:, 1:].pin_memory().to(dev, non_blocking=True)


model = LM(V, d=a.d, L=a.L, H=a.H, kind=a.kind).to(dev)
nparam = sum(p.numel() for p in model.parameters())
cmodel = torch.compile(model) if a.compile else model
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
other = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                        lr=a.lr, betas=(0.9, 0.95), fused=True)
warm = max(1, int(0.02 * steps))
lr_at = lambda s: a.lr * min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
rng = np.random.default_rng(a.seed)
vrng = np.random.default_rng(999)
vbatches = [get(va, 16, vrng) for _ in range(20)]  # 327k fixed val tokens


@torch.no_grad()
def evaluate():
    model.eval(); tot = 0.0
    for x, y in vbatches:
        with torch.autocast("cuda", torch.bfloat16):
            tot += F.cross_entropy(cmodel(x).float().flatten(0, 1), y.flatten()).item()
    model.train()
    return tot / len(vbatches)


print(tag, f"params {nparam/1e6:.1f}M steps {steps} tok/step {tok_per_step}",
      f"qlinear {getattr(model, 'n_qlinear', 0)} qrest {getattr(model, 'n_qrest', 0)} allint {getattr(model, 'allint', False)}", flush=True)
log = []; t0 = time.time(); tstart = None
for step in range(steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    for _ in range(a.accum):
        x, y = get(tr, a.bs, rng)
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(cmodel(x).float().flatten(0, 1), y.flatten()) / a.accum
        loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    if step == 9:
        torch.cuda.synchronize(); tstart = time.time()
    if a.bench and step == steps - 1:
        torch.cuda.synchronize()
        tps = (steps - 10) * tok_per_step / (time.time() - tstart)
        print(f"BENCH {tag} {tps:,.0f} tok/s  mem {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
        sys.exit(0)
    li = loss.item() * a.accum
    if not math.isfinite(li):
        log.append({"step": step, "diverged": True}); print("DIVERGED", flush=True); break
    if not a.bench and ((step + 1) % max(1, steps // 10) == 0 or step == steps - 1):
        vl = evaluate()
        r = dict(step=step + 1, tokens=(step + 1) * tok_per_step, train=li, val=vl, ppl=math.exp(vl),
                 sec=round(time.time() - t0), gnorm=gn.item())
        log.append(r); print(tag, r, flush=True)
        json.dump({"tag": tag, "args": vars(a), "params": nparam, "log": log},
                  open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
if not a.bench:
    torch.save(model.state_dict(), os.path.join(a.out, tag + ".pt"))
