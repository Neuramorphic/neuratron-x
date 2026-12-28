"""Multi-GPU run (torchrun, DDP) for the 1B-parameter scale-up. Same model, optimizer, schedule and
bf16 autocast as train_gpu.py; differences, all needed at this size:
  * data: one pass over non-overlapping windows in a fixed random order (no window is seen twice);
  * checkpoint + exact resume (model, optimizer, step, log), written atomically every --ckpt_every steps;
  * --bench N: time N steps and print global tokens/s, memory and the share of the GPU's peak.
Run:  torchrun --nproc_per_node=8 gpu/train_big.py --kind fla_kda_igBc --width 2048 --L 16 --H 16 ...
"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
sys.path.insert(0, os.path.dirname(__file__))
from model_fla import LM

p = argparse.ArgumentParser()
p.add_argument("--kind", default="fla_kda")
p.add_argument("--width", dest="d", type=int, default=2048, help="model width (not --d: torchrun reads that as its own option)")
p.add_argument("--L", type=int, default=16)
p.add_argument("--H", type=int, default=16)
p.add_argument("--T", type=int, default=2048)
p.add_argument("--bs", type=int, default=8, help="sequences per GPU per micro-step")
p.add_argument("--accum", type=int, default=4)
p.add_argument("--tokens", type=float, default=20e9)
p.add_argument("--lr", type=float, default=4e-4)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", default="/data")
p.add_argument("--out", default="/lab/out")
p.add_argument("--nevals", type=int, default=40)
p.add_argument("--ckpt_every", type=int, default=1000)
p.add_argument("--bench", type=int, default=0, help="only time N steps")
p.add_argument("--mlp_round", type=int, default=1, help="round the MLP width to a multiple of this (128 for the 1B runs)")
p.add_argument("--compile_mlp", type=int, default=0, help="torch.compile the norms, MLP and loss (same math)")
p.add_argument("--peak_tflops", type=float, default=989.0, help="dense bf16 peak per GPU (H100 SXM 989, B200 2250)")
a = p.parse_args()

dist.init_process_group("nccl")
rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
dev = f"cuda:{local}"
master = rank == 0
torch.manual_seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

tr = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
va = np.memmap(os.path.join(a.data, "val.bin"), dtype=np.uint16, mode="r")
V = 50304
seq_per_step = a.bs * a.accum * world
tok_per_step = seq_per_step * a.T
steps = a.bench or int(a.tokens // tok_per_step)
nwin = (len(tr) - 1) // a.T
order = np.random.default_rng(a.seed).permutation(nwin)   # same on every rank
if not a.bench and steps * seq_per_step > nwin:
    raise SystemExit(f"data too small: {nwin} windows for {steps * seq_per_step} sequences")
tag = f"{a.kind}-d{a.d}L{a.L}-lr{a.lr:g}-s{a.seed}"
os.makedirs(a.out, exist_ok=True)
CK = os.path.join(a.out, "ckpt.pt")


def batch(step, micro):
    first = (step * a.accum + micro) * world * a.bs + rank * a.bs
    ix = order[np.arange(first, first + a.bs) % nwin] * a.T
    x = torch.from_numpy(np.stack([tr[i:i + a.T + 1].astype(np.int64) for i in ix]))
    return x[:, :-1].pin_memory().to(dev, non_blocking=True), x[:, 1:].pin_memory().to(dev, non_blocking=True)


if a.compile_mlp:  # same computation, fused by the compiler; the fla mixer itself is not compiled
    import model_fla as MF, torch._dynamo as TD
    for k in ("recompile_limit", "cache_size_limit"):  # 16 blocks must never fall back to eager
        if hasattr(TD.config, k): setattr(TD.config, k, 64)
    _norm = torch.compile(lambda mod, x: mod(x))
    def _mlp(blk, x):
        u, v = blk.up(blk.n2(x)).chunk(2, -1)
        return x + blk.down(F.silu(u) * v)
    _mlp = torch.compile(_mlp)
    def _fwd(self, x):
        x = x + self.mix(_norm(self.n1, x))
        return _mlp(self, x)
    MF.Block.forward = _fwd
model = LM(V, d=a.d, L=a.L, H=a.H, kind=a.kind, mlp_round=a.mlp_round).to(dev)
nparam = sum(p.numel() for p in model.parameters())
dmodel = DDP(model, device_ids=[local])
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
other = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                        lr=a.lr, betas=(0.9, 0.95), fused=True)
warm = max(1, int(0.02 * steps))
lr_at = lambda s: a.lr * min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
vrng = np.random.default_rng(999)
vbatches = []
for _ in range(20):  # 20 x 16 fixed validation sequences
    ix = vrng.integers(0, len(va) - a.T - 1, 16)
    x = torch.from_numpy(np.stack([va[i:i + a.T + 1].astype(np.int64) for i in ix])).to(dev)
    vbatches.append((x[:, :-1], x[:, 1:]))


@torch.no_grad()
def evaluate():
    model.eval(); tot = 0.0
    for x, y in vbatches:
        with torch.autocast("cuda", torch.bfloat16):
            tot += F.cross_entropy(model(x).float().flatten(0, 1), y.flatten()).item()
    model.train()
    return tot / len(vbatches)


start, log = 0, []
if not a.bench and os.path.exists(CK):
    ck = torch.load(CK, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start, log = ck["step"], ck["log"]
    if master: print(f"resumed at step {start}", flush=True)
if master:
    print(tag, f"mlp width {model.blocks[0].down.in_features}", f"params {nparam/1e6:.1f}M steps {steps} tok/step {tok_per_step} world {world} windows {nwin}", flush=True)
every = max(1, steps // a.nevals)
t0 = time.time(); tstart = None; bad = torch.zeros(1, device=dev)
for step in range(start, steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    li = 0.0
    for m in range(a.accum):
        x, y = batch(step, m)
        ctx = dmodel.no_sync() if m < a.accum - 1 else torch.enable_grad()
        with ctx, torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(dmodel(x).float().flatten(0, 1), y.flatten()) / a.accum
            loss.backward()
        li += loss.detach()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    if step == start + 9:
        torch.cuda.synchronize(); tstart = time.time()
    if a.bench and step == steps - 1:
        torch.cuda.synchronize()
        tps = (steps - 10) * tok_per_step / (time.time() - tstart)
        mem = torch.tensor([torch.cuda.max_memory_allocated() / 1e9], device=dev)
        dist.all_reduce(mem, op=dist.ReduceOp.MAX)
        if master:
            mfu = 6 * nparam * tps / (world * a.peak_tflops * 1e12)
            print(f"BENCH {tag} T{a.T} bs{a.bs} accum{a.accum} world{world} params {nparam/1e6:.1f}M "
                  f"{tps:,.0f} tok/s  mem {mem.item():.1f} GB  peak-share {100*mfu:.1f}%", flush=True)
        break
    bad.fill_(0.0 if math.isfinite(li.item()) else 1.0)
    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if bad.item() > 0:
        log.append({"step": step, "diverged": True})
        if master: print("DIVERGED", flush=True)
        break
    done = step + 1
    if master and done % 200 == 0 and tstart is not None:
        print(f"step {done} train {li.item():.4f} {(done - start - 10) * tok_per_step / (time.time() - tstart):,.0f} tok/s",
              flush=True)
    if not a.bench and (done % every == 0 or done == steps):
        vl = evaluate()
        r = dict(step=done, tokens=done * tok_per_step, train=li.item(), val=vl, ppl=math.exp(vl),
                 sec=round(time.time() - t0), gnorm=gn.item())
        log.append(r)
        if master:
            print(tag, r, flush=True)
            json.dump({"tag": tag, "args": vars(a), "params": nparam, "world": world, "log": log},
                      open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    if master and not a.bench and (done % a.ckpt_every == 0) and done < steps:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": done, "log": log}, CK + ".tmp")
        os.replace(CK + ".tmp", CK)
if master and not a.bench and log and not log[-1].get("diverged"):
    torch.save(model.state_dict(), os.path.join(a.out, tag + ".pt"))
dist.barrier()
dist.destroy_process_group()
