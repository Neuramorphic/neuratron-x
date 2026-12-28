"""Multi-query associative recall with integer gates (notes/mqar-prereg.md).

usage: mqar.py <out.jsonl> <datadir> <run> [<run> ...]     run = task:d:mixer:lr, e.g. A:128:int:3e-3
Mixer 'float' = official fla KimiDeltaAttention; 'int' = the same layer with the paper's integer gates (arm Bc)."""
import os, sys, json, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
import model_fla as MF

V = 8192
TASKS = {"A": dict(L=512, N=64, bs=128), "B": dict(L=2048, N=64, bs=32)}
STEPS = 15625
NTRAIN, NTEST = 100_000, 3_000
BINS = {"A": (128, 256), "B": (256, 1024)}


def generate(n, L, N, seed):
    """x (n,L) int16; qpos, val, dist (n,N) int16."""
    rng = np.random.default_rng(seed)
    X, Q, Y, D = [], [], [], []
    for s in range(0, n, 5000):
        m = min(5000, n - s)
        keys = np.argsort(rng.random((m, 4095)), 1)[:, :N] + 1              # distinct keys in 1..4095
        vals = rng.integers(4096, 8192, (m, N))
        x = rng.integers(1, 8192, (m, L))
        x[:, 0:2 * N:2] = keys; x[:, 1:2 * N:2] = vals
        qpos = np.argsort(rng.random((m, L - 2 * N)), 1)[:, :N] + 2 * N     # distinct query positions, random order
        np.put_along_axis(x, qpos, keys, 1)                                  # key j queried at qpos[:, j]
        X.append(x.astype(np.int16)); Q.append(qpos.astype(np.int16)); Y.append(vals.astype(np.int16))
        D.append((qpos - 2 * np.arange(N)[None]).astype(np.int16))           # distance from key to query
    return np.concatenate(X), np.concatenate(Q), np.concatenate(Y), np.concatenate(D)


def data(dd, task):
    L, N = TASKS[task]["L"], TASKS[task]["N"]
    p = os.path.join(dd, f"mqar_{task}.npz")
    if not os.path.exists(p):
        tr, te = generate(NTRAIN, L, N, 1), generate(NTEST, L, N, 2)
        np.savez(p, *tr, *te)
    z = np.load(p)
    return [z[f"arr_{i}"] for i in range(4)], [z[f"arr_{i}"] for i in range(4, 8)]


class Net(nn.Module):
    def __init__(self, d, mixer):
        super().__init__()
        import fla.layers as FL
        kw = dict(hidden_size=d, num_heads=d // 64, head_dim=64, expand_v=1)
        mk = (lambda i: FL.KimiDeltaAttention(layer_idx=i, **kw)) if mixer == "float" else \
             (lambda i: MF.make_intgate("KimiDeltaAttention", "Bc", layer_idx=i, **kw))
        hid = int(8 / 3 * d)
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList(nn.ModuleDict(dict(n1=MF.RMSNorm(d), mix=mk(i), n2=MF.RMSNorm(d),
                                                       up=nn.Linear(d, 2 * hid, bias=False),
                                                       down=nn.Linear(hid, d, bias=False))) for i in range(2))
        self.norm = MF.RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False); self.head.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward(self, x, qpos):
        h = self.emb(x)
        for b in self.blocks:
            o = b["mix"](b["n1"](h)); h = h + (o[0] if isinstance(o, tuple) else o)
            a, g = b["up"](b["n2"](h)).chunk(2, -1); h = h + b["down"](F.silu(a) * g)
        h = torch.gather(h, 1, qpos[..., None].expand(-1, -1, h.shape[-1]))  # only query positions
        return self.head(self.norm(h))


def check_int(net, x, q):
    """Integer mixer: every decay reaching the kernel on the ladder, every beta on the 1/16 grid."""
    seen = {"g": [], "b": []}
    s1, s2 = MF.snap_logdecay, MF.snap16
    MF.snap_logdecay = lambda t, **k: (seen["g"].append(s1(t, **k).detach()), seen["g"][-1])[1]
    MF.snap16 = lambda t: (seen["b"].append(s2(t).detach()), seen["b"][-1])[1]
    try:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            net(x, q)
    finally:
        MF.snap_logdecay, MF.snap16 = s1, s2
    lad = MF._ladder_log(x.device)
    g = torch.cat([t.float().flatten() for t in seen["g"]]); b = torch.cat([t.float().flatten() for t in seen["b"]])
    on = (g[:, None] - lad).abs().min(-1).values.max().item()
    grid = (b * 16 - (b * 16).round()).abs().max().item()
    assert len(seen["g"]) == 2 and len(seen["b"]) == 2 and on < 1e-6 and grid < 1e-6 and b.min() >= 0 and b.max() <= 1, \
        (len(seen["g"]), len(seen["b"]), on, grid)
    return dict(ladder_dist=on, grid16_dist=grid, distinct_decays=int(torch.unique(g).numel()))


def run(dd, spec):
    task, d, mixer, lr = spec.split(":"); d = int(d); lr = float(lr)
    cfg = TASKS[task]; bs = cfg["bs"]
    (Xtr, Qtr, Ytr, _), (Xte, Qte, Yte, Dte) = data(dd, task)
    torch.manual_seed(0)
    net = Net(d, mixer).cuda()
    dec = [p for p in net.parameters() if p.dim() >= 2]; oth = [p for p in net.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": dec, "weight_decay": 0.1}, {"params": oth, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=True)
    warm = int(0.02 * STEPS)
    sched = lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / (STEPS - warm)))
    rng = np.random.default_rng(0)
    perm, pi = rng.permutation(NTRAIN), 0
    cuda = lambda a: torch.from_numpy(a.astype(np.int64)).cuda(non_blocking=True)
    chk = None
    t0 = time.time(); losses = []
    for s in range(STEPS):
        if pi + bs > NTRAIN:
            perm, pi = rng.permutation(NTRAIN), 0
        ix = np.sort(perm[pi:pi + bs]); pi += bs
        x, q, y = cuda(Xtr[ix]), cuda(Qtr[ix]), cuda(Ytr[ix])
        if s == 0 and mixer == "int":
            chk = check_int(net, x, q)
        for gr in opt.param_groups: gr["lr"] = lr * sched(s)
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(net(x, q).float().flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if s % 500 == 0 or s == STEPS - 1:
            losses.append([s, loss.item()])
            if s == 500: print(f"  {spec}: {500 / (time.time() - t0):.1f} steps/s", flush=True)
            if not math.isfinite(loss.item()): break
    net.eval(); hit = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, NTEST, 100):
            pred = net(cuda(Xte[i:i + 100]), cuda(Qte[i:i + 100])).argmax(-1)
            hit.append((pred == cuda(Yte[i:i + 100])).cpu().numpy())
    hit = np.concatenate(hit); dist = Dte.astype(np.int64)
    lo, hi = BINS[task]
    bins = {f"<{lo}": hit[dist < lo].mean(), f"{lo}-{hi}": hit[(dist >= lo) & (dist < hi)].mean(), f">={hi}": hit[dist >= hi].mean()}
    return dict(run=spec, task=task, d=d, mixer=mixer, lr=lr, acc=float(hit.mean()),
                acc_by_distance={k: float(v) for k, v in bins.items()}, loss_curve=losses,
                final_loss=losses[-1][1], sec=round(time.time() - t0), check=chk,
                params=sum(p.numel() for p in net.parameters()))


if __name__ == "__main__":
    out, dd = sys.argv[1], sys.argv[2]
    os.makedirs(dd, exist_ok=True)
    done = {json.loads(l)["run"] for l in open(out)} if os.path.exists(out) else set()
    for spec in sys.argv[3:]:
        if spec in done: continue
        r = run(dd, spec)
        print(json.dumps({k: r[k] for k in ("run", "acc", "acc_by_distance", "final_loss", "sec")}), flush=True)
        with open(out, "a") as f: f.write(json.dumps(r) + "\n")
