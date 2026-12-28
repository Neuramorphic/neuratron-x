"""Checks for fla_gdn2_igBc before training (notes/gdn2-intgate-2b-prereg.md). Exit 1 on any failure.
1) same parameter count and, for each seed, the same initial weights as fla_gdn2 (paired runs);
2) with rounding switched off, the integer-gate path gives exactly the official layer's output;
3) with rounding on, the decays reaching the kernel lie on the ladder and b, w on the 1/16 grid, inside [0, 1];
4) forward and backward are finite, gradients reach every gate projection, and the model stays causal."""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(__file__))
import model_fla as MF
from model_fla import LM

V, res, ok = 50304, {}, True
def build(kind, seed, L=12):
    torch.manual_seed(seed)
    return LM(V, d=768, L=L, H=12, kind=kind)

for s in (0, 1, 2):
    a, b = build("fla_gdn2", s), build("fla_gdn2_igBc", s)
    sa, sb = a.state_dict(), b.state_dict()
    same = list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    n = sum(p.numel() for p in b.parameters())
    res[f"init_s{s}"] = dict(same_init=same, params=n)
    ok &= same and n == 131229000
    del a, b

torch.manual_seed(0)
x = torch.randint(0, V, (2, 512), device="cuda")
ref = build("fla_gdn2", 0, L=2).cuda().eval()
m = build("fla_gdn2_igBc", 0, L=2).cuda().eval()
m.load_state_dict(ref.state_dict())
s1, s2 = MF.snap_logdecay, MF.snap16
MF.snap_logdecay = lambda t, **k: t
MF.snap16 = lambda t: t
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    d = (m(x).float() - ref(x).float()).abs().max().item()
MF.snap_logdecay, MF.snap16 = s1, s2
res["no_round_max_diff"] = d
ok &= d == 0.0

seen = {"g": [], "b": []}
def spy(t, f=s1, **k):
    o = f(t, **k); seen["g"].append(o.detach()); return o
def spy16(t, f=s2):
    o = f(t); seen["b"].append(o.detach()); return o
MF.snap_logdecay, MF.snap16 = spy, spy16
m.train()
with torch.autocast("cuda", torch.bfloat16):
    out = m(x)
    loss = out.float().pow(2).mean()
loss.backward()
MF.snap_logdecay, MF.snap16 = s1, s2
lad = MF._ladder_log(torch.device("cuda"))
g = torch.cat([t.float().flatten() for t in seen["g"]])
bw = torch.cat([t.float().flatten() for t in seen["b"]])
on_lad = (g.unsqueeze(-1) - lad).abs().min(-1).values.max().item()
grid = (bw * 16 - (bw * 16).round()).abs().max().item()
res.update(ladder_dist=on_lad, grid16_dist=grid, bw_min=bw.min().item(), bw_max=bw.max().item(),
           n_gate_calls=len(seen["g"]), n_bw_tensors=len(seen["b"]),
           distinct_decays=int(torch.unique(g).numel()), distinct_bw=int(torch.unique(bw).numel()))
ok &= on_lad < 1e-6 and grid < 1e-6 and bw.min().item() >= 0 and bw.max().item() <= 1
ok &= len(seen["g"]) == 2 and len(seen["b"]) == 4
grads = {n: p.grad for n, p in m.named_parameters()}
finite = all(t is None or torch.isfinite(t).all().item() for t in grads.values())
gate_proj = [n for n in grads if any(k in n for k in ("f_proj", "b_proj", "w_proj", "A_log", "dt_bias"))]
reach = all(grads[n] is not None and grads[n].abs().sum().item() > 0 for n in gate_proj)
res.update(grads_finite=finite, gate_params=len(gate_proj), grads_reach_gates=reach)
ok &= finite and reach and len(gate_proj) > 0

m.eval()
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    x2 = x.clone(); x2[:, 400:] = 7
    c = (m(x).float()[:, :400] - m(x2).float()[:, :400]).abs().max().item()
res["causal_max_diff"] = c
ok &= c < 1e-3

res["ALL_OK"] = bool(ok)
print(json.dumps(res, indent=1), flush=True)
sys.exit(0 if ok else 1)
