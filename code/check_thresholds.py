"""Exhaustive check: can the integer gates be selected by threshold comparisons on the pre-activation,
with no exp/softplus/sigmoid, and give exactly the value the trained model uses?

For every finite bf16 value z (the gate pre-activation is bf16 under autocast) and every channel of every layer
of a trained KDA integer-gate checkpoint, compares
  reference: the training path (gpu/model_fla.py, arm Bc): g = -exp(A_log) * softplus(z + dt_bias) in float32,
             rounded to the nearest ladder value in log space (bucketize on midpoints);
  threshold: rung = number of the 22 per-channel thresholds t_j that z lies below, with
             t_j = softplus^-1(-mid_j / exp(A_log)) - dt_bias (computed in float64, then stored as float32);
then with the thresholds read off the bf16 grid itself (exact by construction if the rung is monotone in z);
and for beta (per head, no per-channel parameters): round(16 sigmoid(z)) versus the number of the 16 fixed
thresholds logit((k + 1/2) / 16) that z exceeds.
usage: check_thresholds.py <ckpt.pt> [...]   (CPU only)"""
import sys, json
import torch, torch.nn.functional as F

LAD = torch.tensor([2.0 ** -j for j in range(8, 0, -1)] + [1 - 2.0 ** -k for k in range(2, 17)]).log()  # float32
MID = (LAD[1:] + LAD[:-1]) / 2                                     # float32, as snap_logdecay


def all_bf16():
    b = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    return b[torch.isfinite(b)]


Z = all_bf16()                                                     # 65,280 finite bf16 values
Zf, Zd = Z.float(), Z.double()


def layer(A_log, dt):
    H, K = A_log.numel(), dt.numel() // A_log.numel()
    A = A_log.float().exp()                                        # as the training path
    out = dict(n=0, mism_f32=0, mism_f64=0, maxdiff=0, used_rungs=set())
    for h in range(H):
        d = dt.view(H, K)[h].float()                               # (K,)
        g = -A[h] * F.softplus(Zf[:, None] + d[None])              # (Z, K) float32, training arithmetic
        ref = torch.bucketize(g.clamp(LAD[0], LAD[-1]).contiguous(), MID)
        y = (-MID.double() / A[h].double())                        # (22,) > 0
        t = torch.log(torch.expm1(y))[None, :] - d.double()[:, None]   # (K, 22) thresholds on z, float64
        thr64 = (Zd[:, None, None] < t[None]).sum(-1)              # (Z, K)
        thr32 = (Zf[:, None, None] < t.float()[None]).sum(-1)
        out["n"] += ref.numel()
        out["mism_f64"] += (thr64 != ref).sum().item()
        out["mism_f32"] += (thr32 != ref).sum().item()
        out["maxdiff"] = max(out["maxdiff"], (thr32 - ref).abs().max().item())
    out["used_rungs"] = None
    return out


def grid_exact(A_log, dt):
    """Monotonicity of the training-path rung in z, and thresholds read off the bf16 grid itself
    (T_j = smallest bf16 z whose rung is <= j): mismatches with the training path."""
    H, K = A_log.numel(), dt.numel() // A_log.numel()
    A = A_log.float().exp(); Zs = Zf.sort().values; viol = mis = 0
    for h in range(H):
        g = -A[h] * F.softplus(Zs[:, None] + dt.view(H, K)[h].float()[None])
        ref = torch.bucketize(g.clamp(LAD[0], LAD[-1]).contiguous(), MID)
        viol += (ref[1:] > ref[:-1]).sum().item()
        T = torch.stack([Zs[(ref <= j).float().argmax(0)] for j in range(22)], 1)
        mis += ((Zs[:, None, None] < T[None]).sum(-1) != ref).sum().item()
    return viol, mis


def beta():
    ref = torch.round(torch.sigmoid(Zf) * 16)                      # snap16(sigmoid) in float32
    k = torch.arange(16, dtype=torch.float64)
    t = torch.log((k + 0.5) / 16) - torch.log1p(-(k + 0.5) / 16)  # logit((k+1/2)/16)
    thr64 = (Zd[:, None] > t[None]).sum(-1)
    thr32 = (Zf[:, None] > t.float()[None]).sum(-1)
    bad = (thr32 != ref).nonzero().flatten()
    return dict(n=ref.numel(), mism_f64=(thr64 != ref).sum().item(), mism_f32=(thr32 != ref).sum().item(),
                examples=[[Z[i].item(), ref[i].item(), thr32[i].item()] for i in bad[:5]])


if __name__ == "__main__":
    res = {"beta": beta()}
    print("beta:", res["beta"], flush=True)
    for pt in sys.argv[1:]:
        sd = torch.load(pt, map_location="cpu")
        tot = dict(n=0, mism_f32=0, mism_f64=0, maxdiff=0, monotonicity_violations=0, mism_bf16_grid=0)
        for i in range(12):
            r = layer(sd[f"blocks.{i}.mix.layer.A_log"], sd[f"blocks.{i}.mix.layer.dt_bias"])
            for k in ("n", "mism_f32", "mism_f64"): tot[k] += r[k]
            tot["maxdiff"] = max(tot["maxdiff"], r["maxdiff"])
            v, m = grid_exact(sd[f"blocks.{i}.mix.layer.A_log"], sd[f"blocks.{i}.mix.layer.dt_bias"])
            tot["monotonicity_violations"] += v; tot["mism_bf16_grid"] += m
        res[pt.split("/")[-1]] = tot
        print(pt.split("/")[-1], tot, flush=True)
    json.dump(res, open("thresholds.json", "w"), indent=1)
