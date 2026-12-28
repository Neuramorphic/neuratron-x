"""8-bit recurrent state on trained checkpoints (the paper's "8-bit recurrent state" section).

Per-token (true decode) quantized recurrent state on official fla GDN, GDN-2 and KDA checkpoints,
on long validation texts (16K tokens, models trained at T=1024). The layer code is unchanged;
its chunk kernel is replaced by a token-by-token loop over the layer's own fused_recurrent kernel,
and between tokens the state S is stored in the chosen format and read back.
Quantization is always along the value dimension, one absmax scale per key-row (GDN/KDA keep
the state as (B,H,V,K), GDN-2 as (B,H,K,V); we transpose so both are handled the same way).

Reports loss per position bucket (0-1K, 1-4K, 4-16K) and top-1 agreement with the fp32 state.
usage: quant_long.py <ckpt.pt> [...]   env: DATA, OUT, L (16384), N (4)
"""
import sys, os, json, math, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from model_fla import LM
import fla.layers.gdn2 as LG2, fla.layers.kda as LK, fla.layers.gated_deltanet as LG
from fla.ops.gdn2 import chunk_gdn2, fused_recurrent_gdn2
from fla.ops.kda import chunk_kda, fused_recurrent_kda
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

_HAD = {}
def hadamard(n, dev):
    if (n, dev) not in _HAD:
        Hm = torch.ones(1, 1)
        while Hm.shape[0] < n:
            Hm = torch.cat((torch.cat((Hm, Hm), 1), torch.cat((Hm, -Hm), 1)), 0)
        _HAD[(n, dev)] = (Hm / math.sqrt(n)).to(dev)
    return _HAD[(n, dev)]

FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])  # e2m1 magnitudes (NVFP4 element)


def quant(S, fmt):
    """fmt = base[-had][-bN][-sr]; base in fp32|bf16|fp8|intN|fp4."""
    if fmt == "fp32":
        return S
    if fmt == "bf16":
        return S.bfloat16().float()
    parts = fmt.split("-"); base = parts[0]; opts = parts[1:]
    had = "had" in opts; sr = "sr" in opts
    blk = next((int(o[1:]) for o in opts if o.startswith("b")), None)
    X = S @ hadamard(S.shape[-1], S.device) if had else S
    shp = X.shape
    if blk:
        X = X.unflatten(-1, (-1, blk))
    amax = X.abs().amax(-1, keepdim=True).clamp_min(1e-12)          # per key-row (or per block)
    if base == "fp8":
        sc = amax / 448.0
        Y = (X / sc).to(torch.float8_e4m3fn).float() * sc
    elif base == "fp4":
        sc = amax / 6.0
        grid = FP4.to(X.device)
        z = (X / sc).abs()
        idx = (z[..., None] - grid).abs().argmin(-1)
        Y = torch.sign(X) * grid[idx] * sc
    else:
        qmax = 2 ** (int(base[3:]) - 1) - 1
        sc = amax / qmax
        z = X / sc
        z = torch.floor(z + torch.rand_like(z)) if sr else z.round()
        Y = z.clamp(-qmax, qmax) * sc
    Y = Y.reshape(shp)
    return Y @ hadamard(S.shape[-1], S.device).T if had else Y


CFG = {"fmt": None}
CHUNK_ONLY = {"safe_gate"}


def make(chunk, rec, v_first_default):
    def f(**kw):
        if CFG["fmt"] is None:
            return chunk(**kw)
        q = kw["q"]; T = q.shape[1]
        seq = {n: t for n, t in kw.items() if torch.is_tensor(t) and t.dim() >= 3 and t.shape[1] == T}
        rest = {n: t for n, t in kw.items() if n not in seq and n not in CHUNK_ONLY
                and n not in ("initial_state", "output_final_state")}
        vfirst = kw.get("state_v_first", v_first_default)
        S = kw.get("initial_state"); outs = []
        for t in range(T):
            o, S = rec(**{n: x[:, t:t + 1].contiguous() for n, x in seq.items()}, **rest,
                       initial_state=S, output_final_state=True)
            with torch.autocast("cuda", enabled=False):
                X = S.float().transpose(-1, -2) if vfirst else S.float()   # -> (B,H,K,V)
                X = quant(X, CFG["fmt"])
                S = (X.transpose(-1, -2) if vfirst else X).contiguous()
            outs.append(o)
        return torch.cat(outs, 1), None
    return f


LG2.chunk_gdn2 = make(chunk_gdn2, fused_recurrent_gdn2, False)
LK.chunk_kda = make(chunk_kda, fused_recurrent_kda, False)
LG.chunk_gated_delta_rule = make(chunk_gated_delta_rule, fused_recurrent_gated_delta_rule, False)

data = os.environ.get("DATA", "/data")
va = np.memmap(os.path.join(data, "val.bin"), dtype=np.uint16, mode="r")
L = int(os.environ.get("L", "16384")); N = int(os.environ.get("N", "4"))
ix = np.random.default_rng(7).integers(0, len(va) - L - 1, N)
X = torch.from_numpy(np.stack([va[i:i + L + 1].astype(np.int64) for i in ix])).cuda()
BUCKETS = [(0, 1024), (1024, 4096), (4096, L)]
FMTS = os.environ["FMTS"].split(",") if os.environ.get("FMTS") else ["fp32", "bf16", "int8", "int8-had", "int6", "int6-had", "int4-had", "int4-had-sr"]


@torch.no_grad()
def run(m):
    with torch.autocast("cuda", torch.bfloat16):
        logits = m(X[:, :-1]).float()
    lo = F.cross_entropy(logits.flatten(0, 1), X[:, 1:].flatten(), reduction="none").view(N, L)
    return lo, logits.argmax(-1)


out = {}
for pt in sys.argv[1:]:
    tag = os.path.basename(pt)[:-3]; kind = tag.split("-d768")[0]
    m = LM(50304, d=768, L=12, H=12, kind=kind).cuda().eval()
    m.load_state_dict(torch.load(pt, map_location="cuda"))
    out[tag] = {}
    CFG["fmt"] = None; t0 = time.time()
    lo_c, arg_ref = run(m)                      # chunk kernel, fp32 state (reference for agreement)
    out[tag]["chunk"] = {f"{a}-{b}": lo_c[:, a:b].mean().item() for a, b in BUCKETS}
    print(f"{tag:30s} chunk      " + "  ".join(f"{k} {math.exp(v):7.2f}" for k, v in out[tag]["chunk"].items())
          + f"  ({time.time()-t0:.0f}s)", flush=True)
    base = None
    for fmt in FMTS:
        CFG["fmt"] = fmt; t0 = time.time()
        lo, arg = run(m)
        r = {f"{a}-{b}": lo[:, a:b].mean().item() for a, b in BUCKETS}
        r["agree_top1"] = (arg == arg_ref).float().mean().item()
        out[tag][fmt] = r
        if fmt == "fp32":
            base = r
        d = "  ".join(f"{k} {math.exp(r[k]):7.2f} ({100*(math.exp(r[k]-base[k])-1):+6.2f}%)" for k in r if k != "agree_top1")
        print(f"{tag:30s} {fmt:10s} {d}  top1 {r['agree_top1']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        json.dump(out, open(os.environ.get("OUT", "quant_long.json"), "w"), indent=1)
    del m; torch.cuda.empty_cache()
CFG["fmt"] = None
