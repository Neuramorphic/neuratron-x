"""Long-context cost of the integer gates (notes/longmem-2b-prereg.md).

usage: eval_longmem.py prep <datadir>            builds longdocs.npy (A) and valwin.npy (B)
       eval_longmem.py run <datadir> <out.json> <ckpt.pt> [...]
Per checkpoint: mean loss per window and position bucket for A and B (raw, so the bootstrap is done offline),
and gate statistics on the first 8 long documents."""
import re, os, sys, json, math, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))

W = 16385                     # tokens per window (16,384 inputs + 1 target)
NWIN = 64
BUCKETS = [(0, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, 16384)]
# defaults = the 131M test; the 1B test sets LM_BASE=.../sample/100BT/ LM_LONG=013_00001.parquet,013_00002.parquet LM_VAL=013_00000.parquet
BASE = os.environ.get("LM_BASE", "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/")
LONG = os.environ.get("LM_LONG", "004_00000.parquet,005_00000.parquet").split(",")
VALF = os.environ.get("LM_VAL", "000_00000.parquet")


def prep(dd):
    import pyarrow.parquet as pq, tiktoken
    enc = tiktoken.get_encoding("gpt2"); EOT = enc.eot_token
    os.makedirs(dd, exist_ok=True)
    def shard(name):
        p = os.path.join(dd, name)
        if not os.path.exists(p):
            assert os.system(f"curl -sfL -o {p} {BASE}{name}") == 0, name
        return pq.read_table(p, columns=["text"]).column("text").to_pylist()
    # A: first 64 documents of shard 004 (then 005) with >= W tokens, in file order
    docs, src = [], []
    for name in LONG:
        for i, t in enumerate(shard(name)):
            if len(t) < 30000:          # far below W tokens at any plausible chars/token; skip cheaply
                continue
            ids = enc.encode_ordinary(t)
            if len(ids) >= W:
                docs.append(np.array(ids[:W], dtype=np.uint16)); src.append([name, i, len(ids)])
                if len(docs) == NWIN: break
        if len(docs) == NWIN: break
    assert len(docs) == NWIN, len(docs)
    np.save(os.path.join(dd, "longdocs.npy"), np.stack(docs))
    json.dump(src, open(os.path.join(dd, "longdocs_src.json"), "w"))
    # B: first 2,000,000 tokens of shard 000, as prep_data.py builds val.bin; first 64 non-overlapping windows
    val, n = [], 0
    for t in shard(VALF):
        a = np.array(enc.encode_ordinary(t) + [EOT], dtype=np.uint16); val.append(a); n += len(a)
        if n >= 2_000_000: break
    val = np.concatenate(val)[:2_000_000]
    np.save(os.path.join(dd, "valwin.npy"), np.stack([val[i * W:(i + 1) * W] for i in range(NWIN)]))
    print("prep done:", len(docs), "long docs, lengths", [s[2] for s in src][:8], "...", flush=True)


# ---- gate statistics -------------------------------------------------------------------------
import model_fla as MF
LAD = None
STATS = {}


def _acc(layer, g_pre, g_post=None):
    """g_pre: log decay before rounding (float model: the decay itself). Counts on the GPU."""
    lad = LAD
    mid = (lad[1:] + lad[:-1]) / 2
    gp = g_pre.float()
    gq = g_post.float() if g_post is not None else gp
    rung = torch.bucketize(gq.clamp(lad[0], lad[-1]).contiguous(), mid)
    s = STATS.setdefault(layer, {"n": 0, "rung": torch.zeros(len(lad), dtype=torch.float64, device=gp.device),
                                 "pre_above_top": 0, "pre_below_bottom": 0})
    s["n"] += gp.numel()
    s["rung"] += torch.bincount(rung.flatten(), minlength=len(lad)).double()
    s["pre_above_top"] += (gp > lad[-1]).sum().item()
    s["pre_below_bottom"] += (gp < lad[0]).sum().item()
    if g_post is not None:   # integer model: every decay reaching the kernel must be a ladder value (log <= 0)
        s["ladder_dist"] = max(s.get("ladder_dist", 0.0), (gq.flatten()[:, None] - lad).abs().min(-1).values.max().item()
                               if gq.numel() <= 2**22 else max((c[:, None] - lad).abs().min(-1).values.max().item()
                                                               for c in gq.flatten().split(2**22)))
        s["post_max"] = max(s.get("post_max", -1e9), gq.max().item())


BW = {}


def _accbw(name, pre, post=None):
    """Write-side gates (KDA beta, GDN-2 b and w) as they reach the kernel. post: after rounding (integer models)."""
    x = (post if post is not None else pre).float()
    s = BW.setdefault(name, {"n": 0, "min_pre": 1e9, "max_pre": -1e9, "min": 1e9, "max": -1e9, "grid_dist": 0.0,
                             "hist16": torch.zeros(17, dtype=torch.float64, device=x.device)})
    s["n"] += x.numel()
    s["min_pre"] = min(s["min_pre"], pre.float().min().item()); s["max_pre"] = max(s["max_pre"], pre.float().max().item())
    s["min"] = min(s["min"], x.min().item()); s["max"] = max(s["max"], x.max().item())
    s["grid_dist"] = max(s["grid_dist"], (x * 16 - (x * 16).round()).abs().max().item())
    s["hist16"] += torch.bincount((x * 16).round().clamp(0, 16).long().flatten(), minlength=17).double()


class Spy:
    """Records gate statistics for one forward pass; layer index = call order mod 12."""
    def __init__(self, kind):
        self.kind, self.calls, self.on = kind, 0, False

    def __enter__(self):
        self.on = True; self.calls = 0
        if "_ig" in self.kind:
            self.orig = MF.snap_logdecay
            def spy(g, **k):
                o = self.orig(g, **k); _acc(self.calls % 12, g, o); self.calls += 1; return o
            MF.snap_logdecay = spy
            self.orig16 = MF.snap16
            names = ["b", "w"] if "gdn2" in self.kind else ["beta"]
            self.n16 = 0
            def spy16(t):
                o = self.orig16(t); _accbw(names[self.n16 % len(names)], t, o); self.n16 += 1; return o
            MF.snap16 = spy16
        else:
            if "gdn2" in self.kind:
                import fla.layers.gdn2 as M; name = "chunk_gdn2"
            else:
                import fla.layers.kda as M; name = "chunk_kda"
            self.M, self.name, self.orig = M, name, getattr(M, name)
            def spy(**a):
                g = a["g"]
                if a.get("use_gate_in_kernel"):
                    assert a.get("lower_bound") is None
                    A, dt = a["A_log"], a["dt_bias"]
                    g = -A.float().exp().unsqueeze(-1) * F.softplus(g.float() + dt.float().view(g.shape[-2:]))
                _acc(self.calls % 12, g); self.calls += 1
                if "gdn2" in self.kind:
                    _accbw("b", a["b"]); _accbw("w", a["w"])
                else:
                    be = a["beta"].float().sigmoid() if a.get("use_beta_sigmoid_in_kernel") else a["beta"]
                    _accbw("beta", be)
                return self.orig(**a)
            setattr(M, name, spy)
        return self

    def __exit__(self, *e):
        if "_ig" in self.kind:
            MF.snap_logdecay = self.orig; MF.snap16 = self.orig16
        else:
            setattr(self.M, self.name, self.orig)



def shape_of(tag):
    """d and L from a run tag such as fla_kda_igBc-d2048L16-lr0.0004-s0; H from env NH (12 for the 131M runs)."""
    d, nl = re.search(r"-d(\d+)L(\d+)-", tag).groups()
    return int(d), int(nl), int(os.environ.get("NH", "12"))

def bucket_losses(m, x):
    """x: (W,) int64 on GPU -> list of mean loss per bucket."""
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        h = m(x[None, :-1])[0]
    lo = torch.empty(W - 1, device=x.device)
    for i in range(0, W - 1, 2048):           # chunked cross-entropy to keep memory low
        lo[i:i + 2048] = F.cross_entropy(h[i:i + 2048].float(), x[1 + i:1 + i + 2048], reduction="none")
    return [lo[a:b].mean().item() for a, b in BUCKETS]


def run(dd, out, ckpts):
    global LAD
    from model_fla import LM
    A = torch.from_numpy(np.load(os.path.join(dd, "longdocs.npy")).astype(np.int64)).cuda()
    B = torch.from_numpy(np.load(os.path.join(dd, "valwin.npy")).astype(np.int64)).cuda()
    LAD = MF._ladder_log(torch.device("cuda"))
    res = json.load(open(out)) if os.path.exists(out) else {}
    for pt in ckpts:
        tag = os.path.basename(pt)[:-3]; kind = tag.split("-")[0]
        if tag in res: continue
        t0 = time.time()
        d_, l_, h_ = shape_of(tag)
        m = LM(50304, d=d_, L=l_, H=h_, kind=kind, mlp_round=int(os.environ.get("MLP_ROUND", "1"))).cuda().eval()
        m.load_state_dict(torch.load(pt, map_location="cuda"))
        r = {"A": [bucket_losses(m, A[i]) for i in range(NWIN)],
             "B": [bucket_losses(m, B[i]) for i in range(NWIN)]}
        STATS.clear(); BW.clear()
        with Spy(kind) as sp:
            for i in range(8):
                bucket_losses(m, A[i])
        assert sp.calls == 12 * 8, sp.calls
        lad = LAD.exp().tolist()
        r["gates"] = {str(l): {"n": s["n"], "rung_share": (s["rung"] / s["n"]).tolist(),
                               "pre_above_top": s["pre_above_top"] / s["n"],
                               "pre_below_bottom": s["pre_below_bottom"] / s["n"],
                               "ladder_dist": s.get("ladder_dist"), "post_max": s.get("post_max")} for l, s in sorted(STATS.items())}
        r["ladder"] = lad
        r["write_gates"] = {k: {**{kk: vv for kk, vv in v.items() if kk != "hist16"},
                                "hist16_share": (v["hist16"] / v["n"]).tolist()} for k, v in BW.items()}
        res[tag] = r
        json.dump(res, open(out, "w"))
        mA = np.mean(r["A"], 0); mB = np.mean(r["B"], 0)
        tot = sum(s["n"] for s in STATS.values())
        print(f"{tag}: A {np.round(mA, 4).tolist()}  B {np.round(mB, 4).tolist()}  "
              f"top-rung {sum(s['rung'][-1].item() for s in STATS.values()) / tot:.4f}  "
              f"pre>top {sum(s['pre_above_top'] for s in STATS.values()) / tot:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        del m; torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(sys.argv[2])
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4:])
