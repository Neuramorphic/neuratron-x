"""NeuraTron X models: official flash-linear-attention layers inside one shared block.

Kinds
  fla_kda       Kimi Delta Attention (fla.layers.KimiDeltaAttention), floating-point gates
  fla_gdn       Gated DeltaNet       (fla.layers.GatedDeltaNet), reference
  fla_gdn2      Gated DeltaNet-2     (fla.layers.GatedDeltaNet2), reference
  fla_kda_ig*   KDA with integer gates (this paper):
                  igA   forget gate on the shift-and-add ladder, plain straight-through estimator
                  igB   igA + write strength beta on the 1/16 grid
                  igBc  igB with the clipped straight-through estimator (the main model)
                  igBr  igB, snapping blended in over the first 100M tokens
                  igN   control: gate computed outside the kernel, no snapping
  fla_gdn2_igA/igB/igBc  the same gates on Gated DeltaNet-2 (igBc: clipped STE)

The layer code is fla's, unchanged; the integer gates replace only the gate values the layer
passes to its chunk kernel (see make_intgate).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class OfficialMixer(nn.Module):
    """Official flash-linear-attention layer, used unchanged inside our block."""
    KW = dict(num_heads=6, head_dim=128, expand_v=1)
    CFG = {
        "fla_gdn": ("GatedDeltaNet", dict(num_heads=6, head_dim=128, expand_v=2)),
        "fla_gdn2": ("GatedDeltaNet2", KW),
        "fla_kda": ("KimiDeltaAttention", KW),
        "fla_gdn2_igA": ("IntGate:GatedDeltaNet2:A", KW),
        "fla_gdn2_igB": ("IntGate:GatedDeltaNet2:B", KW),
        "fla_gdn2_igBc": ("IntGate:GatedDeltaNet2:Bc", KW),
        "fla_kda_igA": ("IntGate:KimiDeltaAttention:A", KW),
        "fla_kda_igB": ("IntGate:KimiDeltaAttention:B", KW),
        "fla_kda_igN": ("IntGate:KimiDeltaAttention:N", KW),
        "fla_kda_igBc": ("IntGate:KimiDeltaAttention:Bc", KW),
        "fla_kda_igBr": ("IntGate:KimiDeltaAttention:Br", KW),
    }

    def __init__(self, d, kind, layer_idx):
        super().__init__()
        import fla.layers as FL
        name, kw = self.CFG[kind]
        kw = dict(kw, num_heads=d // kw["head_dim"])  # heads of 128 channels; d=768 gives 6
        if name.startswith("IntGate:"):
            _, base, arm = name.split(":")
            self.layer = make_intgate(base, arm, hidden_size=d, layer_idx=layer_idx, **kw)
        else:
            self.layer = getattr(FL, name)(hidden_size=d, layer_idx=layer_idx, **kw)

    def forward(self, x):
        out = self.layer(x)
        return out[0] if isinstance(out, tuple) else out


# ---- integer gates ------------------------------------------------------------------------
# Forget gate alpha = exp(g) is snapped (in log space, straight-through) to the nearest value of the
# shift-only ladder {2^-j, j=1..8} U {1 - 2^-k, k=2..16}: x*2^-j and x - (x>>k) need no multiplier.
# Arm B also snaps the write strength (KDA beta; GDN-2 b, w) to multiples of 1/16.
_LADDER = {}
def _ladder_log(dev):
    if dev not in _LADDER:
        v = [2.0 ** -j for j in range(8, 0, -1)] + [1 - 2.0 ** -k for k in range(2, 17)]
        _LADDER[dev] = torch.tensor(v, dtype=torch.float32, device=dev).log()
    return _LADDER[dev]

def snap_logdecay(g, clip=False, mix=1.0):
    """g = log alpha (<0), any shape. Nearest ladder point in log space, straight-through.
    clip: pass gradient only inside the ladder range. mix<1: output mix*snap + (1-mix)*g (gradual snapping)."""
    lad = _ladder_log(g.device)
    gf = g.float()
    mid = (lad[1:] + lad[:-1]) / 2
    q = lad[torch.bucketize(gf.clamp(lad[0], lad[-1]).contiguous(), mid)]
    base = gf.clamp(lad[0], lad[-1]) if clip else gf
    out = base + (q - base).detach()
    if mix < 1.0:
        out = mix * out + (1 - mix) * gf
    return out.to(g.dtype)

_RAMP = {"calls": 0}   # training forward calls of all IntGate layers (12 per step)
RAMP_STEPS = 6102      # 100M tokens at bs16 x T1024

def snap16(x):
    xf = x.float()
    return (xf + ((xf * 16).round() / 16 - xf).detach()).to(x.dtype)


def make_intgate(base, arm, **kw):
    import fla.layers as FL
    Base = getattr(FL, base)
    if base == "GatedDeltaNet2":
        import fla.layers.gdn2 as M
        fname = "chunk_gdn2"
        def wrap(fn):
            def f(**a):
                a["g"] = snap_logdecay(a["g"], clip=(arm == "Bc"))
                if arm in ("B", "Bc"):
                    a["b"], a["w"] = snap16(a["b"]), snap16(a["w"])
                return fn(**a)
            return f
    else:  # KimiDeltaAttention: compute the (default, no lower_bound) gate outside the kernel
        import fla.layers.kda as M
        fname = "chunk_kda"
        def wrap(fn):
            def f(**a):
                assert a.get("lower_bound") is None and not a.get("safe_gate")
                g, A, dt = a["g"], a.pop("A_log"), a.pop("dt_bias")
                g = -A.float().exp().unsqueeze(-1) * F.softplus(g.float() + dt.float().view(g.shape[-2:]))
                if arm == "N":
                    a["g"] = g
                elif arm == "Br":
                    if torch.is_grad_enabled(): _RAMP["calls"] += 1
                    mix = min(1.0, _RAMP["calls"] / 12 / RAMP_STEPS)
                    a["g"] = snap_logdecay(g, mix=mix)
                else:
                    a["g"] = snap_logdecay(g, clip=(arm == "Bc"))
                a["use_gate_in_kernel"] = False
                beta = a["beta"].float().sigmoid()
                if arm == "Br":
                    a["beta"] = mix * snap16(beta) + (1 - mix) * beta
                else:
                    a["beta"] = snap16(beta) if arm in ("B", "Bc") else beta
                a["use_beta_sigmoid_in_kernel"] = False
                return fn(**a)
            return f

    class IntGate(Base):
        def forward(self, *x, **k):
            old = getattr(M, fname)
            setattr(M, fname, wrap(old))
            try:
                return super().forward(*x, **k)
            finally:
                setattr(M, fname, old)
    return IntGate(**kw)


# ---- block and model ----------------------------------------------------------------------
def _mixer_params(d, H):
    """Parameter count every block is matched to (it sets the MLP width).

    The training runs got this number by building an earlier in-house mixer, which also draws
    from the random-number generator. The same modules are built here in the same order, so a
    given seed still gives exactly the initial weights of the runs in the paper."""
    dh = d // H
    mods = [nn.Linear(d, 3 * d, bias=False),                        # q, k, v projection
            nn.Conv1d(3 * d, 3 * d, 4, groups=3 * d, padding=3),    # short convolution
            nn.Linear(d, 4 * H),                                    # per-head scalars
            nn.Linear(d, d, bias=False),                            # output gate
            nn.Linear(d, d, bias=False)]                            # output projection
    torch.rand(H)                                                   # time-step initialization
    n = sum(p.numel() for m in mods for p in m.parameters())
    return n + dh + 2 * H + H * (dh // 2)   # + output norm, A_log, dt_bias, frequencies


class Block(nn.Module):
    def __init__(self, d, H, kind, layer_idx=0, mlp_round=1):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.mix = OfficialMixer(d, kind, layer_idx)
        # same total size per block for every kind: shrink/grow the MLP to match
        target = _mixer_params(d, H) + 3 * d * int(8 / 3 * d)
        mine = sum(p.numel() for p in self.mix.parameters())
        hid = int((target - mine) / (3 * d * d) * d)
        if mlp_round > 1:  # GEMM-friendly width, used at 1B (128); 1 = the exact 131M size
            hid = mlp_round * round(hid / mlp_round)
        self.up = nn.Linear(d, 2 * hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        a, b = self.up(self.n2(x)).chunk(2, -1)
        return x + self.down(F.silu(a) * b)


class LM(nn.Module):
    def __init__(self, vocab, d=768, L=12, H=12, kind="fla_kda_igBc", mlp_round=1):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, H, kind, i, mlp_round) for i in range(L))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward(self, idx):
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))
