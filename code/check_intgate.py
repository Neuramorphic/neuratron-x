"""Checks for the integer-gate variants:
1) with snapping disabled, IntGate == official layer (same weights) -> validates the KDA gate moved outside the kernel;
2) with snapping on, the decays the kernel receives lie on the shift-only ladder and b/w/beta on the 1/16 grid;
3) fwd+bwd works, params equal the official model, causality holds."""
import sys, os, torch
sys.path.insert(0, os.path.dirname(__file__))
import model_fla as MF
from model_fla import LM

torch.manual_seed(0)
x = torch.randint(0, 50304, (2, 256), device="cuda")
for base, kinds in [("fla_gdn2", ("fla_gdn2_igA", "fla_gdn2_igB")), ("fla_kda", ("fla_kda_igA", "fla_kda_igB"))]:
    ref = LM(50304, d=768, L=2, H=12, kind=base).cuda().eval()
    for kind in kinds:
        m = LM(50304, d=768, L=2, H=12, kind=kind).cuda().eval()
        print(kind, "load", m.load_state_dict(ref.state_dict()), "params",
              sum(p.numel() for p in m.parameters()), sum(p.numel() for p in ref.parameters()))
        s1, s2 = MF.snap_logdecay, MF.snap16
        MF.snap_logdecay = MF.snap16 = lambda t, **k: t           # snapping off
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            d = (m(x).float() - ref(x).float()).abs().max().item()
        MF.snap_logdecay, MF.snap16 = s1, s2
        seen = {}
        lad = MF._ladder_log(torch.device("cuda"))
        def spy(t, f=s1, **k):
            o = f(t, **k); seen["g"] = o.detach(); return o
        def spy16(t, f=s2):
            o = f(t); seen["b"] = o.detach(); return o
        MF.snap_logdecay, MF.snap16 = spy, spy16
        with torch.autocast("cuda", torch.bfloat16):
            out = m(x); out.float().pow(2).mean().backward()
        MF.snap_logdecay, MF.snap16 = s1, s2
        on_lad = (seen["g"].float().unsqueeze(-1) - lad).abs().min(-1).values.max().item()
        grid = ((seen["b"].float() * 16 - (seen["b"].float() * 16).round()).abs().max().item()) if "b" in seen else None
        gn = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            x2 = x.clone(); x2[:, 200:] = 7
            c = (m(x).float()[:, :200] - m(x2).float()[:, :200]).abs().max().item()
        print(f"{kind}: no-snap diff {d:.2e} | ladder dist {on_lad:.1e} | grid16 dist {grid} | grad sum {gn:.3g} | causal {c:.1e}")
