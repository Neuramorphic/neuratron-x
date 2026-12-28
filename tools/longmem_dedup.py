import json, numpy as np
j = json.load(open("results/longmem/longmem.json"))
F = np.array([j[f"fla_kda-d768L12-lr0.001-s{s}"]["A"] for s in range(3)])      # seeds x 64 docs x 5 buckets
I = np.array([j[f"fla_kda_igBc-d768L12-lr0.001-s{s}"]["A"] for s in range(3)])
B = ["0-1K", "1-2K", "2-4K", "4-8K", "8-16K"]
def report(keep, name):
    f, i = F[:, keep].mean(0), I[:, keep].mean(0)            # docs x buckets (mean over seeds)
    rng = np.random.default_rng(0); n = len(keep)
    print(f"== {name}: {n} documents")
    for b in range(5):
        gap = 100 * (np.exp(i[:, b].mean() - f[:, b].mean()) - 1)
        bs = []
        for _ in range(10000):
            r = rng.integers(0, n, n); bs.append(100 * (np.exp(i[r, b].mean() - f[r, b].mean()) - 1))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ps = [round(100 * (np.exp(I[s, keep, b].mean() - F[s, keep, b].mean()) - 1), 2) for s in range(3)]
        print(f"{B[b]:6s} gap {gap:+.2f}  [{lo:+.2f}, {hi:+.2f}]  per seed {ps}")
allk = list(range(64))
report(allk, "all (as published)")
report([k for k in allk if k not in (3, 8, 51)], "without the 3 exact copies (docs 3, 8, 51)")
report([k for k in allk if k not in (3, 8, 38, 51)], "also without doc 38 (same URL, different text)")
