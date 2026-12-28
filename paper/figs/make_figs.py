"""Rebuild every figure and number of the paper from the raw run files.

usage: python3 paper/figs/make_figs.py        (from the repository root)
Writes paper/figs/fig*.pdf and paper/figs/numbers.json. Needs matplotlib only.
"""
import json, math, os, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "paper", "figs")
J = lambda p: json.load(open(os.path.join(ROOT, p)))

# Colours (validated categorical slots, fixed order): ours = slot 1, float baseline = slot 2.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "lines.solid_capstyle": "round",
})
W = 6.5  # text width of the paper, inches

gap = lambda a, b: (math.exp(a - b) - 1) * 100  # perplexity gap of loss a over loss b, in %
log = lambda p: J(p)["log"]
numbers = {}

# ---------------------------------------------------------------- 2B-token runs, 3 seeds
HOST = {0: "x1", 1: "x2", 2: "x3"}
R2 = "results/2b/{k}-d768L12-lr0.001-s{s}.json"
Q2 = "results/2b/quant_{k}-d768L12-lr0.001-s{s}.json"
runs = {s: {k: log(R2.format(h=HOST[s], k=k, s=s)) for k in ("fla_kda", "fla_kda_igBc")} for s in HOST}
for s, r in runs.items():
    assert len(r["fla_kda"]) == len(r["fla_kda_igBc"]) == 10 and r["fla_kda"][-1]["tokens"] == r["fla_kda_igBc"][-1]["tokens"]
final = {s: {"float": r["fla_kda"][-1]["val"], "int": r["fla_kda_igBc"][-1]["val"]} for s, r in runs.items()}
seedgap = {s: gap(v["int"], v["float"]) for s, v in final.items()}
mean_f = sum(v["float"] for v in final.values()) / 3
mean_i = sum(v["int"] for v in final.values()) / 3
numbers["2B"] = {
    "tokens": runs[0]["fla_kda"][-1]["tokens"], "params": J(R2.format(h="x1", k="fla_kda", s=0))["params"],
    "per_seed": {s: {"ppl_float": math.exp(v["float"]), "ppl_int": math.exp(v["int"]), "gap_pct": seedgap[s]} for s, v in final.items()},
    "mean_gap_pct": gap(mean_i, mean_f), "worst_gap_pct": max(seedgap.values()),
}
BUCKETS = ("0-1024", "1024-4096", "4096-16384")
quant = {}
for s in HOST:
    for k in ("fla_kda", "fla_kda_igBc"):
        r = list(J(Q2.format(h=HOST[s], k=k, s=s)).values())[0]
        quant[(s, k)] = {b: gap(r["int8-had"][b], r["fp32"][b]) for b in BUCKETS}
numbers["int8_state"] = {f"s{s}_{k}": v for (s, k), v in quant.items()}
numbers["int8_state_worst_igBc"] = max(v for (s, k), d in quant.items() if k == "fla_kda_igBc" for v in d.values())

# Fig 2: training curves and gap during training
fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.35), gridspec_kw={"wspace": 0.32})
for s, r in runs.items():
    for k, c in (("fla_kda", ORANGE), ("fla_kda_igBc", BLUE)):
        x = [p["tokens"] / 1e9 for p in r[k]]
        a.plot(x, [math.exp(p["val"]) for p in r[k]], color=c, lw=1.3, alpha=0.9)
a.set_yscale("log"); a.set_yticks([28, 32, 36, 40, 45, 50]); a.set_yticklabels(["28", "32", "36", "40", "45", "50"])
a.minorticks_off(); a.set_xlim(0, 2.05)
a.set_xlabel("Training tokens (billions)"); a.set_ylabel("Validation perplexity")
a.text(1.02, 44.0, "float gates", color=ORANGE, fontsize=8); a.text(1.02, 41.6, "integer gates (ours)", color=BLUE, fontsize=8)
a.set_title("a   Three seeds each, curves overlap", loc="left", fontweight="bold")
marks = {0: "o", 1: "s", 2: "^"}
for s, r in runs.items():
    x = [p["tokens"] / 1e9 for p in r["fla_kda"]]
    y = [gap(q["val"], p["val"]) for p, q in zip(r["fla_kda"], r["fla_kda_igBc"])]
    b.plot(x, y, color=BLUE, lw=1.0, marker=marks[s], ms=4, mfc="white", mew=1.0, label=f"seed {s}")
b.axhline(0, color=INK2, lw=0.8)
b.axhline(1.0, color=INK2, lw=0.8, ls=(0, (4, 3)))
b.text(0.06, 1.04, "pre-registered limit for the mean (+1.0%)", color=INK2, fontsize=7.2, va="bottom")
b.set_ylim(-0.9, 1.3); b.set_xlim(0, 2.05)
b.set_xlabel("Training tokens (billions)"); b.set_ylabel("Perplexity gap, integer vs float (%)")
b.legend(loc="lower right", ncol=3, handlelength=1.6, columnspacing=1.0, borderaxespad=0.1)
b.set_title("b   Gap at each evaluation (above 0 = worse)", loc="left", fontweight="bold")
fig.savefig(os.path.join(OUT, "fig2_training.pdf")); plt.close(fig)

# Fig 4: cost of an 8-bit recurrent state, by position in the document
fig, ax = plt.subplots(figsize=(W * 0.52, 2.2))
xs = range(len(BUCKETS))
for j, (k, c, lab) in enumerate((("fla_kda", ORANGE, "float gates"), ("fla_kda_igBc", BLUE, "integer gates (ours)"))):
    for s in HOST:
        ax.plot([x + (j - 0.5) * 0.28 + (s - 1) * 0.06 for x in xs], [quant[(s, k)][bk] for bk in BUCKETS],
                ls="none", marker=marks[s], ms=4.2, mfc="white" if j == 0 else c, mec=c, mew=1.0)
    ax.plot([], [], ls="none", marker="o", ms=4.2, mfc="white" if j == 0 else c, mec=c, label=lab)
ax.axhline(0, color=INK2, lw=0.8); ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.text(2.42, 0.52, "pre-registered limit (+0.5%)", color=INK2, fontsize=7.2, va="bottom", ha="right")
ax.set_xticks(list(xs)); ax.set_xticklabels(["tokens 0–1K", "1K–4K", "4K–16K"]); ax.grid(axis="x", visible=False)
ax.set_ylim(-0.1, 0.82); ax.set_ylabel("Perplexity cost of int8 state (%)")
ax.legend(loc="upper left", handletextpad=0.3, bbox_to_anchor=(0.0, 1.02))
fig.savefig(os.path.join(OUT, "fig4_int8_state.pdf")); plt.close(fig)

# ---------------------------------------------------------------- ablation: how the gate is trained
ABL = {
    "float": ["results/500m/fla_kda-d768L12-lr0.001-s0.json"],
    "plain": ["results/ablation/fla_kda_igA-d768L12-lr0.001-s0.json",
              "results/ablation/fla_kda_igA-d768L12-lr0.001-s1.json",
              "results/ablation/fla_kda_igB-d768L12-lr0.001-s0.json",
              "results/ablation/fla_kda_igB-d768L12-lr0.001-s1.json",
              "results/ablation/fla_kda_igB-d768L12-lr0.001-s2.json"],
    "control": ["results/ablation/fla_kda_igN-d768L12-lr0.001-s0.json"],
    "gradual": ["results/ablation/fla_kda_igBr-d768L12-lr0.001-s0.json"],
    "clipped": ["results/ablation/fla_kda_igBc-d768L12-lr0.001-s0.json"],
}
for p in ABL["float"]:
    assert J(p)["params"] == J(ABL["clipped"][0])["params"], "baseline must be the same model size"
at = lambda L, t: next(p["val"] for p in L if abs(p["tokens"] - t) < 1e6)
base200 = at(log(ABL["float"][0]), 199999488)
numbers["ablation_200M"] = {k: {"val": at(log(ABL[k][0]), 199999488), "gap_pct": gap(at(log(ABL[k][0]), 199999488), base200)}
                            for k in ("float", "control", "gradual", "clipped")}
numbers["plain_ste_final_val"] = [log(p)[-1]["val"] for p in ABL["plain"]]

fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.35), gridspec_kw={"wspace": 0.62, "width_ratios": [1.25, 1]})
style = {"clipped": (BLUE, "clipped STE (ours)"), "float": (ORANGE, "float gates"), "control": (AQUA, "control: same code, no rounding"),
         "gradual": (YELLOW, "gradual rounding"), "plain": (MAGENTA, "plain STE, 5 runs")}
for k in ("plain", "gradual", "control", "float", "clipped"):
    c, lab = style[k]
    for p in ABL[k]:
        L = log(p)
        a.plot([q["tokens"] / 1e6 for q in L], [q["val"] for q in L], color=c, lw=1.2, alpha=0.95 if k != "plain" else 0.8)
a.text(215, 5.75, "plain STE: 5 of 5 runs diverge", color=MAGENTA, fontsize=7.6)
a.text(215, 4.3, "all four others train normally", color=INK2, fontsize=7.6)
a.set_xlim(0, 510); a.set_ylim(3.3, 8.2)
a.set_xlabel("Training tokens (millions)"); a.set_ylabel("Validation loss (nats)")
a.set_title("a   Training the gates with a plain STE fails", loc="left", fontweight="bold")
order = ["float", "control", "clipped", "gradual"]
for i, k in enumerate(order):
    c, lab = style[k]
    g = numbers["ablation_200M"][k]["gap_pct"]
    b.plot([g], [i], marker="o", ms=6, color=c)
    b.text(g + 0.12, i, f"{g:+.1f}%" if k != "float" else "reference", va="center", fontsize=7.6, color=INK)
b.set_yticks(range(len(order))); b.set_yticklabels([style[k][1].replace(" (ours)", "\n(ours)").replace(": ", ":\n") for k in order], fontsize=7.4)
b.invert_yaxis(); b.axvline(0, color=INK2, lw=0.8)
b.set_xlim(-0.4, 3.0); b.grid(axis="y", visible=False)
b.set_xlabel("Perplexity gap at 200M tokens (%)")
b.set_title("b   Fixes, one seed, 200M tokens", loc="left", fontweight="bold")
fig.savefig(os.path.join(OUT, "fig3_ablation.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Fig 1: the ladder of forget values
fig, ax = plt.subplots(figsize=(W, 1.15))
short = [2.0 ** -j for j in range(1, 9)]
long_ = [1 - 2.0 ** -k for k in range(2, 17)]
mem = lambda a: 1 / (1 - a)
ax.scatter([mem(a) for a in short], [0] * 8, s=22, color=YELLOW, zorder=3, edgecolor="white", linewidth=0.5)
ax.scatter([mem(a) for a in long_], [0] * 15, s=22, color=BLUE, zorder=3, edgecolor="white", linewidth=0.5)
ax.set_xscale("log", base=2); ax.set_xlim(0.9, 1.0e5); ax.set_ylim(-0.45, 1.25)
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.grid(axis="y", visible=False)
ax.set_xticks([1, 2, 4, 16, 64, 256, 1024, 4096, 16384, 65536]); ax.set_xticklabels(["1", "2", "4", "16", "64", "256", "1K", "4K", "16K", "64K"])
ax.set_xlabel(r"Memory length of the gate, $1/(1-\alpha)$ tokens (log scale)")
ax.text(1.0, 0.45, r"$\alpha=2^{-j}$, $j=1..8$" "\n" r"$\alpha x$ = one shift", color=INK, fontsize=7.6, va="bottom")
ax.text(40, 0.45, r"$\alpha=1-2^{-k}$, $k=2..16$:   $\alpha x = x - (x \gg k)$, one shift and one subtraction", color=INK, fontsize=7.6, va="bottom")
fig.savefig(os.path.join(OUT, "fig1_ladder.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: long contexts (notes/longmem-2b-prereg.md)
import numpy as np
LM_ = J("results/longmem/longmem.json")
LB = ["0–1K", "1K–2K", "2K–4K", "4K–8K", "8K–16K"]
def boot(set_):  # mean over seeds, paired bootstrap over sequences, 10,000 resamples
    F = np.array([LM_[f"fla_kda-d768L12-lr0.001-s{s}"][set_] for s in range(3)])
    I = np.array([LM_[f"fla_kda_igBc-d768L12-lr0.001-s{s}"][set_] for s in range(3)])
    f, i = F.mean(0), I.mean(0); n = f.shape[0]; rng = np.random.default_rng(0); out = []
    R = rng.integers(0, n, (10000, n))
    for b in range(f.shape[1]):
        g = 100 * (np.exp(i[:, b].mean() - f[:, b].mean()) - 1)
        bs = 100 * (np.exp(i[R, b].mean(1) - f[R, b].mean(1)) - 1)
        seeds = [100 * (math.exp(I[s, :, b].mean() - F[s, :, b].mean()) - 1) for s in range(3)]
        out.append({"gap_pct": g, "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])], "per_seed": seeds})
    return out
numbers["long"] = {"long_documents": boot("A"), "concatenated_windows": boot("B")}
fig, ax = plt.subplots(figsize=(W * 0.62, 2.3))
for j, (k, c, lab, fill) in enumerate((("long_documents", BLUE, "64 long documents", True),
                                       ("concatenated_windows", AQUA, "64 concatenated windows", False))):
    xs = [x + (j - 0.5) * 0.26 for x in range(5)]
    r = numbers["long"][k]
    for x, d in zip(xs, r):
        ax.plot([x, x], d["ci95"], color=c, lw=1.6, solid_capstyle="butt", alpha=0.85)
    ax.plot(xs, [d["gap_pct"] for d in r], ls="none", marker="o", ms=5.2, mfc=c if fill else "white", mec=c, mew=1.3, label=lab, zorder=3)
ax.axhline(0, color=INK2, lw=0.8)
ax.plot([3.6, 4.4], [0.5, 0.5], color=INK2, lw=0.9, ls=(0, (4, 3)))
ax.text(4.42, 0.5, "pre-registered\nthreshold", color=INK2, fontsize=7.0, va="center", ha="left")
ax.set_xticks(range(5)); ax.set_xticklabels(LB); ax.grid(axis="x", visible=False); ax.set_xlim(-0.5, 5.1)
ax.set_xlabel("Position in the 16K-token sequence"); ax.set_ylabel("Perplexity gap, integer vs float (%)")
ax.set_ylim(-0.75, 0.8)
ax.legend(loc="lower left", ncol=2, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.1)
fig.savefig(os.path.join(OUT, "fig5_long.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Fig 6: the same gates on Gated DeltaNet-2 (prereg 7)
G2F = "results/gdn2-2b/fla_gdn2-d768L12-lr0.001-s{s}.json"
G2I = "results/gdn2-2b/fla_gdn2_igBc-d768L12-lr0.001-s{s}.json"
G2Q = "results/gdn2-2b/quant_fla_gdn2_igBc-d768L12-lr0.001-s{s}.json"
if all(os.path.exists(os.path.join(ROOT, G2I.format(s=s))) for s in range(3)):
    g2 = {s: (log(G2F.format(s=s)), log(G2I.format(s=s))) for s in range(3)}
    for s, (f, i) in g2.items():
        assert len(f) == len(i) == 10 and f[-1]["tokens"] == i[-1]["tokens"], s
        assert J(G2F.format(s=s))["params"] == J(G2I.format(s=s))["params"]
    fin = {s: (f[-1]["val"], i[-1]["val"]) for s, (f, i) in g2.items()}
    numbers["gdn2_int"] = {
        "per_seed": {s: {"ppl_float": math.exp(a), "ppl_int": math.exp(b), "gap_pct": gap(b, a)} for s, (a, b) in fin.items()},
        "mean_gap_pct": gap(sum(b for a, b in fin.values()) / 3, sum(a for a, b in fin.values()) / 3),
        "worst_gap_pct": max(gap(b, a) for a, b in fin.values()),
        "gap_all_evals": {s: [gap(q["val"], p["val"]) for p, q in zip(f, i)] for s, (f, i) in g2.items()},
    }
    if all(os.path.exists(os.path.join(ROOT, G2Q.format(s=s))) for s in range(3)):
        numbers["gdn2_int"]["int8_state"] = {s: {b: gap(r["int8-had"][b], r["fp32"][b]) for b in BUCKETS}
                                             for s in range(3) for r in [list(J(G2Q.format(s=s)).values())[0]]}
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.3))
    for s, r in runs.items():   # KDA, for comparison
        x = [p["tokens"] / 1e9 for p in r["fla_kda"]]
        ax.plot(x, [gap(q["val"], p["val"]) for p, q in zip(r["fla_kda"], r["fla_kda_igBc"])], color=BLUE, lw=0.9, alpha=0.35)
    for s, (f, i) in g2.items():
        ax.plot([p["tokens"] / 1e9 for p in f], numbers["gdn2_int"]["gap_all_evals"][s], color=AQUA, lw=1.1,
                marker=marks[s], ms=4, mfc="white", mew=1.0)
    ax.plot([], [], color=AQUA, lw=1.1, label="Gated DeltaNet-2, 3 seeds")
    ax.plot([], [], color=BLUE, lw=0.9, alpha=0.35, label="KDA, 3 seeds")
    ax.axhline(0, color=INK2, lw=0.8); ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.text(0.06, 1.04, "pre-registered limit for the mean (+1.0%)", color=INK2, fontsize=7.2, va="bottom")
    ax.set_ylim(-0.9, 1.3); ax.set_xlim(0, 2.05); ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel("Training tokens (billions)"); ax.set_ylabel("Perplexity gap, integer vs float (%)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.84), handlelength=1.6, borderaxespad=0.1)
    fig.savefig(os.path.join(OUT, "fig6_gdn2.pdf")); plt.close(fig)
    G = numbers["gdn2_int"]; Q8 = G.get("int8_state")
    pc = lambda x: f"${x:+.2f}\\%$"
    rows = []
    for s in range(3):
        r = G["per_seed"][s]
        w8 = pc(max(Q8[s].values())) if Q8 else "--"
        rows.append(f"{s} & {r['ppl_float']:.2f} & {r['ppl_int']:.2f} & {pc(r['gap_pct'])} & {w8}\\\\")
    mf = math.exp(sum(a for a, b in fin.values()) / 3); mi = math.exp(sum(b for a, b in fin.values()) / 3)
    rows[-1] += "\\midrule"
    rows.append(f"Mean & {mf:.2f} & {mi:.2f} & {pc(G['mean_gap_pct'])} & \\\\\\bottomrule")
    open(os.path.join(OUT, "tab_gdn2.tex"), "w").write(
        "\\begin{tabular}{lcccc}\\toprule\n"
        "& \\multicolumn{2}{c}{Validation perplexity} & & 8-bit state cost\\\\\\cmidrule(lr){2-3}\n"
        "Seed & Floating point & Integer gates & Gap & (integer gates, worst bucket)\\\\\\midrule\n" + "\n".join(rows) + "\n\\end{tabular}\n")

# ---------------------------------------------------------------- Fig 7 + appendix table: MQAR recall (prereg 9)
MQ = {}
for v in (1, 2, 3):
    f = os.path.join(ROOT, f"results/mqar/mqar-{v}.jsonl")
    if os.path.exists(f):
        for line in open(f):
            if line.strip():
                r = json.loads(line); MQ[(r["task"], r["d"], r["mixer"], r["lr"])] = r
if MQ:
    LRS, WID = (1e-3, 3e-3, 1e-2), (64, 128, 256)
    cells = {}
    for t in "AB":
        for d in WID:
            done = all((t, d, m, lr) in MQ for m in ("float", "int") for lr in LRS)
            best = {m: max((MQ[(t, d, m, lr)]["acc"] for lr in LRS if (t, d, m, lr) in MQ), default=None) for m in ("float", "int")}
            c = {"complete": done, "best_float": best["float"], "best_int": best["int"]}
            if done:
                c["delta_pts"] = 100 * (best["float"] - best["int"])
                c["reading"] = ("on par" if abs(c["delta_pts"]) <= 3 or min(best.values()) >= 0.98 else
                                "recall cost" if c["delta_pts"] > 3 else "integer better by more than 3 points")
            cells[f"{t}{d}"] = c
    common = [d for d in WID if cells[f"A{d}"]["complete"] and cells[f"B{d}"]["complete"]]
    mean_d = lambda t: sum(cells[f"{t}{d}"]["delta_pts"] for d in common) / len(common) if common else None
    numbers["mqar"] = {"cells": cells, "widths_complete_in_both": common, "mean_delta_A": mean_d("A"), "mean_delta_B": mean_d("B"),
                       "all": {f"{t}:{d}:{m}:{lr:g}": (MQ[(t, d, m, lr)]["acc"] if (t, d, m, lr) in MQ else None)
                               for t in "AB" for d in WID for m in ("float", "int") for lr in LRS}}
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, t, title in ((axs[0], "A", "a   Task A: 512 tokens, 64 pairs"), (axs[1], "B", "b   Task B: 2,048 tokens, 64 pairs")):
        for m, c, lab in (("float", ORANGE, "float gates"), ("int", BLUE, "integer gates (ours)")):
            xs = [j for j, d in enumerate(WID) if cells[f"{t}{d}"]["complete"]]
            ax.plot(xs, [100 * cells[f"{t}{WID[j]}"][f"best_{m}"] for j in xs], color=c, lw=1.3, marker="o", ms=5,
                    mfc=c if m == "int" else "white", mew=1.2, label=lab)
        for j, d in enumerate(WID):
            if not cells[f"{t}{d}"]["complete"]:
                ax.text(j, 60, "incomplete\n(5-hour limit)", ha="center", va="center", fontsize=7.0, color=INK2)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"d = {d}" for d in WID]); ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.4, 2.4); ax.set_title(title, loc="left", fontweight="bold")
    axs[0].set_ylabel("Recall accuracy, best of 3 rates (%)"); axs[0].set_ylim(0, 102)
    axs[0].legend(loc="lower right", borderaxespad=0.1)
    fig.savefig(os.path.join(OUT, "fig7_mqar.pdf")); plt.close(fig)
    acc = lambda k: (f"{100 * MQ[k]['acc']:.1f}" if k in MQ else "n/r")
    rows = []
    for t in "AB":
        for d in WID:
            c = cells[f"{t}{d}"]
            dl = f"${c['delta_pts']:+.2f}$" if c["complete"] else "--"
            rows.append(f"{t} & {d} & " + " & ".join(acc((t, d, m, lr)) for m in ("float", "int") for lr in LRS) + f" & {dl}\\\\")
        if t == "A":
            rows[-1] += "\\midrule"
    open(os.path.join(OUT, "tab_mqar.tex"), "w").write(
        "\\begin{tabular}{llccccccc}\\toprule\n"
        "& & \\multicolumn{3}{c}{Floating-point gates} & \\multicolumn{3}{c}{Integer gates} & \\\\\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
        "Task & $d$ & $10^{-3}$ & $3\\cdot10^{-3}$ & $10^{-2}$ & $10^{-3}$ & $3\\cdot10^{-3}$ & $10^{-2}$ & $\\Delta$ (points)\\\\\\midrule\n"
        + "\n".join(rows) + "\\bottomrule\n\\end{tabular}\n")

# ---- 500M confirmation and reference layers (Table 2 and Section 5.2) ----
def final_val(path):
    return json.load(open(os.path.join(ROOT, path)))["log"][-1]["val"]
R500 = {
    "float": ["results/500m/fla_kda-d768L12-lr0.001-s0.json",
              "results/500m/fla_kda-d768L12-lr0.001-s1.json",
              "results/500m/fla_kda-d768L12-lr0.001-s2.json"],
    "int": ["results/500m/fla_kda_igBc-d768L12-lr0.001-s0.json",
            "results/500m/fla_kda_igBc-d768L12-lr0.001-s1.json",
            "results/500m/fla_kda_igBc-d768L12-lr0.001-s2.json"],
    "gdn2": ["results/reference/fla_gdn2-d768L12-lr0.001-s0.json",
             "results/reference/fla_gdn2-d768L12-lr0.001-s1.json",
             "results/reference/fla_gdn2-d768L12-lr0.001-s2.json"],
    "gdn": ["results/reference/fla_gdn-d768L12-lr0.001-s%d.json" % s for s in range(3)],
}
v500 = {k: [final_val(f) for f in fs] for k, fs in R500.items()}
for f in R500["float"] + R500["int"] + R500["gdn2"]:
    assert json.load(open(os.path.join(ROOT, f)))["params"] == 131229000, f
numbers["500M"] = {
    "val_float": v500["float"], "val_int": v500["int"],
    "gap_pct": [100 * (math.exp(i - f) - 1) for f, i in zip(v500["float"], v500["int"])],
    "mean_gap_pct": 100 * (math.exp(sum(v500["int"]) / 3 - sum(v500["float"]) / 3) - 1),
    "mean_ppl": {k: math.exp(sum(v) / 3) for k, v in v500.items()},
}
json.dump(numbers, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=str)
print(json.dumps({"mean_gap_pct": numbers["2B"]["mean_gap_pct"], "worst_gap_pct": numbers["2B"]["worst_gap_pct"],
                  "int8_worst_igBc": numbers["int8_state_worst_igBc"], "ablation_200M": numbers["ablation_200M"]}, indent=1))
