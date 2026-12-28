English translation of the original Spanish note notes/hueco2-resultado.md, latest committed version (commit and SHA-256 in prereg/originals.txt). The original is not published here; personal names, budgets and machine shutdown times are left out of this copy. Where the two differ, the original is authoritative.

# Test 2 (integer gates on KDA) — result 2026-12-25

Verdict under hueco2-prereg.md: **DROPPED** (mean of B far above +2.0%).

| Run | tokens | val loss | ppl |
|---|---|---|---|
| fla_kda s0 / s1 / s2 (floating-point baseline) | 500M | 3.4844 / 3.4794 / 3.4862 | mean ≈ 32.6 |
| fla_kda_igB s0 | 500M | 7.49 | ~1,790 |
| fla_kda_igB s1 | 400M (stopped) | 7.66 | ~2,110 |
| fla_kda_igB s2 | 500M | 7.79 | ~2,410 |
| fla_kda_igA s0 | 400M (stopped) | 7.60 | ~1,990 |
| fla_kda_igA s1 | 450M (stopped) | 7.91 | ~2,730 |
| fla_kda_igA s2 | not run | — | — |

The six integer-gate runs diverged. [Translator's note: the table shows five runs; igA s2 was never run. The paper reports five.] At 50M tokens they were level with the baseline (igA s1 4.38 vs 4.37), but between 50M and 150M the gnorm rose from ~1 to 1e3–1e6 and the loss stayed at ~7.5. Arm A (only the forget gate integer) also diverged, so what breaks is the decay ladder with STE, not the quantization of beta.

What we don't know: whether this is a property of the idea or of this implementation (STE in log space, a ladder with gaps near 1, g computed outside the kernel). Separating the two would need a control: the same path with g outside the kernel but without rounding. It is not done unless approved by the author (prereg rule).

The remaining A runs were stopped at 23:20 UTC so as not to spend on a result already decided. The per-token int8 measurement on B was not run because it makes no sense with diverged models.

## Control N (2026-12-25 night, prereg notes/hueco2-control-prereg.md)
fla_kda_igN s0 (same out-of-kernel path, no rounding), 200M tokens: val 4.353 / 4.085 / 3.947 / **3.853** vs baseline fla_kda s0 4.354 / 4.085 / 3.945 / **3.848**; gnorm 0.46–0.60.
Verdict: **trains healthily** (3.853 ≤ 3.898; gnorm < 100). The implementation path is correct. The test 2 divergence is caused by rounding the forget gate with STE. Test 2 is not dead: it can be reopened with a fix to the rounding, only if approved by the author.

## Rounding fixes (2026-12-26 00:00 CLT, prereg notes/hueco2-arreglos-prereg.md)
Arm B (all gates integer), KDA, seed 0, 500M schedule, cut at 200M. Val at 50/100/150/200M:
- baseline fla_kda s0: 4.354 / 4.085 / 3.945 / 3.848
- **igBc (clipped STE): 4.354 / 4.085 / 3.946 / 3.850** (+0.2% ppl), gnorm 0.46–0.60 → HEALTHY
- igBr (gradual rounding over 100M): 4.353 / 4.083 / 3.948 / 3.869 (+2.1% ppl), gnorm ≤ 0.68 → HEALTHY but outside the PASS threshold
Next (to be approved by the author, [budget detail removed]): igBc 3 seeds × 500M against hueco2-prereg.md.

## igBc confirmation, 3 seeds × 500M (2026-12-26, preregistration hueco2-confirmacion-prereg.md)

| Seed | KDA fp (baseline) | igBc | ppl gap |
|---|---|---|---|
| 0 | 3.4844 | 3.4846 | +0.020% |
| 1 | 3.4794 | 3.4790 | −0.037% |
| 2 | 3.4862 | 3.4863 | +0.014% |
| Mean | 3.4833 | 3.4833 | −0.001% |

int8-had state vs its own fp32 (worse of 0–1K and 4–16K): s0 +0.110%, s1 +0.055%, s2 +0.161%.

Verdict under the preregistration: PASS (mean ≤ +1.0%, no seed > +1.5%, int8 ≤ +0.5% in all three).

Reference (not preregistered): GDN-2 fp 3-seed mean 3.4812 (ppl 32.50; s1 from results-gdn2r/resonance-gd, the old s1 run on run machine 4 = 3.550 is left out). igBc ppl 32.57 = +0.21% vs GDN-2, within seed-to-seed noise (sd ~0.4%). GDN (v1) 33.20 = +2.16%.
Limits: 131M parameters, 500M tokens (~3.8 tokens/parameter); still to repeat at ~2B tokens and at 350M+. Run machines 1–3 deleted at [budget detail removed].
