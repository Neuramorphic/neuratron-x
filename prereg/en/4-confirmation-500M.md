English translation of the original Spanish note notes/hueco2-confirmacion-prereg.md, latest committed version (commit and SHA-256 in prereg/originals.txt). The original is not published here; personal names, budgets and machine shutdown times are left out of this copy. Where the two differ, the original is authoritative.

# Confirmation of fix 1 (igBc) — 2026-12-26, approved by the author
fla_kda_igBc (all gates integer, clipped STE), seeds 0, 1, 2, 500M tokens, same setup as the baseline fla_kda s0/s1/s2 (val 3.4844 / 3.4794 / 3.4862; mean 3.4833).
The criterion of hueco2-prereg.md for arm B is applied unchanged:
- PASS: mean of igBc ≤ +1.0% ppl over the baseline mean, no seed > +1.5%, and the per-token int8-had state ≤ +0.5% vs its own fp32 in the 0–1K and 4–16K ranges.
- DROP: mean > +2.0%. Between +1.0% and +2.0%: inconclusive, no retry without new approval.
ppl% = exp(val_B − val_base) − 1 with the mean val.
