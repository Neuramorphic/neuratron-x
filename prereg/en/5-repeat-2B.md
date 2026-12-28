English translation of the original Spanish note notes/hueco2-2b-prereg.md, latest committed version (commit and SHA-256 in prereg/originals.txt). The original is not published here; personal names, budgets and machine shutdown times are left out of this copy. Where the two differ, the original is authoritative.

# Repeat at 2B tokens — 2026-12-26, approved by the author
Why: the literature map established that a PASS at 500M (~3.8 tokens/parameter) does not count until it is repeated with ~2B tokens.
Design: fla_kda (baseline, floating point) and fla_kda_igBc (NeuraTron X), seeds 0, 1, 2, 2B tokens, same setup as the confirmation
(d768 L12, bs16, T1024, lr 1e-3 cosine with 2% warmup, no compile). Data: FineWeb-Edu sample-10BT shards 000–003 (the 500M runs used
000–001; val.bin = the same first 2M tokens of 000). Baseline and NeuraTron X are retrained together on the same machine (same seed,
two processes in parallel on one A100 80G), so the comparison is paired.
Criterion (same as at 500M, unchanged):
- PASS: mean igBc ≤ +1.0% ppl over the baseline mean at 2B, no seed > +1.5%, and per-token int8-had state ≤ +0.5%
  vs its own fp32 in 0–1K and 4–16K.
- DROP: mean > +2.0%. Between +1.0% and +2.0%: inconclusive.
ppl% = exp(val_igBc − val_base) − 1, val averaged over the 3 seeds at the last common point.
Non-preregistered reference: the gap at every evaluation is also reported (the script evaluates every 10% = every 200M tokens: 200M … 2B), without changing the verdict.
Budget: 3 × A100 80G at [budget detail removed], ~12–14 h → [budget detail removed]; within the cap ([budget detail removed]). If the speed
measurement at the start gives a total above [budget detail removed], the runs are stopped and the author is notified. Automatic shutdown on each machine at [budget detail removed]. UPDATE 08:10: running the two models in parallel gained no speed (~6,300 s per 200M each, ~17.5 h per run, [budget detail removed]). Continuing was approved by the author, with [budget detail removed]; shutdown moved to [budget detail removed].
