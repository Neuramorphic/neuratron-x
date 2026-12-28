English translation of the original Spanish note notes/hueco2-prereg.md, latest committed version (commit and SHA-256 in prereg/originals.txt). The original is not published here; personal names, budgets and machine shutdown times are left out of this copy. Where the two differ, the original is authoritative.

# Test 2 (integer gates) — native integer gates — preregistration (written before training, 2026-12-25)

Base: official KDA (fla 0.6.2). Step 0 rule: GDN-2 was not ≥2× less stable than KDA
(per-token int6-had, 4–16K range: GDN-2 +1.84% / +1.66%, KDA +2.87%; ratio 0.64 / 0.58, not ≤0.5) → tie → KDA.

Arms (131M, d768 L12, 500M tokens FineWeb-Edu, lr 1e-3, bs16, T1024, seeds 0,1,2):
- A (fla_kda_igA): per-channel, per-token forget gate rounded (in log space, straight-through) to the shift-only ladder
  {2^-j, j=1..8} ∪ {1-2^-k, k=2..16}.
- B (fla_kda_igB): A + beta (erase/write) rounded to multiples of 1/16.
Floating-point baseline: fla_kda s0 (val 3.4844), s1 (3.4794), s2 (being trained now, same recipe).

Criterion fixed in advance (on the final validation loss, 20 fixed batches, in perplexity):
- PASS (non-inferiority): mean of B ≤ +1.0% over the mean of the floating-point baseline, and no seed of B > +1.5%;
  in addition, B's state with per-token int8-had (16K tokens) ≤ +0.5% over its own fp32 in the 0–1K and 4–16K ranges.
- DROP: if the mean of B > +2.0%, the integer-gate line is dropped.
- Between +1.0% and +2.0%: inconclusive; no retry without new approval.
- Arm A is informative (it separates the cost of the forget gate from the cost of beta); it does not change the verdict.
- Nothing is communicated outside before confirming at ~2B tokens (requires separate approval).
