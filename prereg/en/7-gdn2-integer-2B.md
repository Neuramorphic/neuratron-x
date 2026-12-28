# Integer gates on Gated DeltaNet-2 at 2B tokens — 2026-12-27, approved by the author

Purpose: the paper's limitation "One layer type: the gates were tested only on KDA". This tests whether the method
(forget gate on the shift-and-add ladder, write gates on the 1/16 grid, clipped straight-through estimator) transfers
unchanged to a second layer, Gated DeltaNet-2.

Model: kind fla_gdn2_igBc (gpu/model_fla.py). The official fla GatedDeltaNet2 layer, unchanged; only the values it passes
to its chunk kernel are rounded: the channel-wise log-decay g to the nearest of the 23 ladder values (clipped STE, as
igBc on KDA), and the channel-wise erase gate b and write gate w (both after their sigmoid, in [0, 1]) to multiples of
1/16 (17 values, plain STE). Difference from KDA: GDN-2 has two rounded write-side gates (b and w) instead of one beta.
No other change; no tuning for GDN-2.

Runs: seeds 0, 1, 2, 2B tokens, exactly the setup of notes/gdn2-2b-reference-prereg.md (NSHARD=4 FineWeb-Edu, bs 16,
T 1024, lr 1e-3, compile 0, fla 0.6.2, train_gpu.py and prep_data.py byte-identical, 1x H100 80GB per seed on Google
Cloud a3-highgpu-1g). Baseline = the floating-point fla_gdn2 runs of that note, same seed: same initial weights and
same training windows, so each seed is a paired comparison.

Before training, each machine runs gpu/check_gdn2ig.py and does not train unless all of these hold: same parameter
count (131,229,000) and identical initial weights as fla_gdn2 for seeds 0-2; with rounding off, output identical to
the official layer; with rounding on, every decay reaching the kernel on the ladder and every b, w on the 1/16 grid
inside [0, 1]; finite gradients reaching the gate parameters; causality.

Criterion (the rule used for KDA, unchanged):
- PASS: mean gap <= +1.0%, no seed > +1.5%, and the per-token int8-had state <= +0.5% vs the model's own fp32 state
  in 0-1K and 4-16K (quant_long.py, FMTS=fp32,int8-had, same 4 x 16K validation texts).
- DROP: mean gap > +2.0%, or any seed diverges. Between: inconclusive.
- gap = exp(val_igBc - val_gdn2) - 1; mean gap uses val averaged over the 3 seeds at the last evaluation (2B tokens).
- The gap at every evaluation (every 200M tokens) is also reported, without changing the verdict.

What the paper says, whatever the outcome: PASS -> the "One layer type" limitation is replaced by the GDN-2 result,
and the abstract may say the gates were tested on two layers. DROP or inconclusive -> reported as a limit of the
method on GDN-2, with the numbers. No reruns, no extra seeds, no change of setup after seeing results. A run lost to
an infrastructure failure (machine lost, not a training divergence) may be restarted once from scratch with the same
seed; this would be stated in the paper.

Cost: [budget detail removed], approved by the author.
