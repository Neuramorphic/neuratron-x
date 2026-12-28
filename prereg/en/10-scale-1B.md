# Integer gates at 1B parameters and 20B tokens — 2026-12-28, approved by the author

Purpose: every result so far is at 131M parameters (up to 2B tokens). This tests whether integer-gated KDA
(kind fla_kda_igBc: forget gate on the 23-value shift-and-add ladder with the clipped straight-through estimator,
beta on the 1/16 grid) still matches floating-point KDA (fla_kda) when the model is about 8 times larger and is
trained on the compute-optimal token count (about 20 tokens per parameter).

Models: d = 2048, 16 blocks, 16 heads of 128 channels, SwiGLU MLP, tied embedding, vocabulary 50,304:
980,685,056 parameters (both arms). The fla 0.6.2 KimiDeltaAttention layer is unchanged; the integer arm only rounds
the gate values it passes to its kernel, exactly as at 131M. Two changes to the block code, both off at 131M:
the number of heads is d / 128 (6 at d = 768, as before), and the MLP width, sized as before to match the
parameter count of the NeuraTron X block (5,989), is rounded to the nearest multiple of 128 (6,016; mlp_round=128;
+0.27% parameters):
the speed test showed the unrounded width forcing slow align-1 matrix kernels (576 vs 353 ms per step on one H100).
The norms and MLP are compiled with torch.compile (same computation; the fla layer is not compiled), in both arms.

Data: FineWeb-Edu sample/100BT, GPT-2 BPE (gpu/prep_data_big.py). Training pool: files 000_00000 to 002_00009
(30 files, in file and row order), read once in a fixed random order of non-overlapping 2,048-token windows
(seed 0): no window is seen twice. Validation: the first 2M tokens of 013_00000, a file no training token comes
from; 20 x 16 fixed windows, as before. SHA-256 of train.bin and val.bin in data-1b/manifest.json; every machine
checks them before training.

Training (gpu/train_big.py, torchrun DDP): T = 2048, global batch 256 sequences (524,288 tokens), 38,146 steps
(20.0B tokens); AdamW (0.9, 0.95), weight decay 0.1, peak lr 4e-4, 2% warmup, cosine to 10%, clip 1.0, bf16
autocast; seed 0 for both arms, so both start from the same weights and see the same windows in the same order
(paired). lr 4e-4 was chosen before any 1B run and is not tuned, for either arm.
Hardware: one 8 x NVIDIA B200 machine per arm (Google Cloud a4-highgpu-8g, Flex-start),
16 sequences per GPU x 2 accumulation steps; both arms on the same machine type. If B200 capacity cannot be had,
both arms run on 8 x H100 (a3-highgpu-8g, 8 x 4) instead; the paper names the hardware.
Checkpoint every 1,000 steps; a run lost to an infrastructure
failure resumes from its last checkpoint (exact resume, tested on the speed-test machine) and this is reported.

Criterion (the 131M rule, with one seed per arm):
- gap = exp(val_igBc - val_kda) - 1 at the last evaluation (20B tokens).
- PASS: gap <= +1.0%, and the per-token int8-had state of the integer model <= +0.5% vs its own fp32 state in
  0-1K and 4-16K (quant_long.py, FMTS=fp32,int8-had, same 4 x 16K validation texts, NH=16, MLP_ROUND=128).
- DROP: gap > +2.0%, or either run diverges. Between: inconclusive.
- The gap at every evaluation (40, every 500M tokens) is also reported, without changing the verdict.
- One seed per arm: the verdict is stated as a single paired run. At 131M and 2B tokens the three paired gaps were
  +0.07%, +0.26% and +0.08% (spread 0.2 points), so one pair gives a usable but weaker answer; the paper says so.

Secondary, reported but not part of the verdict: long-context loss by position on 64 documents of at least 16,385
tokens taken from file 013_00001 (not in training), buckets and bootstrap as in notes/longmem-2b-prereg.md.

What the paper says, whatever the outcome: PASS -> a 1B section with the numbers, stated as one paired run.
DROP or inconclusive -> reported as a limit of the method at this scale, with the numbers. No reruns, no lr
search, no extra seeds and no change of setup after seeing any 1B result; extra seeds would need a new note
written before they run.

Speed test (1 x H100, results-1b/bench-h100/): float 52.7K and integer 46.7K tokens/s per GPU with the rounded
width and compilation (27.8K and 26.0K before). The B200 speed is measured in the first minutes of each run.
Cost [budget detail removed]; if the measured speed puts the pair above [budget detail removed], both runs are stopped and the author decides.
Machines stop themselves after 20 h. Approved by the author on 2026-12-28.
