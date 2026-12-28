# Associative recall (MQAR) with integer gates — 2026-12-28, approved by the author

Purpose: perplexity says little about whether a recurrent layer can store and retrieve many facts. This tests
recall directly, and whether the ladder's cap on memory (decay at most 1-2^-16, top values a factor of two apart in
memory length) costs recall at longer distances. The method is the paper's, unchanged (gpu/model_fla.py,
make_intgate arm Bc: forget gate on the 23-value ladder with the clipped straight-through estimator, beta on the
1/16 grid).

Task: multi-query associative recall in the style of Zoology (Arora et al., 2023), with our own generator
(gpu/mqar.py). Vocabulary 8,192. The first 2N positions hold N key-value pairs (keys drawn without replacement from
1..4095, values from 4096..8191). Each key is then queried once, at distinct positions drawn uniformly from
[2N, L); every other position holds a random token from 1..8191. Loss and accuracy only at the query positions,
where the target is the key's value. Accuracy = share of query positions whose argmax equals the value.
- Task A: L = 512, N = 64.
- Task B: L = 2048, N = 64 (same number of pairs, distances about four times longer).
Training set 100,000 sequences per task (generator seed 1), test set 3,000 (seed 2), the same for every model.

Models: 2 blocks; each block RMSNorm -> mixer -> residual, RMSNorm -> SwiGLU MLP (hidden int(8/3 d)) -> residual;
tied embedding and output. Mixer: the official fla 0.6.2 KimiDeltaAttention (num_heads d/64, head_dim 64,
expand_v 1) versus the same layer with integer gates (arm Bc). Width d in {64, 128, 256}.

Training: AdamW (0.9, 0.95), weight decay 0.1 on matrices, bf16 autocast, gradient clip 1.0, warmup 2% then cosine
to 10% of the peak rate; 15,625 steps; batch 128 sequences on A and 32 on B (65,536 tokens per step, about 1.0B
tokens per run). Peak learning rate in {1e-3, 3e-3, 1e-2}; model seed 0. Grid: 2 tasks x 3 widths x 2 mixers
x 3 rates = 36 runs. Evaluated once, at the end, on the test set; accuracy also reported by key-to-query distance
(A: <128, 128-256, >=256; B: <256, 256-1024, >=1024).

Reading, fixed now. For each task and width, take the best accuracy over the three rates for each mixer;
delta = floating point minus integer, in percentage points.
- On par: every |delta| <= 3 points, or both mixers >= 98%.
- Any delta > 3 points: the paper reports a recall cost of the integer gates in Results and Limitations, with the
  numbers.
- Distance effect: if the mean delta over widths on B exceeds the mean delta on A by more than 3 points, the paper
  reports a long-distance limit of the ladder.
All 36 accuracies are reported whatever the outcome. No reruns, extra seeds, or grid changes after seeing results.
A run lost to an infrastructure failure (machine lost, not a training failure) may be restarted once from scratch.

Hardware: NVIDIA L4 GPUs on Google Cloud (g2-standard-8); cost [budget detail removed], approved by the author. Runs go in the
order task A then B, width ascending; if the budget runs out, the missing runs are reported as not run.

Addendum, 2026-12-28 01:55 CLT, committed before any MQAR result existed (the bucket held no result file):
each machine (mqar-1..3, one learning rate each) runs its 12 runs in the order above and uploads the result file
after every run. Runs cut by the machines' 5-hour limit, or not started before it, count as not run: they are listed
as such, and are not relaunched, replaced or completed later. The reading then uses only (task, width) cells where
all six runs (2 mixers x 3 rates) finished; other cells are reported as incomplete.
