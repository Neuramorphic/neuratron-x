# Long-context cost of the integer gates on the 2B checkpoints — 2026-12-28, approved by the author

Purpose: a reviewer pointed out that the ladder caps the decay at 1-2^-16 and spaces its top values a factor of two
apart in memory length, so any harm should show first far from the start of a text. The existing check
(quant_long.py, 4 windows of 16K tokens) already shows the integer-gated KDA model slightly worse at positions
4K-16K in all three seeds (+0.72%, +0.30%, +0.37%; overall gap +0.13%), on too little text to conclude.
This note fixes, before running, a larger measurement and how it will be read.

Models: the 2B-token checkpoints of fla_kda and fla_kda_igBc, seeds 0, 1, 2 (Table "After 2B tokens" in the paper).
The same script and reading are applied later to fla_gdn2 and fla_gdn2_igBc at 2B when those runs finish.
Models were trained at T=1024, so every position beyond 1024 is length extrapolation for both models.

Data (GPT-2 BPE via tiktoken, as in training):
- A, long documents: FineWeb-Edu sample/10BT shard 004_00000.parquet, never used in training (shards 000-003) or
  validation (first 2M tokens of shard 000). Keep documents with at least 16,385 tokens; take the first 64 in file
  order and their first 16,385 tokens. If fewer than 64 qualify, continue into shard 005 in file order.
- B, concatenated text (the quant_long.py setup, more of it): the first 64 non-overlapping windows of 16,385 tokens
  of the validation stream (the first 2,000,000 tokens of shard 000, exactly as prep_data.py builds val.bin).

Measurement: one chunk-mode forward pass over the 16,384 input tokens of each window, bf16 autocast as in training,
loss per position. Buckets: [0,1K), [1K,2K), [2K,4K), [4K,8K), [8K,16K).
Gap per bucket and seed: exp(mean loss int - mean loss float) - 1, same seed, same windows.
Reported: per-seed gaps, their mean, and a 95% paired bootstrap interval over windows (10,000 resamples) of the
gap computed from losses averaged over the three seeds.

Gate statistics (descriptive, first 8 long documents, all 12 layers, every token and channel):
- integer model: share of decays on each of the 23 ladder values; share on the top value (1-2^-16) and on the
  bottom value (2^-8); share of values before rounding above log(1-2^-16), i.e. asking for more memory than the
  ladder allows.
- floating-point model: share of log decays above log(1-2^-16), and the ladder value each decay would round to.

Reading, fixed now. Main number: the long-document (A) gap at 8K-16K, mean of the three seeds.
- If it exceeds +0.5% and the bootstrap interval excludes 0: the paper reports a long-context cost of the integer
  gates, in Results and in Limitations, with the numbers.
- Otherwise: the paper reports no clear long-context cost at this scale, with the numbers.
- B and the gate statistics are reported in either case; the statistics are used only to discuss the cause.
No reruns, no extra models or data, no change of buckets or data after seeing results.

Hardware: 1x NVIDIA L4 (g2-standard-8, Google Cloud), about 1 hour; cost [budget detail removed], approved by the author.
