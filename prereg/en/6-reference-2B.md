Original note, written in English: notes/gdn2-2b-reference-prereg.md (commit and SHA-256 in prereg/originals.txt). Copied unchanged except the title's "(approved by Peter in chat)", replaced by ", approved by the author". notes/hueco2-2b-prereg.md is 5-repeat-2B.md here.

# GDN-2 reference at 2B tokens — 2026-12-27, approved by the author

Purpose: reviewers will ask how the integer-gated KDA model (fla_kda_igBc) compares with the strongest
reference layer at the same training length. At 500M, Gated DeltaNet-2 (fla_gdn2) was 0.21% better (ppl 32.50 vs 32.57).

Runs: fla_gdn2, seeds 0, 1, 2, 2B tokens, exactly the 2B setup of notes/hueco2-2b-prereg.md
(NSHARD=4 FineWeb-Edu, bs 16, T 1024, lr 1e-3, compile 0, fla 0.6.2). Same seeds, hence the same training windows
as the existing 2B runs of fla_kda and fla_kda_igBc. Hardware: 1x H100 80GB per seed (Google Cloud a3-highgpu-1g).

What is reported (whatever the outcome): per seed and mean, final validation perplexity of fla_gdn2 vs fla_kda_igBc
and vs fla_kda, gap = exp(L_igBc - L_gdn2) - 1, plus the 10 evaluation points.
Reading, fixed now:
- |mean gap| <= 0.5% (about the float seed-to-seed spread at 2B, 0.6%): "on par with Gated DeltaNet-2".
- igBc worse by more than 0.5%: the paper says GDN-2 is better by that amount, in the abstract's comparison sentence and in Results.
- igBc better by more than 0.5%: reported, without claiming superiority beyond these 3 seeds and this setup.
No reruns, no extra seeds, no change of setup after seeing results.
