English translation of the original Spanish note notes/hueco2-arreglos-prereg.md, latest committed version (commit and SHA-256 in prereg/originals.txt). The original is not published here; personal names, budgets and machine shutdown times are left out of this copy. Where the two differ, the original is authoritative.

# Rounding fixes, test 2 (integer gates) — preregistration (2026-12-25 night, approved by the author, [budget detail removed])
Both on arm B (all gates integer), KDA, seed 0, 500M schedule, cut at 200M tokens, the two runs at the same time on one A100.
- igBc: clipped STE (no gradient where the ladder clips the value).
- igBr: gradual rounding: linear blend from float → integer over the first 100M tokens; after that, pure integer.
Healthy = val at 200M ≤ 3.898 (baseline 3.848 + 0.05) and gnorm < 100 at every evaluation. Diverged = val > 5 at any point.
A healthy fix is NOT a PASS: it only authorizes proposing (with new approval) the 3 seeds at 500M against the test 2 preregistration.
