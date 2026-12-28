English translation of the original Spanish note notes/hueco2-control-prereg.md, latest committed version (commit and SHA-256 in prereg/originals.txt). The original is not published here; personal names, budgets and machine shutdown times are left out of this copy. Where the two differ, the original is authoritative.

# Control N for test 2 (integer gates) — preregistration (2026-12-25, approved by the author, [budget detail removed])
fla_kda_igN = same path as igA/igB (g and beta computed outside the kernel), WITHOUT rounding. Seed 0, 500M schedule, cut at 200M tokens.
- If N trains healthily (val at 200M ≤ 3.898 (baseline fla_kda s0 at 200M = 3.848, + 0.05) and gnorm < 100 at every evaluation): the culprit is rounding with STE → test 2 can be reopened with a fix, only with new approval.
- If N diverges like igA/igB (val > 5 at any point): the culprit is my out-of-kernel path (implementation bug) → the test 2 results do not count as evidence against the idea.
- Any case in between: inconclusive, reported as is.
